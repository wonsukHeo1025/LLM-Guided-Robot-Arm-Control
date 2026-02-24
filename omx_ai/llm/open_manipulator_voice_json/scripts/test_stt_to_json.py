#!/usr/bin/env python3
"""STT → JSON 파이프라인 독립 테스트 스크립트 (ROS2 불필요).

사용법:
  # 텍스트 직접 입력 (STT 건너뜀)
  python3 test_stt_to_json.py --text "hello go left a little"

  # 마이크 음성 인식 후 JSON 생성 (STT 실제 동작)
  python3 test_stt_to_json.py --mic

  # Ollama 없이 rule 포즈만 출력
  python3 test_stt_to_json.py --text "hello go left a little" --no-llm

  # 대화형 텍스트 루프 (인자 없이 실행)
  python3 test_stt_to_json.py

  # 결과를 파일로 저장(요청하신 스키마로 저장)
  python3 test_stt_to_json.py --text "excuse me go left a little" --out /root/ros2_ws/target_spatial_command.json
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# 패키지 루트를 sys.path에 추가 (설치 없이도 동작하도록)
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from open_manipulator_voice_json.pose_resolver import PoseResolver
from open_manipulator_voice_json.sllm_engine import SLLMEngine
from open_manipulator_voice_json.stt_engine import STTEngine

# --- 설정 파일 경로 ---
_CONFIG_DIR = _PACKAGE_ROOT / 'config' / 'rules'
_STT_RULES_PATH    = _CONFIG_DIR / 'stt_rules.yaml'
_INTENT_RULES_PATH = _CONFIG_DIR / 'intent_rules_en.yaml'
_POSE_RULES_PATH   = _CONFIG_DIR / 'pose_rules.yaml'
_SAFETY_RULES_PATH = _CONFIG_DIR / 'safety_rules.yaml'
_SCHEMA_PATH = _PACKAGE_ROOT / 'config' / 'schemas' / 'command_request.schema.json'


def _load_yaml(path: Path) -> dict:
    with path.open(encoding='utf-8') as f:
        return yaml.safe_load(f) or {}


def _load_json(path: Path) -> dict:
    with path.open(encoding='utf-8') as f:
        return json.load(f)


def _build_logger(name: str = 'test_pipeline') -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter('[%(levelname)s] %(message)s'))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _atomic_write_json(path: Path, obj: dict) -> None:
    """JSON을 원자적으로 저장(중간에 끊겨도 파일 깨짐 방지)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def _to_robot_arm_command(result: dict) -> dict:
    """result({"pose_id":..., "target_pose":...}) → 로봇팔 명령 스키마로 래핑."""
    return {
        "command_id": int(time.time() * 1000),  # 밀리초 타임스탬프
        "status": "pending",                 # 명령 생성 시점 상태
        "target_pose": result.get("target_pose", {}),
        "error_code": None,
    }


def _save_if_requested(out_path: str | None, result: dict, logger: logging.Logger) -> None:
    """--out이 주어진 경우에만 파일 저장."""
    if not out_path:
        return
    cmd = _to_robot_arm_command(result)
    _atomic_write_json(Path(out_path), cmd)
    logger.info(f'파일 저장 완료: {out_path}')


def _run_pipeline(
    transcript: str,
    pose_resolver: PoseResolver,
    sllm_engine,
    wakeword: str,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
) -> dict:
    """텍스트 → intent → pose → LLM → dict 최종 결과 반환."""
    clean_text = pose_resolver.strip_wakeword(transcript, wakeword)
    logger.info(f'▶ 텍스트 (wakeword 제거): {clean_text!r}')

    intent = pose_resolver.parse_intent(clean_text)
    intent_dict = {
        'direction': intent.direction,
        'magnitude': intent.magnitude,
        'z_hint':    intent.z_hint,
    }
    logger.info(f'▶ Intent: {intent_dict}')

    candidate = pose_resolver.select_pose(intent)
    logger.info(f'▶ Rule 후보 포즈: {candidate}')

    retries = int(safety_rules.get('validation', {}).get('regenerate_retries', 2))
    retry_reason = ''

    for attempt in range(retries + 1):
        try:
            llm_data = sllm_engine.generate_target_pose(
                transcript=clean_text,
                intent=intent_dict,
                candidate=candidate,
                retry_reason=retry_reason,
            )
        except Exception as exc:
            logger.warning(f'sLLM 호출 실패 → rule 후보 포즈 사용: {exc}')
            llm_data = {
                'pose_id':     candidate.get('pose_id', 'rule_fallback'),
                'target_pose': candidate.get('target_pose', {}),
            }

        logger.info(f'▶ LLM 출력(시도 {attempt + 1}/{retries + 1}): {llm_data}')

        try:
            payload = _build_command_request_for_validation(
                command_id=int(time.time() * 1000),
                transcript=clean_text,
                llm_data=llm_data,
                intent=intent_dict,
                safety_rules=safety_rules,
            )
        except (TypeError, ValueError) as exc:
            retry_reason = f'non-numeric target_pose value: {exc}'
            logger.warning(f'유효성 실패(시도 {attempt + 1}/{retries + 1}): {retry_reason}')
            continue

        result = validator.validate(payload)
        if result.is_valid:
            return llm_data

        retry_reason = '; '.join(result.errors)
        logger.warning(f'유효성 실패(시도 {attempt + 1}/{retries + 1}): {retry_reason}')

    # LLM 출력이 끝까지 유효하지 않으면 rule 후보를 최종 안전 폴백으로 사용.
    fallback = {
        'pose_id': candidate.get('pose_id', 'rule_fallback'),
        'target_pose': candidate.get('target_pose', {}),
    }
    fallback_payload = _build_command_request_for_validation(
        command_id=int(time.time() * 1000),
        transcript=clean_text,
        llm_data=fallback,
        intent=intent_dict,
        safety_rules=safety_rules,
    )
    fallback_result = validator.validate(fallback_payload)
    if fallback_result.is_valid:
        logger.warning('LLM 출력 검증 실패 → rule 후보 포즈로 대체합니다.')
        return fallback

    reason = '; '.join(fallback_result.errors) if fallback_result.errors else 'unknown validation error'
    raise RuntimeError(f'Validation failed after retries and fallback: {reason}')


def _build_command_request_for_validation(
    command_id: int,
    transcript: str,
    llm_data: dict[str, Any],
    intent: dict[str, Any],
    safety_rules: dict[str, Any],
) -> dict[str, Any]:
    target_pose = llm_data.get('target_pose', {})
    return {
        'schema_version': str(safety_rules.get('schema_version', '1.0.0')),
        'command_id': command_id,
        'status': 'requested',
        'target_pose': {
            'x': float(target_pose.get('x', 0.2)),
            'y': float(target_pose.get('y', 0.0)),
            'z': float(target_pose.get('z', 0.15)),
        },
        'frame_id': str(safety_rules.get('allowed_frame_id', 'base_link')),
        'units': str(safety_rules.get('allowed_units', 'meter')),
        'transcript': transcript,
        'source': 'stt_sllm',
        'pose_id': str(llm_data.get('pose_id', 'unknown')),
        'intent': intent,
    }


def _text_mode(
    transcript: str,
    pose_resolver: PoseResolver,
    sllm_engine,
    wakeword: str,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    out_path: str | None,
) -> None:
    """단일 텍스트 입력 테스트."""
    logger.info(f'=== 텍스트 모드: {transcript!r} ===')
    try:
        result = _run_pipeline(
            transcript,
            pose_resolver,
            sllm_engine,
            wakeword,
            logger,
            validator,
            safety_rules,
        )
    except RuntimeError as exc:
        logger.error(str(exc))
        return
    print('\n[최종 JSON]')
    print(json.dumps(result, ensure_ascii=False, indent=2))

    _save_if_requested(out_path, result, logger)


def _interactive_mode(
    pose_resolver: PoseResolver,
    sllm_engine,
    wakeword: str,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    out_path: str | None,
) -> None:
    """대화형 텍스트 루프 테스트."""
    logger.info('=== 대화형 모드 (종료: Ctrl+C 또는 빈 줄) ===')
    try:
        while True:
            try:
                line = input('\n텍스트 입력 > ').strip()
            except EOFError:
                break
            if not line:
                logger.info('빈 입력 → 종료')
                break

            try:
                result = _run_pipeline(
                    line,
                    pose_resolver,
                    sllm_engine,
                    wakeword,
                    logger,
                    validator,
                    safety_rules,
                )
            except RuntimeError as exc:
                logger.error(str(exc))
                continue
            print('[최종 JSON]')
            print(json.dumps(result, ensure_ascii=False, indent=2))

            _save_if_requested(out_path, result, logger)

    except KeyboardInterrupt:
        print('\n종료.')


def _mic_mode(
    stt_engine: STTEngine,
    pose_resolver: PoseResolver,
    sllm_engine,
    stt_rules: dict,
    wakeword: str,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    out_path: str | None,
) -> None:
    """마이크 → VAD → STT → Ollama → JSON 실제 파이프라인 테스트.

    voice_daemon과 동일한 VAD 로직을 사용하므로 말하면 자동 감지됩니다.
    """
    try:
        import sounddevice as sd
        import numpy as np
    except ImportError as exc:
        logger.error(f'sounddevice 또는 numpy 미설치: {exc}')
        sys.exit(1)

    from open_manipulator_voice_json.voice_utils import VadState

    sample_rate   = int(stt_rules.get('sample_rate', 16000))
    channels      = int(stt_rules.get('channels', 1))
    vad_cfg       = stt_rules.get('vad', {})
    frame_ms      = int(vad_cfg.get('frame_ms', 250))
    frame_samples = int(sample_rate * frame_ms / 1000.0)

    logger.info('=== 마이크 + VAD 모드 시작 (Ctrl+C 로 종료) ===')
    logger.info(f'  sample_rate={sample_rate}Hz  frame={frame_ms}ms')
    logger.info(f'  VAD start_threshold={vad_cfg.get("start_threshold", 0.015)}')
    logger.info(f'  wakeword={wakeword!r}')
    logger.info('말하면 자동으로 인식합니다...')

    vad_state  = VadState()
    is_speaking = False

    try:
        while True:
            audio = sd.rec(frame_samples, samplerate=sample_rate, channels=channels, dtype='float32')
            sd.wait()
            frame = audio[:, 0] if channels == 1 else audio.mean(axis=1)
            rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-12)

            was_speaking = is_speaking
            is_speaking  = rms >= float(vad_cfg.get('start_threshold', 0.015))
            if is_speaking and not was_speaking:
                print('  🎤 발화 감지...', flush=True)

            segment = vad_state.update(frame, rms, vad_cfg)
            if segment is None:
                continue

            print('  ✓ 발화 종료 → STT 처리 중...', flush=True)
            transcript = stt_engine.transcribe_audio(segment, sample_rate).strip()
            if not transcript:
                logger.warning('STT 결과가 비어 있습니다. 다시 말해보세요.')
                continue

            logger.info(f'▶ STT 결과: {transcript!r}')

            # 웨이크워드 체크 (대소문자/구두점 무시)
            import re as _re
            _normalized = _re.sub(r'[^\w\s]', '', transcript.lower()).strip()
            if wakeword and wakeword.lower() not in _normalized:
                logger.info(f'  웨이크워드 {wakeword!r} 없음 → 무시 (normalized: {_normalized!r})')
                continue

            print('  ✓ 웨이크워드 확인 → Ollama 호출 중...', flush=True)
            try:
                result = _run_pipeline(
                    transcript,
                    pose_resolver,
                    sllm_engine,
                    wakeword,
                    logger,
                    validator,
                    safety_rules,
                )
            except RuntimeError as exc:
                logger.error(str(exc))
                continue
            print('\n[최종 JSON]')
            print(json.dumps(result, ensure_ascii=False, indent=2))

            _save_if_requested(out_path, result, logger)

            print('\n말하면 자동으로 인식합니다...')

    except KeyboardInterrupt:
        print('\n종료.')


def main() -> None:
    parser = argparse.ArgumentParser(description='STT → JSON 파이프라인 독립 테스트')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--text', '-t', metavar='TRANSCRIPT',
                       help='직접 입력할 텍스트 (STT 건너뜀)')
    group.add_argument('--mic',  '-m', action='store_true',
                       help='마이크 녹음 후 실제 STT 수행 (VAD 자동 감지)')

    parser.add_argument('--no-llm', action='store_true',
                        help='Ollama sLLM 호출 없이 rule 포즈만 출력')

    parser.add_argument('--out', default=None,
                        help='최종 결과를 파일로 저장할 경로 (예: /root/ros2_ws/target_spatial_command.json)')

    args = parser.parse_args()
    logger = _build_logger()

    # 설정 파일 로드
    stt_rules    = _load_yaml(_STT_RULES_PATH)
    intent_rules = _load_yaml(_INTENT_RULES_PATH)
    pose_rules   = _load_yaml(_POSE_RULES_PATH)
    safety_rules = _load_yaml(_SAFETY_RULES_PATH)
    schema = _load_json(_SCHEMA_PATH)

    wakeword = str(stt_rules.get('wakeword', '')).strip()
    logger.info(f'웨이크워드: {wakeword!r}')

    try:
        from open_manipulator_voice_json.json_validator import CommandJsonValidator
    except ImportError as exc:
        logger.error(f'검증 모듈 로드 실패: {exc}')
        logger.error('필수 의존성 설치 후 다시 실행하세요. 예: pip install jsonschema')
        return

    pose_resolver = PoseResolver(intent_rules, pose_rules)
    validator = CommandJsonValidator(schema, safety_rules)

    if args.no_llm:
        class _NoOpSLLM:
            def generate_target_pose(self, transcript, intent, candidate, retry_reason=''):
                return candidate
        sllm_engine = _NoOpSLLM()  # type: ignore[assignment]
        logger.info('sLLM 비활성화 → rule 포즈 직접 사용')
    else:
        sllm_engine = SLLMEngine(stt_rules.get('sllm', {}), logger)

    stt_engine = STTEngine(stt_rules.get('stt', {}), logger)

    if args.text:
        _text_mode(
            args.text,
            pose_resolver,
            sllm_engine,
            wakeword,
            logger,
            validator,
            safety_rules,
            out_path=args.out,
        )
    elif args.mic:
        _mic_mode(
            stt_engine,
            pose_resolver,
            sllm_engine,
            stt_rules,
            wakeword,
            logger,
            validator,
            safety_rules,
            out_path=args.out,
        )
    else:
        _interactive_mode(
            pose_resolver,
            sllm_engine,
            wakeword,
            logger,
            validator,
            safety_rules,
            out_path=args.out,
        )


if __name__ == '__main__':
    main()
