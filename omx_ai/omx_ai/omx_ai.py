#!/usr/bin/env python3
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

# 기본 저장 경로(요청사항)
DEFAULT_OUT_PATH = "/root/ros2_ws/target_spatial_command.json"
MAX_HISTORY_LEN = 3

# 패키지 루트를 sys.path에 추가 (설치 없이도 동작하도록)
_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PACKAGE_ROOT))

from omx_ai.pose_resolver import PoseResolver
from omx_ai.sllm_engine import SLLMEngine

# --- 설정 파일 경로 ---
_CONFIG_DIR = _PACKAGE_ROOT / "config" / "rules"
_SLLM_RULES_PATH = _CONFIG_DIR / "sllm_rules.yaml"
_INTENT_RULES_PATH = _CONFIG_DIR / "intent_rules_en.yaml"
_POSE_RULES_PATH = _CONFIG_DIR / "pose_rules.yaml"
_SAFETY_RULES_PATH = _CONFIG_DIR / "safety_rules.yaml"
_SCHEMA_PATH = _PACKAGE_ROOT / "config" / "schemas" / "command_request.schema.json"


def _load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _build_logger(name: str = "test_pipeline") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def _atomic_write_json(path: Path, obj: dict) -> None:
    """JSON을 원자적으로 저장(중간에 끊겨도 파일 깨짐 방지)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _normalize_pose(pose: Any) -> dict[str, float] | None:
    if not isinstance(pose, dict):
        return None
    try:
        return {
            "x": float(pose["x"]),
            "y": float(pose["y"]),
            "z": float(pose["z"]),
        }
    except (KeyError, TypeError, ValueError):
        return None


def _to_robot_arm_command(result: dict, history: list[dict[str, float]]) -> dict:
    """result({"pose_id":..., "target_pose":...}) → 로봇팔 명령 스키마로 래핑."""
    return {
        "command_id": int(time.time() * 1000),  # 밀리초 타임스탬프
        "status": "pending",  # 명령 생성 시점 상태
        "target_pose": result.get("target_pose", {}),
        "pose_id": str(result.get("pose_id", "unknown")),
        "error_code": None,
        "history": history,
    }


def _load_existing_command(path: Path, logger: logging.Logger) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = _load_json(path)
    except Exception as exc:
        logger.warning(f"기존 JSON 로드 실패(히스토리 초기화): {path} ({exc})")
        return {}
    if not isinstance(raw, dict):
        logger.warning("기존 JSON이 dict가 아니어서 히스토리를 초기화합니다.")
        return {}
    return raw


def _save_if_requested(
    out_path: str | None,
    result: dict,
    logger: logging.Logger,
) -> None:
    """out_path가 있으면 파일 저장."""
    if not out_path:
        return
    path = Path(out_path)
    existing = _load_existing_command(path, logger)

    existing_history_raw = existing.get("history", [])
    history: list[dict[str, float]] = []
    if isinstance(existing_history_raw, list):
        for item in existing_history_raw:
            pose = _normalize_pose(item)
            if pose is None and isinstance(item, dict):
                # 이전 버전(history[i].target_pose 형태)도 한 번 호환 후 정리한다.
                pose = _normalize_pose(item.get("target_pose"))
            if pose is not None:
                history.append(pose)

    current_pose = _normalize_pose(result.get("target_pose", {}))
    if current_pose is not None:
        history.append(current_pose)
    history = history[-MAX_HISTORY_LEN:]

    cmd = _to_robot_arm_command(result, history)
    try:
        _atomic_write_json(path, cmd)
    except Exception as exc:
        logger.error(f"파일 저장 실패: {out_path} ({exc})")
        return
    logger.info(f"파일 저장 완료: {out_path}")


def _load_pose_history_json(out_path: str | None, logger: logging.Logger) -> list[dict[str, float]]:
    """저장 JSON의 history(x,y,z 배열)를 읽어 sLLM 컨텍스트로 반환."""
    if not out_path:
        return []

    path = Path(out_path)
    if not path.exists():
        return []

    try:
        raw = _load_json(path)
    except Exception as exc:
        logger.warning(f"이전 JSON 로드 실패(history 미사용): {out_path} ({exc})")
        return []

    if not isinstance(raw, dict):
        logger.warning("이전 JSON 형식이 dict가 아니어서 history를 무시합니다.")
        return []

    history_raw = raw.get("history", [])
    if not isinstance(history_raw, list):
        return []

    history: list[dict[str, float]] = []
    for item in history_raw:
        pose = _normalize_pose(item)
        if pose is None and isinstance(item, dict):
            pose = _normalize_pose(item.get("target_pose"))
        if pose is not None:
            history.append(pose)

    history = history[-MAX_HISTORY_LEN:]
    if history:
        logger.info(f"이전 pose history 로드({len(history)}개): {history}")
    return history


def _build_llm_transcript(clean_text: str, pose_history: list[dict[str, float]]) -> str:
    """기본 텍스트 + pose history(JSON)를 합쳐 sLLM 입력 텍스트 생성."""
    if not pose_history:
        return clean_text

    return (
        f"{clean_text}\n\n"
        "pose_history_json: "
        f"{json.dumps(pose_history, ensure_ascii=False)}\n"
        "If the current user request is relative/incremental (e.g., more, again, a little more), "
        "use the last item in pose_history_json as the base pose before applying movement."
    )


def _run_pipeline(
    transcript: str,
    pose_resolver: PoseResolver,
    sllm_engine,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    pose_history: list[dict[str, float]] | None = None,
) -> dict:
    """텍스트 → intent → pose → LLM → dict 최종 결과 반환."""
    clean_text = transcript.strip()
    logger.info(f"▶ 텍스트: {clean_text!r}")

    intent = pose_resolver.parse_intent(clean_text)
    intent_dict = {
        "direction": intent.direction,
        "magnitude": intent.magnitude,
        "z_hint": intent.z_hint,
    }
    logger.info(f"▶ Intent: {intent_dict}")

    candidate = pose_resolver.select_pose(intent)
    logger.info(f"▶ Rule 후보 포즈: {candidate}")

    llm_transcript = _build_llm_transcript(clean_text, pose_history or [])

    retries = int(safety_rules.get("validation", {}).get("regenerate_retries", 2))
    retry_reason = ""

    for attempt in range(retries + 1):
        try:
            llm_data = sllm_engine.generate_target_pose(
                transcript=llm_transcript,
                intent=intent_dict,
                candidate=candidate,
                retry_reason=retry_reason,
            )
        except Exception as exc:
            logger.warning(f"sLLM 호출 실패 → rule 후보 포즈 사용: {exc}")
            llm_data = {
                "pose_id": candidate.get("pose_id", "rule_fallback"),
                "target_pose": candidate.get("target_pose", {}),
            }

        logger.info(f"▶ LLM 출력(시도 {attempt + 1}/{retries + 1}): {llm_data}")

        try:
            payload = _build_command_request_for_validation(
                command_id=int(time.time() * 1000),
                transcript=clean_text,
                llm_data=llm_data,
                intent=intent_dict,
                safety_rules=safety_rules,
            )
        except (TypeError, ValueError) as exc:
            retry_reason = f"non-numeric target_pose value: {exc}"
            logger.warning(f"유효성 실패(시도 {attempt + 1}/{retries + 1}): {retry_reason}")
            continue

        result = validator.validate(payload)
        if result.is_valid:
            return llm_data

        retry_reason = "; ".join(result.errors)
        logger.warning(f"유효성 실패(시도 {attempt + 1}/{retries + 1}): {retry_reason}")

    # LLM 출력이 끝까지 유효하지 않으면 rule 후보를 최종 안전 폴백으로 사용.
    fallback = {
        "pose_id": candidate.get("pose_id", "rule_fallback"),
        "target_pose": candidate.get("target_pose", {}),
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
        logger.warning("LLM 출력 검증 실패 → rule 후보 포즈로 대체합니다.")
        return fallback

    reason = "; ".join(fallback_result.errors) if fallback_result.errors else "unknown validation error"
    raise RuntimeError(f"Validation failed after retries and fallback: {reason}")


def _build_command_request_for_validation(
    command_id: int,
    transcript: str,
    llm_data: dict[str, Any],
    intent: dict[str, Any],
    safety_rules: dict[str, Any],
) -> dict[str, Any]:
    target_pose = llm_data.get("target_pose", {})
    return {
        "schema_version": str(safety_rules.get("schema_version", "1.0.0")),
        "command_id": command_id,
        "status": "requested",
        "target_pose": {
            "x": float(target_pose.get("x", 0.2)),
            "y": float(target_pose.get("y", 0.0)),
            "z": float(target_pose.get("z", 0.15)),
        },
        "frame_id": str(safety_rules.get("allowed_frame_id", "base_link")),
        "units": str(safety_rules.get("allowed_units", "meter")),
        "transcript": transcript,
        "source": "stt_sllm",
        "pose_id": str(llm_data.get("pose_id", "unknown")),
        "intent": intent,
    }


def _text_mode(
    transcript: str,
    pose_resolver: PoseResolver,
    sllm_engine,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    out_path: str | None,
) -> None:
    """단일 텍스트 입력 테스트."""
    logger.info(f"=== 텍스트 모드: {transcript!r} ===")
    pose_history = _load_pose_history_json(out_path, logger)
    try:
        result = _run_pipeline(
            transcript,
            pose_resolver,
            sllm_engine,
            logger,
            validator,
            safety_rules,
            pose_history=pose_history,
        )
    except RuntimeError as exc:
        logger.error(str(exc))
        return

    print("\n[최종 JSON]")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    _save_if_requested(out_path, result, logger)


def _interactive_mode(
    pose_resolver: PoseResolver,
    sllm_engine,
    logger: logging.Logger,
    validator: CommandJsonValidator,
    safety_rules: dict[str, Any],
    out_path: str | None,
) -> None:
    """대화형 텍스트 루프 테스트."""
    logger.info("=== 대화형 모드 (종료: Ctrl+C 또는 빈 줄) ===")
    try:
        while True:
            try:
                line = input("\n텍스트 입력 > ").strip()
            except EOFError:
                break
            if not line:
                logger.info("빈 입력 → 종료")
                break

            pose_history = _load_pose_history_json(out_path, logger)
            try:
                result = _run_pipeline(
                    line,
                    pose_resolver,
                    sllm_engine,
                    logger,
                    validator,
                    safety_rules,
                    pose_history=pose_history,
                )
            except RuntimeError as exc:
                logger.error(str(exc))
                continue

            print("[최종 JSON]")
            print(json.dumps(result, ensure_ascii=False, indent=2))

            _save_if_requested(out_path, result, logger)

    except KeyboardInterrupt:
        print("\n종료.")


def main() -> None:
    parser = argparse.ArgumentParser(description="텍스트 자연어 → JSON 파이프라인")
    parser.add_argument("--text", "-t", metavar="TRANSCRIPT", help="직접 입력할 텍스트")

    parser.add_argument("--no-llm", action="store_true", help="Ollama sLLM 호출 없이 rule 포즈만 출력")

    # 핵심 변경: --out을 안 줘도 항상 기본 경로로 저장되도록 default 지정
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_PATH,
        help=f"최종 결과를 파일로 저장할 경로 (기본: {DEFAULT_OUT_PATH})",
    )

    args = parser.parse_args()
    logger = _build_logger()

    # 설정 파일 로드
    sllm_rules = _load_yaml(_SLLM_RULES_PATH)
    intent_rules = _load_yaml(_INTENT_RULES_PATH)
    pose_rules = _load_yaml(_POSE_RULES_PATH)
    safety_rules = _load_yaml(_SAFETY_RULES_PATH)
    schema = _load_json(_SCHEMA_PATH)

    logger.info(f"저장 경로: {args.out}")

    try:
        from omx_ai.json_validator import CommandJsonValidator
    except ImportError as exc:
        logger.error(f"검증 모듈 로드 실패: {exc}")
        logger.error("필수 의존성 설치 후 다시 실행하세요. 예: pip install jsonschema")
        return

    pose_resolver = PoseResolver(intent_rules, pose_rules)
    validator = CommandJsonValidator(schema, safety_rules)

    if args.no_llm:

        class _NoOpSLLM:
            def generate_target_pose(self, transcript, intent, candidate, retry_reason=""):
                return candidate

        sllm_engine = _NoOpSLLM()  # type: ignore[assignment]
        logger.info("sLLM 비활성화 → rule 포즈 직접 사용")
    else:
        sllm_engine = SLLMEngine(sllm_rules.get("sllm", {}), logger)

    if args.text:
        _text_mode(
            args.text,
            pose_resolver,
            sllm_engine,
            logger,
            validator,
            safety_rules,
            out_path=args.out,
        )
    else:
        _interactive_mode(
            pose_resolver,
            sllm_engine,
            logger,
            validator,
            safety_rules,
            out_path=args.out,
        )


if __name__ == "__main__":
    main()
