#!/usr/bin/env python3
"""Continuous voice daemon: STT -> sLLM -> JSON file save."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node

from .json_validator import CommandJsonValidator
from .voice_utils import VadState as _VadState
from .json_validator import load_json
from .json_validator import load_yaml
from .pose_resolver import PoseResolver
from .sllm_engine import SLLMEngine
from .stt_engine import STTEngine


class VoiceDaemon(Node):
    """STT → sLLM → JSON 검증 → 파일 저장 전용 노드 (ROS2 topic 전송 없음)."""

    def __init__(self) -> None:
        super().__init__('voice_daemon')

        self.declare_parameter('stt_rules_path', '')
        self.declare_parameter('intent_rules_path', '')
        self.declare_parameter('pose_rules_path', '')
        self.declare_parameter('safety_rules_path', '')
        self.declare_parameter('command_request_schema_path', '')

        stt_rules_path = self.get_parameter('stt_rules_path').value
        intent_rules_path = self.get_parameter('intent_rules_path').value
        pose_rules_path = self.get_parameter('pose_rules_path').value
        safety_rules_path = self.get_parameter('safety_rules_path').value
        schema_path = self.get_parameter('command_request_schema_path').value

        self.stt_rules = load_yaml(stt_rules_path)
        self.intent_rules = load_yaml(intent_rules_path)
        self.pose_rules = load_yaml(pose_rules_path)
        self.safety_rules = load_yaml(safety_rules_path)
        self.schema = load_json(schema_path)

        self.pose_resolver = PoseResolver(self.intent_rules, self.pose_rules)
        self.validator = CommandJsonValidator(self.schema, self.safety_rules)
        self.stt_engine = STTEngine(self.stt_rules.get('stt', {}), self.get_logger())
        self.sllm_engine = SLLMEngine(self.stt_rules.get('sllm', {}), self.get_logger())

        self.command_id = int(self.safety_rules.get('command_id_start', 1))
        self.running = True

        # 출력 디렉터리 설정 (safety_rules.yaml의 output 섹션 참조)
        output_cfg = self.safety_rules.get('output', {})
        self.output_base = Path(output_cfg.get('base_dir', '~/open_manipulator_mvp')).expanduser()
        self.request_dir = self.output_base / output_cfg.get('request_dir', 'command_requests')
        self.failed_dir = self.output_base / output_cfg.get('failed_dir', 'failed_validation')
        self.log_file = self.output_base / output_cfg.get('log_file', 'command_requests.log.jsonl')

        self.request_dir.mkdir(parents=True, exist_ok=True)
        self.failed_dir.mkdir(parents=True, exist_ok=True)

        self.listen_thread = threading.Thread(target=self._listen_loop, daemon=True)
        self.listen_thread.start()

        self.get_logger().info(
            f'Voice daemon started — saving to {self.request_dir}'
        )

    def destroy_node(self) -> None:
        self.running = False
        super().destroy_node()

    def _listen_loop(self) -> None:
        # Primary mode is microphone streaming; stdin is a robust fallback for dev/testing.
        listen_mode = str(self.stt_rules.get('listen_mode', 'microphone'))
        fallback_stdin = bool(self.stt_rules.get('fallback_stdin', True))

        if listen_mode == 'stdin':
            self._stdin_loop()
            return

        if self._microphone_loop() and fallback_stdin:
            self.get_logger().warning('Microphone loop exited unexpectedly. Falling back to stdin mode.')
            self._stdin_loop()

    def _microphone_loop(self) -> bool:
        try:
            import sounddevice as sd
        except Exception as exc:
            self.get_logger().warning(f'sounddevice unavailable: {exc}')
            return True

        sample_rate = int(self.stt_rules.get('sample_rate', 16000))
        channels = int(self.stt_rules.get('channels', 1))
        vad_cfg = self.stt_rules.get('vad', {})
        frame_samples = int(sample_rate * int(vad_cfg.get('frame_ms', 250)) / 1000.0)

        vad_state = _VadState()

        while self.running and rclpy.ok():
            audio = sd.rec(frame_samples, samplerate=sample_rate, channels=channels, dtype='float32')
            sd.wait()
            frame = np.squeeze(audio, axis=1) if channels == 1 else np.mean(audio, axis=1)
            rms = float(np.sqrt(np.mean(np.square(frame))) + 1e-12)

            segment = vad_state.update(frame, rms, vad_cfg)
            if segment is not None:
                self._handle_audio_segment(segment, sample_rate)

        return False

    def _stdin_loop(self) -> None:
        self.get_logger().info('stdin mode active: type transcript lines and press Enter')
        while self.running and rclpy.ok():
            try:
                line = input().strip()
            except EOFError:
                time.sleep(0.2)
                continue
            if not line:
                continue
            self._handle_transcript(line)

    def _handle_audio_segment(self, audio: np.ndarray, sample_rate: int) -> None:
        transcript = self.stt_engine.transcribe_audio(audio, sample_rate).strip()
        if not transcript:
            return
        self._handle_transcript(transcript)

    def _handle_transcript(self, transcript: str) -> None:
        wakeword = str(self.stt_rules.get('wakeword', '')).strip()
        if wakeword and wakeword.lower() not in self._normalize(transcript):
            return

        clean_text = self.pose_resolver.strip_wakeword(transcript, wakeword)
        intent = self.pose_resolver.parse_intent(clean_text)
        intent_dict = {
            'direction': intent.direction,
            'magnitude': intent.magnitude,
            'z_hint': intent.z_hint,
        }
        candidate = self.pose_resolver.select_pose(intent)

        retries = int(self.safety_rules.get('validation', {}).get('regenerate_retries', 2))
        retry_reason = ''
        last_payload: dict[str, Any] | None = None

        for _ in range(retries + 1):
            try:
                llm_data = self.sllm_engine.generate_target_pose(
                    transcript=clean_text,
                    intent=intent_dict,
                    candidate=candidate,
                    retry_reason=retry_reason,
                )
            except Exception as exc:
                self.get_logger().error(f'sLLM generation failed: {exc}')
                # Safety fallback: stay inside rule-derived pose when LLM call fails.
                llm_data = {
                    'pose_id': candidate.get('pose_id', 'rule_fallback'),
                    'target_pose': candidate.get('target_pose', {}),
                }
            payload = self._build_command_request(transcript, llm_data, intent_dict)
            last_payload = payload

            result = self.validator.validate(payload)
            if result.is_valid:
                self._emit_command(payload)
                self.command_id += 1
                return

            # Feed validation errors back into next generation attempt.
            retry_reason = '; '.join(result.errors)

        if last_payload is not None:
            self._save_failed(last_payload, retry_reason)
        self.command_id += 1

    def _build_command_request(
        self,
        transcript: str,
        llm_data: dict[str, Any],
        intent: dict[str, Any],
    ) -> dict[str, Any]:
        target_pose = llm_data.get('target_pose', {})
        return {
            'schema_version': str(self.safety_rules.get('schema_version', '1.0.0')),
            'command_id': self.command_id,
            'status': 'requested',
            'target_pose': {
                'x': float(target_pose.get('x', 0.2)),
                'y': float(target_pose.get('y', 0.0)),
                'z': float(target_pose.get('z', 0.15)),
            },
            'frame_id': str(self.safety_rules.get('allowed_frame_id', 'base_link')),
            'units': str(self.safety_rules.get('allowed_units', 'meter')),
            'transcript': transcript,
            'source': 'stt_sllm',
            'pose_id': str(llm_data.get('pose_id', 'unknown')),
            'intent': intent,
        }

    def _emit_command(self, payload: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:-3]
        # 개별 JSON 파일로 저장: <timestamp>_<command_id>.json
        out_path = self.request_dir / f'{now}_{payload["command_id"]}.json'
        with out_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

        # 누적 로그: 한 줄에 하나씩 append (JSONL 형식)
        with self.log_file.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + '\n')

        self.get_logger().info(f'Saved command_request: id={payload["command_id"]} → {out_path}')

    def _save_failed(self, payload: dict[str, Any], reason: str) -> None:
        data = {
            'failure_reason': reason,
            'payload': payload,
        }
        now = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:-3]
        out_path = self.failed_dir / f'{now}_{payload.get("command_id", "unknown")}.json'
        with out_path.open('w', encoding='utf-8') as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
        self.get_logger().error(f'Validation failed after retries: {reason}')

    @staticmethod
    def _normalize(text: str) -> str:
        """소문자 변환 + 구두점 제거 → 웨이크워드 매칭 완화."""
        import re
        return re.sub(r'[^\w\s]', '', text.lower()).strip()


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = VoiceDaemon()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
