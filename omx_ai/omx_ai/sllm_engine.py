"""sLLM client for target_pose JSON generation via Ollama."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import requests


class SLLMEngine:
    """Ollama-backed JSON generator with strict parse behavior."""

    def __init__(
        self,
        sllm_config: dict[str, Any],
        logger: logging.Logger,
        safety_rules: dict[str, Any] | None = None,
    ):
        self.cfg = sllm_config
        self.logger = logger
        self.safety_rules = safety_rules or {}
        self.host = str(sllm_config.get('host', 'http://127.0.0.1:11434')).rstrip('/')
        self.model = str(sllm_config.get('model', 'qwen3:8b'))
        self.timeout = float(sllm_config.get('request_timeout_sec', 30))
        self.temperature = float(sllm_config.get('temperature', 0.1))
        self.x_min, self.x_max = self._resolve_axis_limits('x', default_min=0.0, default_max=0.3)
        self.y_min, self.y_max = self._resolve_axis_limits('y', default_min=-0.3, default_max=0.3)
        self.z_min, self.z_max = self._resolve_axis_limits('z', default_min=0.0, default_max=0.3)
        self.logger.info(
            'sLLM prompt safety limits loaded: '
            f'x=[{self.x_min}, {self.x_max}], '
            f'y=[{self.y_min}, {self.y_max}], '
            f'z=[{self.z_min}, {self.z_max}]'
        )

    def generate_target_pose(
        self,
        transcript: str,
        retry_reason: str = '',
    ) -> dict[str, Any]:
        # Build prompt and return parsed JSON as-is (no candidate field fallback).
        prompt = self._build_prompt(transcript, retry_reason)
        text = self._call_ollama(prompt)
        return self._parse_json(text)

    def _resolve_axis_limits(self, axis: str, default_min: float, default_max: float) -> tuple[float, float]:
        workspace = self.safety_rules.get('workspace', {})
        axis_cfg = workspace.get(axis, {})

        min_raw = axis_cfg.get('min', default_min)
        max_raw = axis_cfg.get('max', default_max)

        try:
            min_v = float(min_raw)
            max_v = float(max_raw)
        except (TypeError, ValueError):
            self.logger.warning(
                f"Invalid workspace limit for axis '{axis}': min={min_raw}, max={max_raw}. "
                f'Using defaults [{default_min}, {default_max}].'
            )
            return (default_min, default_max)

        if min_v > max_v:
            self.logger.warning(
                f"Invalid workspace range for axis '{axis}': min={min_v} > max={max_v}. "
                f'Using defaults [{default_min}, {default_max}].'
            )
            return (default_min, default_max)

        return (min_v, max_v)

    def _build_prompt(self, transcript, retry_reason) -> str:
        return (
            "You are a robot arm target pose JSON generator.\n"
            "You must interpret human instructions and output robot arm movement target coordinates.\n"
            "Generate target coordinates by jointly interpreting the human instruction and the provided pose history context.\n"
            "Output ONLY one valid JSON object. No extra text.\n"
            "\n"
            "Schema (MUST):\n"
            "{\"pose_id\": string, \"target_pose\": {\"x\": number, \"y\": number, \"z\": number}}\n"
            "\n"
            "Coordinate system (IMPORTANT):\n"
            "- x: forward direction of the robot (front) in meters. +x means forward.\n"
            "- y: left direction of the robot in meters. +y means left, -y means right.\n"
            "- z: height (up) in meters. +z means up.\n"
            "\n"
            "Hard safety limits (MUST obey):\n"
            f"- x must be within [{self.x_min}, {self.x_max}]\n"
            f"- y must be within [{self.y_min}, {self.y_max}]\n"
            f"- z must be within [{self.z_min}, {self.z_max}]\n"
            "If you compute a value outside the limits, CLAMP it to the nearest boundary.\n"
            "\n"
            "Home command rule (HIGHEST PRIORITY):\n"
            "- If transcript contains 'go home' (case-insensitive), return exactly:\n"
            "  {\"pose_id\":\"home\",\"target_pose\":{\"x\":0.2,\"y\":0.0,\"z\":0.15}}\n"
            "- When this rule is triggered, return the home pose directly.\n"
            "\n"
            "Pose history reasoning rule (when transcript includes pose_history_json):\n"
            "- pose_history_json is a time-ordered list of absolute poses.\n"
            "- Compute movement deltas between consecutive poses: delta = current - previous for x, y, z.\n"
            "- Use those deltas to infer moved direction and amount (forward/back, left/right, up/down).\n"
            "- Use the last pose in pose_history_json as the current base pose.\n"
            "- Combine inferred history movement context with the current user instruction to produce ONE final absolute target_pose.\n"
            "- For relative requests (e.g., more, again, a little more), apply an additional movement on top of the base pose.\n"
            "- If the user gives explicit absolute coordinates, prioritize explicit coordinates over inferred relative movement.\n"
            "\n"
            "Computation rule:\n"
            "- Infer target_pose directly from transcript.\n"
            "- Apply movement for each requested direction.\n"
            "- If multiple directions are requested (e.g., 'forward and left a little'), apply both.\n"
            "- If transcript is ambiguous, choose the safest plausible pose within limits.\n"
            "- pose_id should be a short descriptive id like 'nl_forward_small', 'nl_left_max', 'nl_back_small'.\n"
            "\n"
            f"transcript: {transcript}\n"
            f"retry_reason: {retry_reason}\n"
            "\n"
            "Return JSON now."
        )

    def _call_ollama(self, prompt: str) -> str:
        url = f'{self.host}/api/generate'
        payload = {
            'model': self.model,
            'prompt': prompt,
            'stream': False,
            'options': {
                'temperature': self.temperature,
            },
        }

        response = requests.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()
        return str(body.get('response', '')).strip()

    def _parse_json(self, text: str) -> dict[str, Any]:
        if not text:
            raise ValueError('Empty LLM response')

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Fallback: models sometimes prepend text; recover the first JSON object.
        match = re.search(r'\{.*\}', text, flags=re.DOTALL)
        if not match:
            raise ValueError(f'No JSON object found in LLM response: {text[:200]}')

        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            self.logger.error(f'Failed to parse extracted JSON: {exc}')
            raise
