"""sLLM client for target_pose JSON generation via Ollama."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

import requests


class SLLMEngine:
    """Ollama-backed JSON generator with strict parse behavior."""

    def __init__(self, sllm_config: dict[str, Any], logger: logging.Logger):
        self.cfg = sllm_config
        self.logger = logger
        self.host = str(sllm_config.get('host', 'http://127.0.0.1:11434')).rstrip('/')
        self.model = str(sllm_config.get('model', 'qwen3:8b'))
        self.timeout = float(sllm_config.get('request_timeout_sec', 30))
        self.temperature = float(sllm_config.get('temperature', 0.1))

    def generate_target_pose(
        self,
        transcript: str,
        intent: dict[str, Any],
        candidate: dict[str, Any],
        retry_reason: str = '',
    ) -> dict[str, Any]:
        # Keep generation deterministic and schema-friendly by always providing a rule candidate.
        prompt = self._build_prompt(transcript, intent, candidate, retry_reason)
        text = self._call_ollama(prompt)
        parsed = self._parse_json(text)

        if 'target_pose' not in parsed:
            parsed['target_pose'] = candidate.get('target_pose', {})
        if 'pose_id' not in parsed:
            parsed['pose_id'] = candidate.get('pose_id', 'rule_fallback')

        return parsed

    def _build_prompt(self, transcript, intent, candidate, retry_reason) -> str:
        return (
            "You are a robot arm target pose JSON generator.\n"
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
            "- x must be within [0.0, 0.3]\n"
            "- y must be within [-0.3, 0.3]\n"
            "- z must be within [0.0, 0.3]\n"
            "If you compute a value outside the limits, CLAMP it to the nearest boundary.\n"
            "\n"
            "How to interpret natural language movement:\n"
            "- 'go left'  -> increase y\n"
            "- 'go right' -> decrease y\n"
            "- 'go forward'/'go ahead' -> increase x\n"
            "- 'go back'/'go backward' -> decrease x (but x cannot go below 0.0)\n"
            "- 'go up' -> increase z\n"
            "- 'go down' -> decrease z\n"
            "\n"
            "Magnitude mapping (choose based on words like little/small, medium, large, max):\n"
            "- little/small/a bit/slightly -> delta = 0.04\n"
            "- medium -> delta = 0.08\n"
            "- large -> delta = 0.12\n"
            "- max/maximum/as much as possible -> move to the axis boundary (limit) in that direction\n"
            "\n"
            "Relative-only follow-up handling (IMPORTANT):\n"
            "- transcript may include previous_state_json and recent_history_json.\n"
            "- transcript may include explicit_direction_in_text (true/false).\n"
            "- If explicit_direction_in_text is true, prioritize that explicit direction and DO NOT use relative-only delta continuation.\n"
            "- If user says only relative words (e.g., more, again, a little more) with no new direction:\n"
            "  use previous_state_json.target_pose as base.\n"
            "- If recent_history_json has at least 2 poses, compute last_delta = latest - previous.\n"
            "- Apply last_delta to the base pose.\n"
            "- Scale for relative words:\n"
            "  - a little/slightly -> 0.5x\n"
            "  - more/again/default -> 1.0x\n"
            "  - much/far/a lot -> 1.5x\n"
            "- If relative-only but no usable history delta exists, keep rule_candidate unchanged.\n"
            "\n"
            "Computation rule:\n"
            "- Start from rule_candidate.target_pose as the base pose.\n"
            "- Apply deltas for each requested direction.\n"
            "- If multiple directions are requested (e.g., 'forward and left a little'), apply both.\n"
            "- If transcript is ambiguous and not a relative-only follow-up, return rule_candidate exactly.\n"
            "- pose_id should be:\n"
            "  - rule_candidate.pose_id if you returned it unchanged,\n"
            "  - otherwise a short descriptive id like 'nl_forward_small', 'nl_left_max', 'nl_back_small', 'nl_relative_more'.\n"
            "\n"
            f"transcript: {transcript}\n"
            f"intent: {json.dumps(intent, ensure_ascii=False)}\n"
            f"rule_candidate: {json.dumps(candidate, ensure_ascii=False)}\n"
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
