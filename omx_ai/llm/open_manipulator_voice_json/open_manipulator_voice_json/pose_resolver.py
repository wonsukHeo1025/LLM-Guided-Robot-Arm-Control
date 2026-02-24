"""Intent parsing and safe pose selection utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class IntentHint:
    direction: str
    magnitude: str
    z_hint: str


class PoseResolver:
    """Parses Korean intent tokens and resolves a candidate safe pose."""

    def __init__(self, intent_rules: dict[str, Any], pose_rules: dict[str, Any]):
        self.intent_rules = intent_rules
        self.pose_rules = pose_rules

    def strip_wakeword(self, transcript: str, wakeword: str) -> str:
        """대소문자 무시하여 웨이크워드 제거."""
        import re
        text = transcript.strip()
        return re.sub(re.escape(wakeword), '', text, flags=re.IGNORECASE).strip()

    def parse_intent(self, text: str) -> IntentHint:
        direction = self._pick_direction(text)
        magnitude = self._pick_magnitude(text)
        z_hint = self._pick_z_hint(text)
        return IntentHint(direction=direction, magnitude=magnitude, z_hint=z_hint)

    def select_pose(self, intent: IntentHint) -> dict[str, Any]:
        safe_poses = self.pose_rules.get('safe_poses', [])

        # 1) direction + magnitude + z_hint 완전 일치
        for pose in safe_poses:
            if (
                pose.get('direction') == intent.direction
                and pose.get('magnitude') == intent.magnitude
                and pose.get('z_hint', 'neutral') == intent.z_hint
            ):
                return self._pose_payload(pose)

        # 2) direction + magnitude 일치 (z_hint 무시)
        for pose in safe_poses:
            if (
                pose.get('direction') == intent.direction
                and pose.get('magnitude') == intent.magnitude
            ):
                return self._pose_payload(pose)

        # 3) direction + z_hint 일치 (magnitude 무시)
        for pose in safe_poses:
            if (
                pose.get('direction') == intent.direction
                and pose.get('z_hint', 'neutral') == intent.z_hint
            ):
                return self._pose_payload(pose)

        # 4) direction-only 폴백
        for pose in safe_poses:
            if pose.get('direction') == intent.direction:
                return self._pose_payload(pose)

        # 5) 최종 기본 포즈 폴백
        default_pose = self.pose_rules.get('default_pose', {'x': 0.2, 'y': 0.0, 'z': 0.15})
        return {
            'pose_id': 'default_pose',
            'target_pose': {
                'x': float(default_pose.get('x', 0.2)),
                'y': float(default_pose.get('y', 0.0)),
                'z': float(default_pose.get('z', 0.15)),
            },
        }

    def _pose_payload(self, pose: dict[str, Any]) -> dict[str, Any]:
        return {
            'pose_id': str(pose.get('id', 'unknown_pose')),
            'target_pose': {
                'x': float(pose.get('x', 0.2)),
                'y': float(pose.get('y', 0.0)),
                'z': float(pose.get('z', 0.15)),
            },
        }

    def _pick_direction(self, text: str) -> str:
        direction_keywords = self.intent_rules.get('direction_keywords', {})
        for direction, words in direction_keywords.items():
            if any(word in text for word in words or []):
                return direction
        return 'center'

    def _pick_magnitude(self, text: str) -> str:
        magnitude_keywords = self.intent_rules.get('magnitude_keywords', {})
        if any(word in text for word in magnitude_keywords.get('large', []) or []):
            return 'large'
        if any(word in text for word in magnitude_keywords.get('small', []) or []):
            return 'small'
        return 'default'

    def _pick_z_hint(self, text: str) -> str:
        z_keywords = self.intent_rules.get('z_keywords', {})
        if any(word in text for word in z_keywords.get('up', []) or []):
            return 'up'
        if any(word in text for word in z_keywords.get('down', []) or []):
            return 'down'
        return 'neutral'
