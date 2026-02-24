"""Schema and safety validator for command JSON payloads."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

from jsonschema import ValidationError as JsonSchemaValidationError
from jsonschema import validate as jsonschema_validate
import yaml


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str]


class CommandJsonValidator:
    """Validates command request payloads against schema and safety rules."""

    def __init__(self, schema: dict[str, Any], safety_rules: dict[str, Any]):
        self.schema = schema
        self.safety_rules = safety_rules

    def validate(self, payload: dict[str, Any]) -> ValidationResult:
        errors: list[str] = []

        # 1) Validate interface contract first.
        try:
            jsonschema_validate(instance=payload, schema=self.schema)
        except JsonSchemaValidationError as exc:
            errors.append(f'schema: {exc.message}')

        # 2) Then enforce workspace safety bounds from YAML.
        target_pose = payload.get('target_pose', {})
        workspace = self.safety_rules.get('workspace', {})

        for axis in ('x', 'y', 'z'):
            axis_cfg = workspace.get(axis, {})
            min_v = axis_cfg.get('min')
            max_v = axis_cfg.get('max')
            value = target_pose.get(axis)

            if value is None:
                errors.append(f'missing target_pose.{axis}')
                continue
            if min_v is not None and value < min_v:
                errors.append(f'target_pose.{axis}={value} below min={min_v}')
            if max_v is not None and value > max_v:
                errors.append(f'target_pose.{axis}={value} above max={max_v}')

        # 3) Enforce planar angle bounds from base coordinates (e.g., 180-degree front arc).
        self._validate_azimuth_and_quadrant(target_pose, errors)

        allowed_frame_id = self.safety_rules.get('allowed_frame_id')
        if allowed_frame_id and payload.get('frame_id') != allowed_frame_id:
            errors.append(
                f"frame_id '{payload.get('frame_id')}' != '{allowed_frame_id}'"
            )

        allowed_units = self.safety_rules.get('allowed_units')
        if allowed_units and payload.get('units') != allowed_units:
            errors.append(f"units '{payload.get('units')}' != '{allowed_units}'")

        return ValidationResult(is_valid=(len(errors) == 0), errors=errors)

    def _validate_azimuth_and_quadrant(
        self,
        target_pose: dict[str, Any],
        errors: list[str],
    ) -> None:
        angular_cfg = self.safety_rules.get('angular', {})
        if not angular_cfg:
            return

        x = target_pose.get('x')
        y = target_pose.get('y')
        if x is None or y is None:
            return

        origin_cfg = angular_cfg.get('origin', {})
        origin_x = float(origin_cfg.get('x', 0.0))
        origin_y = float(origin_cfg.get('y', 0.0))
        dx = float(x) - origin_x
        dy = float(y) - origin_y

        # Axis boundary points are treated as inclusive so exactly-front positions remain valid.
        azimuth_deg = math.degrees(math.atan2(dy, dx))
        az_cfg = angular_cfg.get('azimuth_deg', {})
        az_min = az_cfg.get('min')
        az_max = az_cfg.get('max')

        if az_min is not None and azimuth_deg < float(az_min):
            errors.append(
                f'azimuth_deg={azimuth_deg:.2f} below min={float(az_min):.2f}'
            )
        if az_max is not None and azimuth_deg > float(az_max):
            errors.append(
                f'azimuth_deg={azimuth_deg:.2f} above max={float(az_max):.2f}'
            )

        allowed_quadrants = angular_cfg.get('allowed_quadrants')
        if not allowed_quadrants:
            return

        quadrant = self._quadrant(dx, dy)
        normalized_allowed = {int(q) for q in allowed_quadrants}
        if quadrant not in normalized_allowed:
            errors.append(
                f'quadrant={quadrant} not in allowed_quadrants={sorted(normalized_allowed)}'
            )

    @staticmethod
    def _quadrant(dx: float, dy: float) -> int:
        if dx >= 0.0 and dy >= 0.0:
            return 1
        if dx < 0.0 and dy >= 0.0:
            return 2
        if dx < 0.0 and dy < 0.0:
            return 3
        return 4


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open('r', encoding='utf-8') as stream:
        return yaml.safe_load(stream) or {}


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open('r', encoding='utf-8') as stream:
        return json.load(stream)
