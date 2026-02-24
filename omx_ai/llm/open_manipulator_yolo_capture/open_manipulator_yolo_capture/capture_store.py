"""Capture output storage helpers."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2


class CaptureStore:
    """Stores capture image/json and appends jsonl logs."""

    def __init__(self, base_dir: str, jsonl_file: str):
        self.base_dir = Path(base_dir).expanduser()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.base_dir / jsonl_file

    def save_capture(
        self,
        image_bgr,
        command_id: int | None,
        payload: dict[str, Any],
    ) -> tuple[str, str]:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')[:-3]
        cid = 'none' if command_id is None else str(command_id)
        prefix = f'{timestamp}_{cid}'

        image_path = self.base_dir / f'{prefix}.jpg'
        meta_path = self.base_dir / f'{prefix}.json'

        cv2.imwrite(str(image_path), image_bgr)
        with meta_path.open('w', encoding='utf-8') as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)

        return str(image_path), str(meta_path)

    def append_log(self, payload: dict[str, Any]) -> None:
        with self.jsonl_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(payload, ensure_ascii=False) + '\n')
