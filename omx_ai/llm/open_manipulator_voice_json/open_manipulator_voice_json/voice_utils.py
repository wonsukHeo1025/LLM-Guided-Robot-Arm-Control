"""VAD(Voice Activity Detection) 상태 관리 유틸리티."""

from __future__ import annotations

from typing import Any

import numpy as np


class VadState:
    """단일 마이크 루프 반복당 호출되는 간단한 에너지 기반 VAD 상태 머신."""

    def __init__(self) -> None:
        self._recording = False
        self._buffered: list[np.ndarray] = []
        self._silence_ms = 0
        self._total_ms = 0

    def update(
        self,
        frame: np.ndarray,
        rms: float,
        vad_cfg: dict[str, Any],
    ) -> np.ndarray | None:
        """프레임 하나를 받아 VAD 상태를 갱신하고, 발화 구간이 완성되면 반환한다.

        Args:
            frame: 단일 채널 float32 오디오 프레임.
            rms: 해당 프레임의 RMS 에너지.
            vad_cfg: stt_rules.yaml의 vad 섹션.

        Returns:
            발화 구간이 완성됐으면 float32 numpy 배열, 아직 미완성이면 None.
        """
        frame_ms = int(vad_cfg.get('frame_ms', 250))
        start_th = float(vad_cfg.get('start_threshold', 0.015))
        end_th = float(vad_cfg.get('end_threshold', 0.010))
        end_silence_ms = int(vad_cfg.get('end_silence_ms', 900))
        max_segment_ms = int(vad_cfg.get('max_segment_ms', 8000))

        if not self._recording:
            if rms >= start_th:
                self._recording = True
                self._buffered = [frame]
                self._silence_ms = 0
                self._total_ms = frame_ms
            return None

        self._buffered.append(frame)
        self._total_ms += frame_ms

        if rms < end_th:
            self._silence_ms += frame_ms
        else:
            self._silence_ms = 0

        # 무음 지속 또는 최대 길이 도달 시 발화 구간 종료
        if self._silence_ms >= end_silence_ms or self._total_ms >= max_segment_ms:
            segment = (
                np.concatenate(self._buffered, axis=0)
                if self._buffered
                else np.array([], dtype=np.float32)
            )
            self._reset()
            return segment.astype(np.float32)

        return None

    def _reset(self) -> None:
        self._recording = False
        self._buffered = []
        self._silence_ms = 0
        self._total_ms = 0
