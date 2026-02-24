"""Speech-to-text engine wrapper (Whisper 기반, transformers pipeline 사용)."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np


class STTEngine:
    """STT 래퍼 – openai/whisper 계열 모델을 transformers ASR pipeline으로 구동.

    stt_rules.yaml 의 stt 섹션을 읽어 모델과 디바이스를 결정한다.
    backend: whisper | mock
    model_name: openai/whisper-large-v3 (기본값, 영어 최고 정확도)
               openai/whisper-medium    (빠르지만 정확도 낮음)
               openai/whisper-base      (매우 빠름, 정확도 낮음)
    language: english | korean | auto (config에서 지정)
    """

    def __init__(self, stt_config: dict[str, Any], logger: logging.Logger):
        self.cfg = stt_config
        self.logger = logger
        self.backend = str(stt_config.get('backend', 'whisper'))
        self.model_name = str(stt_config.get('model_name', 'openai/whisper-large-v3'))
        self.language = str(stt_config.get('language', 'english'))  # yaml에서 읽음
        self._pipe = None
        self._init_failed = False

    def transcribe_audio(self, audio: np.ndarray, sample_rate: int) -> str:
        if audio.size == 0:
            return ''

        if self.backend == 'mock':
            return str(self.cfg.get('mock_transcript', '')).strip()

        if self._pipe is None and not self._init_failed:
            self._init_pipeline()

        if self._pipe is None:
            return ''

        try:
            return self._run_inference(audio, sample_rate)
        except Exception as exc:
            self.logger.error(f'STT inference failed: {exc}')
            return ''

    def _run_inference(self, audio: np.ndarray, sample_rate: int) -> str:
        """모델 종류에 따라 추론 파라미터를 분기하여 호출."""
        inputs = {'array': audio.astype(np.float32), 'sampling_rate': sample_rate}

        if 'whisper' in self.model_name.lower() and self.language != 'auto':
            result = self._pipe(
                inputs,
                generate_kwargs={'language': self.language, 'task': 'transcribe'},
            )
        else:
            result = self._pipe(inputs)

        raw_text = result.get('text', '') if isinstance(result, dict) else str(result)
        return str(raw_text).strip()

    def _init_pipeline(self) -> None:
        try:
            from transformers import pipeline
        except Exception as exc:
            self._init_failed = True
            self.logger.error(f'transformers import failed for STT: {exc}')
            return

        device = self.cfg.get('device', 'auto')
        if device == 'auto':
            device = self._auto_device()

        try:
            import torch
            # MPS는 float16에서 garbage output 버그 존재 → float32 강제
            is_cuda = torch.cuda.is_available()
            if str(device) == 'mps' or not is_cuda:
                torch_dtype = torch.float32
            else:
                torch_dtype = torch.float16
            self._pipe = pipeline(
                'automatic-speech-recognition',
                model=self.model_name,
                device=device,
                torch_dtype=torch_dtype,
            )
            self.logger.info(
                f'STT pipeline initialized: model={self.model_name}, device={device}, dtype={torch_dtype}'
            )
        except Exception as exc:
            self._init_failed = True
            self._pipe = None
            self.logger.error(f'Failed to initialize STT pipeline: {exc}')

    @staticmethod
    def _auto_device() -> int | str:
        """CUDA → MPS → CPU 순으로 사용 가능한 디바이스를 탐지."""
        try:
            import torch
            if torch.cuda.is_available():
                return 0           # CUDA GPU (인덱스 0)
            if torch.backends.mps.is_available():
                return 'mps'       # Apple Silicon GPU
        except Exception:
            pass
        return -1                  # CPU fallback
