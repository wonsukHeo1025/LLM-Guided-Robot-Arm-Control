"""ONNXRuntime YOLOv8 person detector."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception as exc:  # pragma: no cover - runtime environment dependent
    ort = None
    _ORT_IMPORT_ERROR = exc
else:
    _ORT_IMPORT_ERROR = None


@dataclass
class Detection:
    bbox_xyxy: tuple[float, float, float, float]
    conf: float


class YoloRuntime:
    """Minimal YOLOv8 ONNX runtime for class-id based detection."""

    def __init__(
        self,
        model_path: str,
        input_size: int,
        conf_th: float,
        iou_th: float,
        class_id: int,
        max_det: int,
        providers: list[str] | None = None,
    ) -> None:
        if ort is None:
            raise RuntimeError(f'onnxruntime import failed: {_ORT_IMPORT_ERROR}')

        self.model_path = str(Path(model_path).expanduser())
        self.input_size = int(input_size)
        self.conf_th = float(conf_th)
        self.iou_th = float(iou_th)
        self.class_id = int(class_id)
        self.max_det = int(max_det)

        # 모델 파일 존재 여부를 미리 확인해서 명확한 에러 메시지 제공
        model_file = Path(self.model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f'YOLO 모델 파일을 찾을 수 없습니다: {self.model_path}\n'
                f'yolov8n.onnx를 ~/open_manipulator_mvp/models/ 경로에 배치해주세요.'
            )

        try:
            if providers:
                self.session = ort.InferenceSession(self.model_path, providers=providers)
            else:
                self.session = ort.InferenceSession(self.model_path)
        except Exception as exc:
            raise RuntimeError(f'ONNX 세션 초기화 실패 (모델: {self.model_path}): {exc}') from exc

        self.input_name = self.session.get_inputs()[0].name

    def detect_persons(self, bgr_image: np.ndarray) -> list[Detection]:
        if bgr_image is None or bgr_image.size == 0:
            return []

        # Preprocess -> run inference -> decode boxes -> NMS.
        blob, scale, pad_w, pad_h = self._preprocess(bgr_image)
        outputs = self.session.run(None, {self.input_name: blob})
        if not outputs:
            return []

        raw = outputs[0]
        decoded = self._decode(raw, bgr_image.shape[1], bgr_image.shape[0], scale, pad_w, pad_h)
        return self._nms(decoded)

    def _preprocess(self, bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        h, w = bgr.shape[:2]
        target = self.input_size
        scale = min(target / w, target / h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))

        resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((target, target, 3), 114, dtype=np.uint8)

        pad_w = (target - new_w) / 2.0
        pad_h = (target - new_h) / 2.0
        left = int(np.floor(pad_w))
        top = int(np.floor(pad_h))

        canvas[top:top + new_h, left:left + new_w] = resized

        rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None, ...]

        return blob, scale, pad_w, pad_h

    def _decode(
        self,
        output: np.ndarray,
        orig_w: int,
        orig_h: int,
        scale: float,
        pad_w: float,
        pad_h: float,
    ) -> list[Detection]:
        arr = np.array(output)

        # Expected YOLOv8 output shapes: (1,84,8400) or (1,8400,84).
        if arr.ndim != 3:
            return []
        arr = arr[0]
        if arr.shape[0] < arr.shape[1]:
            arr = np.transpose(arr, (1, 0))

        if arr.shape[1] <= 4 + self.class_id:
            return []

        boxes = arr[:, :4]
        cls_scores = arr[:, 4:]
        confs = cls_scores[:, self.class_id]

        keep = confs >= self.conf_th
        boxes = boxes[keep]
        confs = confs[keep]

        detections: list[Detection] = []
        for box, conf in zip(boxes, confs):
            cx, cy, bw, bh = [float(v) for v in box]
            x1 = (cx - bw / 2.0 - pad_w) / scale
            y1 = (cy - bh / 2.0 - pad_h) / scale
            x2 = (cx + bw / 2.0 - pad_w) / scale
            y2 = (cy + bh / 2.0 - pad_h) / scale

            x1 = max(0.0, min(float(orig_w), x1))
            y1 = max(0.0, min(float(orig_h), y1))
            x2 = max(0.0, min(float(orig_w), x2))
            y2 = max(0.0, min(float(orig_h), y2))

            if x2 <= x1 or y2 <= y1:
                continue
            detections.append(Detection((x1, y1, x2, y2), float(conf)))

        return detections

    def _nms(self, detections: list[Detection]) -> list[Detection]:
        if not detections:
            return []

        boxes = np.array([d.bbox_xyxy for d in detections], dtype=np.float32)
        scores = np.array([d.conf for d in detections], dtype=np.float32)

        x1 = boxes[:, 0]
        y1 = boxes[:, 1]
        x2 = boxes[:, 2]
        y2 = boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)

        order = scores.argsort()[::-1]
        keep_idx: list[int] = []

        while order.size > 0 and len(keep_idx) < self.max_det:
            i = int(order[0])
            keep_idx.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            union = areas[i] + areas[order[1:]] - inter
            iou = np.where(union > 0.0, inter / union, 0.0)

            inds = np.nonzero(iou <= self.iou_th)[0]
            order = order[inds + 1]

        return [detections[i] for i in keep_idx]
