#!/usr/bin/env python3
"""ROS2 YOLO worker: subscribes image + command_request and saves captures."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import yaml

from .capture_store import CaptureStore
from .yolo_runtime import YoloRuntime


class CaptureWorker(Node):
    """YOLO capture worker module."""

    def __init__(self) -> None:
        super().__init__('capture_worker')

        self.declare_parameter('image_topic', '/camera1/image_raw')
        self.declare_parameter('yolo_rules_path', '')
        self.declare_parameter('capture_rules_path', '')

        image_topic = self.get_parameter('image_topic').value
        yolo_rules_path = self.get_parameter('yolo_rules_path').value
        capture_rules_path = self.get_parameter('capture_rules_path').value

        self.yolo_rules = self._load_yaml(yolo_rules_path)
        self.capture_rules = self._load_yaml(capture_rules_path)

        yolo_model_cfg = self.yolo_rules.get('model', {})
        detect_cfg = self.yolo_rules.get('detection', {})

        providers = yolo_model_cfg.get('providers', None)

        self.runtime = YoloRuntime(
            model_path=str(Path(yolo_model_cfg.get('path', '')).expanduser()),
            input_size=int(yolo_model_cfg.get('input_size', 640)),
            conf_th=float(detect_cfg.get('conf_th', 0.4)),
            iou_th=float(detect_cfg.get('iou_th', 0.5)),
            class_id=int(detect_cfg.get('class_id', 0)),
            max_det=int(detect_cfg.get('max_det', 10)),
            providers=providers,
        )

        capture_cfg = self.capture_rules.get('capture', {})
        output_cfg = self.capture_rules.get('output', {})

        self.verify_frames = int(capture_cfg.get('verify_frames', 3))
        self.min_persons = int(capture_cfg.get('min_persons', 1))
        self.command_timeout_sec = float(capture_cfg.get('command_timeout_sec', 10.0))
        self.frame_timeout_sec = float(capture_cfg.get('frame_timeout_sec', 3.0))

        self.store = CaptureStore(
            base_dir=str(Path(output_cfg.get('base_dir', '~/open_manipulator_mvp/captures')).expanduser()),
            jsonl_file=str(output_cfg.get('jsonl_file', 'captures.log.jsonl')),
        )

        topics_cfg = self.capture_rules.get('topics', {})
        self.command_request_topic = str(topics_cfg.get('command_request', '/mvp/command_request'))
        self.detections_topic = str(topics_cfg.get('detections', '/mvp/detections'))
        self.capture_result_topic = str(topics_cfg.get('capture_result', '/mvp/capture_result'))

        self.active_command_id: int | None = None
        self.active_started_at: float | None = None
        self.last_frame_at: float | None = None
        self.consecutive_hits = 0
        self.last_infer_at = 0.0
        self.publish_interval = 1.0 / max(float(detect_cfg.get('publish_rate_hz', 5.0)), 0.1)

        self.latest_frame = None

        self.command_sub = self.create_subscription(
            String,
            self.command_request_topic,
            self._on_command_request,
            10,
        )
        self.image_sub = self.create_subscription(
            Image,
            image_topic,
            self._on_image,
            10,
        )

        self.detection_pub = self.create_publisher(String, self.detections_topic, 10)
        self.capture_pub = self.create_publisher(String, self.capture_result_topic, 10)

        self.timer = self.create_timer(0.5, self._on_timer)

        self.get_logger().info(
            f'Capture worker started. image_topic={image_topic}, command_topic={self.command_request_topic}'
        )

    def _on_command_request(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warning('Ignoring invalid command_request JSON')
            return

        status = payload.get('status')
        if status != 'requested':
            return

        command_id = payload.get('command_id')
        if command_id is None:
            return

        self.active_command_id = int(command_id)
        self.active_started_at = self.get_clock().now().nanoseconds / 1e9
        self.consecutive_hits = 0
        self.get_logger().info(f'Active command set: {self.active_command_id}')

    def _on_image(self, msg: Image) -> None:
        frame = self._image_to_bgr(msg)
        if frame is None:
            return

        now_sec = self.get_clock().now().nanoseconds / 1e9
        self.last_frame_at = now_sec
        self.latest_frame = frame

        if now_sec - self.last_infer_at < self.publish_interval:
            return
        self.last_infer_at = now_sec

        detections = self.runtime.detect_persons(frame)
        persons_count = len(detections)
        best_conf = max((d.conf for d in detections), default=0.0)
        bboxes_norm = [self._normalize_bbox(d.bbox_xyxy, frame.shape[1], frame.shape[0]) for d in detections]

        status = 'ok' if persons_count > 0 else 'no_person'
        event_payload = {
            'schema_version': '1.0.0',
            'command_id': self.active_command_id,
            'persons_count': persons_count,
            'best_conf': round(float(best_conf), 4),
            'bbox_list': bboxes_norm,
            'status': status,
        }
        self._publish_json(self.detection_pub, event_payload)

        # Detection stream can run with no active command; capture only when command is active.
        if self.active_command_id is None:
            return

        if persons_count >= self.min_persons:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        # Require stable multi-frame confirmation before saving an image.
        if self.consecutive_hits < self.verify_frames:
            return

        capture_meta = {
            'schema_version': '1.0.0',
            'command_id': self.active_command_id,
            'status': 'captured',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'persons_count': persons_count,
            'best_conf': round(float(best_conf), 4),
            'bbox_list': bboxes_norm,
        }
        image_path, meta_path = self.store.save_capture(frame, self.active_command_id, capture_meta)

        result_payload = {
            'schema_version': '1.0.0',
            'command_id': self.active_command_id,
            'status': 'captured',
            'saved_image_path': image_path,
            'saved_meta_path': meta_path,
            'persons_count': persons_count,
            'best_conf': round(float(best_conf), 4),
        }
        self.store.append_log(result_payload)
        self._publish_json(self.capture_pub, result_payload)

        self.active_command_id = None
        self.active_started_at = None
        self.consecutive_hits = 0

    def _on_timer(self) -> None:
        if self.active_command_id is None:
            return

        now_sec = self.get_clock().now().nanoseconds / 1e9
        elapsed = now_sec - (self.active_started_at or now_sec)

        # 명령이 활성화된 이후 frame_timeout_sec 이상 프레임이 없으면 no_frame 처리.
        # active_started_at 기준으로 판단해야 명령 직후 즉시 타임아웃 되는 것을 방지.
        last_frame_ok = (
            self.last_frame_at is not None
            and (now_sec - self.last_frame_at) <= self.frame_timeout_sec
        )
        if elapsed > self.frame_timeout_sec and not last_frame_ok:
            payload = {
                'schema_version': '1.0.0',
                'command_id': self.active_command_id,
                'status': 'no_frame',
            }
            self.store.append_log(payload)
            self._publish_json(self.capture_pub, payload)
            self._reset_active()
            return

        # 명령 전체 타임아웃 내 stable person 검출에 실패하면 no_person으로 종료.
        if elapsed > self.command_timeout_sec:
            payload = {
                'schema_version': '1.0.0',
                'command_id': self.active_command_id,
                'status': 'no_person',
            }
            self.store.append_log(payload)
            self._publish_json(self.capture_pub, payload)
            self._reset_active()

    def _reset_active(self) -> None:
        self.active_command_id = None
        self.active_started_at = None
        self.consecutive_hits = 0

    def _image_to_bgr(self, msg: Image):
        try:
            if msg.encoding not in ('bgr8', 'rgb8', 'mono8'):
                return None

            if msg.encoding in ('bgr8', 'rgb8'):
                channels = 3
                expected_step = msg.width * channels
                if msg.step < expected_step:
                    return None
                arr = np.frombuffer(msg.data, dtype=np.uint8)
                arr = arr.reshape((msg.height, msg.step // channels, channels))[:, :msg.width, :]
                if msg.encoding == 'rgb8':
                    arr = arr[:, :, ::-1]
                return arr.copy()

            arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.step))[:, :msg.width]
            return np.stack([arr, arr, arr], axis=2)
        except Exception:
            return None

    @staticmethod
    def _normalize_bbox(bbox_xyxy: tuple[float, float, float, float], width: int, height: int) -> list[float]:
        x1, y1, x2, y2 = bbox_xyxy
        return [
            round(float(x1) / max(width, 1), 6),
            round(float(y1) / max(height, 1), 6),
            round(float(x2) / max(width, 1), 6),
            round(float(y2) / max(height, 1), 6),
        ]

    @staticmethod
    def _load_yaml(path: str) -> dict[str, Any]:
        with Path(path).expanduser().open('r', encoding='utf-8') as stream:
            return yaml.safe_load(stream) or {}

    @staticmethod
    def _publish_json(pub, payload: dict[str, Any]) -> None:
        msg = String()
        msg.data = json.dumps(payload, ensure_ascii=False)
        pub.publish(msg)



def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = CaptureWorker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
