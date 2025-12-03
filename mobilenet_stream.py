#!/usr/bin/env python3
"""
Standalone MobileNetSSD detection on live camera stream.

Draws bounding boxes for detected persons and reports motion via background subtraction.
GPIO/PIR logic is not included; this is purely for testing MobileNet on Raspberry Pi.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

PERSON_CLASS_ID = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MobileNetSSD detection on live camera.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (e.g. 0 for /dev/video0).")
    parser.add_argument("--prototxt", required=True, help="Path to MobileNetSSD deploy .prototxt.")
    parser.add_argument("--weights", required=True, help="Path to MobileNetSSD .caffemodel.")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold.")
    parser.add_argument("--movement-threshold", type=float, default=600.0, help="Pixels to confirm motion.")
    parser.add_argument("--mirror", action="store_true", help="Show mirrored preview.")
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable OpenCV windows (useful for headless environments).",
    )
    return parser.parse_args()


@dataclass
class DetectionResult:
    has_person: bool
    moving_person: bool
    box: Optional[Tuple[int, int, int, int]]
    confidence: float


class MobileNetStream:
    def __init__(self, prototxt: str, weights: str, confidence: float, movement_threshold: float):
        self.net = cv2.dnn.readNetFromCaffe(prototxt, weights)
        self.conf_threshold = confidence
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, detectShadows=True)
        self.movement_threshold = movement_threshold

    def analyze(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()

        best = DetectionResult(False, False, None, 0.0)
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            class_id = int(detections[0, 0, i, 1])
            if class_id != PERSON_CLASS_ID or conf < self.conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            moving = self._is_box_moving(frame, x1, y1, x2, y2)
            best = DetectionResult(True, moving, (x1, y1, x2, y2), conf)
            if moving:
                break
        return best

    def _is_box_moving(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
        mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        roi = thresh[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        return cv2.countNonZero(roi) >= self.movement_threshold


def main() -> None:
    args = parse_args()
    stream = MobileNetStream(args.prototxt, args.weights, args.confidence, args.movement_threshold)
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"Не удалось открыть камеру с индексом {args.camera}", file=sys.stderr)
        sys.exit(1)

    display_enabled = not args.no_display
    if display_enabled and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print("DISPLAY не найден, отключаю окна OpenCV (работа в headless-режиме).")
        display_enabled = False

    print("MobileNet stream запущен. Нажмите Q/Esc для выхода.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Камера перестала отдавать кадры.", file=sys.stderr)
                break

            result = stream.analyze(frame)
            status = "moving person" if result.moving_person else ("person" if result.has_person else "no person")
            print(f"[{time.strftime('%H:%M:%S')}] status={status} conf={result.confidence:.2f}", end="\r")

            overlay = frame.copy()
            if result.box:
                x1, y1, x2, y2 = result.box
                color = (0, 255, 0) if result.moving_person else (0, 0, 255)
                label = f"person {result.confidence:.2f}"
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(overlay, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                motion_label = "moving" if result.moving_person else "static"
                cv2.putText(overlay, motion_label, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            key = -1
            if display_enabled:
                try:
                    cv2.imshow("MobileNet stream", overlay)
                    if args.mirror:
                        cv2.imshow("MobileNet mirror", cv2.flip(overlay, 1))
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    print(f"Не удалось открыть окно OpenCV ({exc}). Отключаю отображение.", file=sys.stderr)
                    display_enabled = False
            else:
                time.sleep(0.01)
            if key in (ord("q"), 27):
                break
    finally:
        cap.release()
        if display_enabled:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
