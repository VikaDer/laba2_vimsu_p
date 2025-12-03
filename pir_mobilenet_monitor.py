#!/usr/bin/env python3
"""
PIR + LED + MobileNetSSD person detection with motion confirmation.

Workflow:
    * SR505 PIR sensor on GPIO triggers capture.
    * LED is turned on while frames are processed.
    * MobileNetSSD detects "person" in the stream and background subtraction
      checks that the detected person is moving.
    * Video windows appear during capture; closing them stops the capture loop.

Model files must be supplied (MobileNetSSD deploy prototxt + caffemodel).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import RPi.GPIO as GPIO

PERSON_CLASS_ID = 15  # MobileNetSSD class index for "person"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PIR-triggered MobileNet person detector.")
    parser.add_argument("--pir-pin", type=int, default=27, help="BCM pin of SR505 output.")
    parser.add_argument("--led-pin", type=int, default=17, help="BCM pin of LED.")
    parser.add_argument("--device", type=int, default=0, help="Camera index (0 => /dev/video0).")
    parser.add_argument("--prototxt", required=True, help="Path to MobileNetSSD deploy .prototxt.")
    parser.add_argument("--weights", required=True, help="Path to MobileNetSSD .caffemodel weights.")
    parser.add_argument("--confidence", type=float, default=0.5, help="Confidence threshold for detections.")
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=600.0,
        help="Minimum moving pixels inside bounding box to confirm motion.",
    )
    parser.add_argument("--capture-seconds", type=float, default=8.0, help="Capture duration after trigger.")
    parser.add_argument("--interval", type=float, default=0.1, help="Polling interval for PIR (seconds).")
    parser.add_argument("--mirror", action="store_true", help="Display mirrored window alongside stream.")
    parser.add_argument("--no-stream", dest="stream", action="store_false", help="Disable live stream window.")
    parser.add_argument("--no-display", action="store_true", help="Disable all OpenCV windows (headless mode).")
    parser.set_defaults(stream=True)
    return parser.parse_args()


def setup_gpio(pir_pin: int, led_pin: int) -> None:
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pir_pin, GPIO.IN)
    GPIO.setup(led_pin, GPIO.OUT, initial=GPIO.LOW)


def cleanup_gpio() -> None:
    GPIO.cleanup()


def open_capture(device: Union[int, str]) -> cv2.VideoCapture:
    if isinstance(device, str) and device.isdigit():
        device = int(device)
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру {device}.")
    return cap


def mirror_frame(frame: np.ndarray) -> np.ndarray:
    return cv2.flip(frame, 1)


@dataclass
class DetectionResult:
    has_person: bool
    moving_person: bool
    box: Optional[Tuple[int, int, int, int]]
    confidence: float = 0.0


class MobileNetPersonDetector:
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

        best_result = DetectionResult(has_person=False, moving_person=False, box=None, confidence=0.0)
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
            best_result = DetectionResult(True, moving, (x1, y1, x2, y2), conf)
            if moving:
                break  # already confirmed moving person
        return best_result

    def _is_box_moving(self, frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
        mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        roi = thresh[y1:y2, x1:x2]
        if roi.size == 0:
            return False
        motion_pixels = cv2.countNonZero(roi)
        return motion_pixels >= self.movement_threshold


def build_status_frame(text: str) -> np.ndarray:
    img = np.zeros((130, 420, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def capture_with_detection(device, duration, detector: MobileNetPersonDetector, mirror: bool, stream: bool) -> DetectionResult:
    cap = open_capture(device)
    start = time.time()
    status_window = "Recording status"
    status_frame = build_status_frame("Ведётся видеосъёмка")
    result = DetectionResult(False, False, None, 0.0)
    stream_window = "Camera stream"
    try:
        if stream:
            cv2.imshow(status_window, status_frame)
        while time.time() - start < duration:
            if stream:
                if cv2.getWindowProperty(status_window, cv2.WND_PROP_VISIBLE) < 1:
                    print("Окно статуса закрыто пользователем. Останавливаю съёмку.")
                    break
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Камера перестала отдавать кадры.")

            current = detector.analyze(frame)
            result = current if current.moving_person or current.has_person else result

            overlay = frame.copy()
            if current.box:
                x1, y1, x2, y2 = current.box
                color = (0, 0, 255) if not current.moving_person else (0, 255, 0)
                label = f"person {current.confidence:.2f}"
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(overlay, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                motion_label = "moving" if current.moving_person else "static"
                cv2.putText(overlay, motion_label, (x1, y2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            if stream:
                try:
                    cv2.imshow(status_window, status_frame)
                    cv2.imshow(stream_window, overlay)
                    if mirror:
                        cv2.imshow("Camera mirror", mirror_frame(overlay))
                    key = cv2.waitKey(1) & 0xFF
                except cv2.error as exc:
                    print(f"Не удалось открыть окно OpenCV ({exc}). Скрываю поток.", file=sys.stderr)
                    stream = False
                    key = -1
                if key in (ord("q"), 27):
                    print("Пользователь остановил поток.")
                    break
            else:
                time.sleep(0.01)
        return result
    finally:
        cap.release()
        if stream:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    setup_gpio(args.pir_pin, args.led_pin)
    detector = MobileNetPersonDetector(
        prototxt=args.prototxt,
        weights=args.weights,
        confidence=args.confidence,
        movement_threshold=args.movement_threshold,
    )
    display_enabled = args.stream and not args.no_display
    if display_enabled and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print("DISPLAY не найден, отключаю окна OpenCV.")
        display_enabled = False

    print("Скрипт запущен. Ожидание движения PIR...")
    last_state = 0
    try:
        while True:
            state = GPIO.input(args.pir_pin)
            if state and not last_state:
                print("PIR: движение обнаружено. Включаю LED и запускаю MobileNet.")
                GPIO.output(args.led_pin, GPIO.HIGH)
                try:
                    result = capture_with_detection(
                        args.device,
                        args.capture_seconds,
                        detector,
                        mirror=args.mirror,
                        stream=display_enabled,
                    )
                    if result.moving_person:
                        print("MobileNet: найден движущийся человек.")
                    elif result.has_person:
                        print("MobileNet: человек найден, но движения недостаточно.")
                    else:
                        print("MobileNet: человек не обнаружен.")
                except Exception as exc:
                    print(f"Ошибка при работе с камерой/нейросетью: {exc}", file=sys.stderr)
                finally:
                    GPIO.output(args.led_pin, GPIO.LOW)
                time.sleep(1.0)
            elif not state and last_state:
                print("PIR: движение прекратилось.")
            last_state = state
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nОстановка по Ctrl+C")
    finally:
        cleanup_gpio()
        if display_enabled:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()
