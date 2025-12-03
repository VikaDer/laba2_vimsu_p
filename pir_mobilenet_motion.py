#!/usr/bin/env python3
"""
PIR + LED + MobileNetSSD + frame-difference motion detector.

Scenario:
    * PIR sensor (e.g., SR505) on GPIO detects motion.
    * LED turns on and camera capture starts.
    * MobileNetSSD detects person, and frame-difference detector measures movement percentage.
    * Reports whether a moving person is present; optional preview windows like mobilenet_stream.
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

PERSON_CLASS_ID = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PIR-triggered MobileNet with frame-diff motion detection.")
    parser.add_argument("--pir-pin", type=int, default=27, help="BCM pin of PIR sensor output.")
    parser.add_argument("--led-pin", type=int, default=17, help="BCM pin of LED.")
    parser.add_argument("--camera", type=int, default=0, help="Camera index (0 => /dev/video0).")
    parser.add_argument("--prototxt", required=True, help="Path to MobileNetSSD deploy prototxt.")
    parser.add_argument("--weights", required=True, help="Path to MobileNetSSD caffemodel.")
    parser.add_argument("--confidence", type=float, default=0.5, help="Detection confidence threshold.")
    parser.add_argument("--capture-seconds", type=float, default=8.0, help="Processing duration after trigger.")
    parser.add_argument("--interval", type=float, default=0.1, help="Polling interval for PIR (seconds).")
    parser.add_argument(
        "--motion-threshold",
        type=float,
        default=1.5,
        help="Percentage of changed pixels indicating movement (0-100).",
    )
    parser.add_argument("--mirror", action="store_true", help="Show mirrored camera preview.")
    parser.add_argument("--no-display", action="store_true", help="Disable OpenCV windows (headless mode).")
    return parser.parse_args()


def setup_gpio(pir_pin: int, led_pin: int) -> None:
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pir_pin, GPIO.IN)
    GPIO.setup(led_pin, GPIO.OUT, initial=GPIO.LOW)


def cleanup_gpio() -> None:
    GPIO.cleanup()


def open_capture(camera_index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру с индексом {camera_index}")
    return cap


@dataclass
class DetectionResult:
    has_person: bool
    box: Optional[Tuple[int, int, int, int]]
    confidence: float


class MobileNetDetector:
    def __init__(self, prototxt: str, weights: str, confidence: float):
        self.net = cv2.dnn.readNetFromCaffe(prototxt, weights)
        self.threshold = confidence

    def detect(self, frame: np.ndarray) -> DetectionResult:
        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 0.007843, (300, 300), 127.5)
        self.net.setInput(blob)
        detections = self.net.forward()

        best = DetectionResult(False, None, 0.0)
        for i in range(detections.shape[2]):
            conf = float(detections[0, 0, i, 2])
            class_id = int(detections[0, 0, i, 1])
            if class_id != PERSON_CLASS_ID or conf < self.threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w - 1, x2), min(h - 1, y2)
            best = DetectionResult(True, (x1, y1, x2, y2), conf)
            break
        return best


class FrameMotionDetector:
    def __init__(self, threshold_percent: float):
        self.prev_gray: Optional[np.ndarray] = None
        self.threshold_percent = threshold_percent

    def update(self, frame: np.ndarray) -> float:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        changed = cv2.countNonZero(thresh)
        total = thresh.size
        percent = (changed / total) * 100.0
        self.prev_gray = gray
        return percent

    def is_moving(self, percent: float) -> bool:
        return percent >= self.threshold_percent


def build_status_frame(text: str) -> np.ndarray:
    img = np.zeros((130, 420, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def capture_cycle(
    camera_index: int,
    duration: float,
    detector: MobileNetDetector,
    motion_detector: FrameMotionDetector,
    mirror: bool,
    display_enabled: bool,
) -> Tuple[bool, bool]:
    cap = open_capture(camera_index)
    status_window = "Recording status"
    stream_window = "Camera stream"
    status_frame = build_status_frame("Ведётся видеосъёмка")
    start = time.time()
    found_person = False
    moving_person = False
    try:
        if display_enabled:
            cv2.imshow(status_window, status_frame)
        while time.time() - start < duration:
            if display_enabled:
                if cv2.getWindowProperty(status_window, cv2.WND_PROP_VISIBLE) < 1:
                    print("Окно статуса закрыто пользователем. Завершение съёмки.")
                    break
                cv2.imshow(status_window, status_frame)

            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Камера перестала отдавать кадры.")

            detection = detector.detect(frame)
            motion_percent = motion_detector.update(frame)
            is_moving = motion_detector.is_moving(motion_percent)
            if detection.has_person:
                found_person = True
                if is_moving:
                    moving_person = True

            overlay = frame.copy()
            if detection.box:
                x1, y1, x2, y2 = detection.box
                color = (0, 255, 0) if is_moving else (0, 0, 255)
                label = f"person {detection.confidence:.2f}"
                cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
                cv2.putText(overlay, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            cv2.putText(
                overlay,
                f"motion {motion_percent:.2f}%",
                (10, overlay.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            if display_enabled:
                cv2.imshow(stream_window, overlay)
                if mirror:
                    cv2.imshow("Camera mirror", cv2.flip(overlay, 1))
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    print("Пользователь остановил поток.")
                    break
            else:
                time.sleep(0.01)
        return found_person, moving_person
    finally:
        cap.release()
        if display_enabled:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    setup_gpio(args.pir_pin, args.led_pin)
    detector = MobileNetDetector(args.prototxt, args.weights, args.confidence)
    motion_detector = FrameMotionDetector(args.motion_threshold)

    display_enabled = not args.no_display
    if display_enabled and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        print("DISPLAY не найден, окна будут отключены.")
        display_enabled = False

    print("Сценарий запущен. Ожидание PIR...")
    last_state = 0
    try:
        while True:
            state = GPIO.input(args.pir_pin)
            if state and not last_state:
                print("PIR: движение обнаружено. Включаю LED и анализ видеопотока.")
                GPIO.output(args.led_pin, GPIO.HIGH)
                motion_detector.prev_gray = None
                try:
                    found, moving = capture_cycle(
                        args.camera,
                        args.capture_seconds,
                        detector,
                        motion_detector,
                        args.mirror,
                        display_enabled,
                    )
                    if moving:
                        print("Результат: обнаружен движущийся человек.")
                    elif found:
                        print("Результат: человек обнаружен, но движение недостаточно.")
                    else:
                        print("Результат: человек не обнаружен.")
                except Exception as exc:
                    print(f"Ошибка в процессе видеосъёмки: {exc}", file=sys.stderr)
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
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
