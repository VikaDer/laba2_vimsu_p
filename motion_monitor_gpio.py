#!/usr/bin/env python3
"""
PIR/LED/camera controller using classic RPi.GPIO access.

Workflow:
    * PIR on a regular digital pin watches for motion.
    * When motion is detected -> LED turns on, camera stream starts.
    * Motion in frames is estimated with a background subtractor.
"""
from __future__ import annotations

import argparse
import sys
import time

import cv2
import RPi.GPIO as GPIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PIR + LED + Camera monitor (RPi.GPIO).")
    parser.add_argument("--pir-pin", type=int, default=27, help="BCM pin number for PIR sensor output.")
    parser.add_argument("--led-pin", type=int, default=17, help="BCM pin number for LED.")
    parser.add_argument("--device", default=0, help="Camera index or /dev/video path.")
    parser.add_argument("--interval", type=float, default=0.1, help="Polling interval for PIR (seconds).")
    parser.add_argument("--capture-seconds", type=float, default=5.0, help="How long to analyze video per trigger.")
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=2500.0,
        help="Pixels in motion mask to confirm movement.",
    )
    parser.add_argument("--debug", action="store_true", help="Show OpenCV windows.")
    return parser.parse_args()


def setup_gpio(pir_pin: int, led_pin: int) -> None:
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pir_pin, GPIO.IN)
    GPIO.setup(led_pin, GPIO.OUT, initial=GPIO.LOW)


def cleanup_gpio() -> None:
    GPIO.cleanup()


class MotionDetector:
    def __init__(self, device, movement_threshold, debug):
        self.device = device
        self.movement_threshold = movement_threshold
        self.debug = debug
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=250, detectShadows=True)

    def detect(self, duration: float) -> bool:
        cap = cv2.VideoCapture(self.device)
        if not cap.isOpened():
            raise RuntimeError(f"Camera {self.device} unavailable")
        detected = False
        start = time.time()
        try:
            while time.time() - start < duration:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera stopped delivering frames.")
                motion_pixels = self._motion_score(frame)
                if self.debug:
                    self._show_debug(frame)
                if motion_pixels > self.movement_threshold:
                    detected = True
                    break
            if self.debug:
                cv2.destroyAllWindows()
        finally:
            cap.release()
        return detected

    def _motion_score(self, frame) -> float:
        mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        return float(cv2.countNonZero(thresh))

    def _show_debug(self, frame) -> None:
        mask = self.bg_subtractor.apply(frame)
        cv2.imshow("Camera frame", frame)
        cv2.imshow("Motion mask", mask)
        cv2.waitKey(1)


def main() -> None:
    args = parse_args()
    setup_gpio(args.pir_pin, args.led_pin)
    detector = MotionDetector(args.device, args.movement_threshold, args.debug)
    print("Запуск. Ожидание сигнала от PIR.")

    try:
        while True:
            if GPIO.input(args.pir_pin):
                print("PIR: движение! Включаю LED и запускаю камеру.")
                GPIO.output(args.led_pin, GPIO.HIGH)
                try:
                    human = detector.detect(args.capture_seconds)
                    msg = "Видео: движение человека!" if human else "Видео: нет уверенного движения."
                    print(msg)
                except Exception as exc:
                    print(f"Ошибка при анализе видеопотока: {exc}", file=sys.stderr)
                finally:
                    GPIO.output(args.led_pin, GPIO.LOW)
                # небольшая пауза, чтобы не триггериться непрерывно
                time.sleep(1.0)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nОстановка по Ctrl+C")
    finally:
        cleanup_gpio()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
