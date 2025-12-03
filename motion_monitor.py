#!/usr/bin/env python3
"""
Motion-driven control of a PIR sensor, LED, and camera feed on Raspberry Pi 4.

Workflow:
    1. PIR detects motion -> LED is switched on.
    2. Start grabbing frames from the camera via OpenCV.
    3. Use simple motion segmentation to estimate whether a person is moving.

Requires:
    - gpiozero (preinstalled on Raspberry Pi OS).
    - OpenCV (`pip install opencv-python` if missing).
    - PIR sensor connected to `pir_pin`.
    - LED connected to `led_pin` (with resistor).
"""
from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from typing import Iterator, Optional

import cv2

try:
    from gpiozero import LED, MotionSensor
except ImportError as exc:
    print("Не удалось импортировать gpiozero. Установите пакет: pip install gpiozero", file=sys.stderr)
    raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Управление PIR, светодиодом и камерой.")
    parser.add_argument("--led-pin", type=int, default=17, help="GPIO pin для светодиода (BCM нумерация).")
    parser.add_argument("--pir-pin", type=int, default=27, help="GPIO pin для PIR датчика (BCM нумерация).")
    parser.add_argument("--device", default=0, help="Индекс камеры или путь (/dev/video0).")
    parser.add_argument("--capture-seconds", type=float, default=5.0, help="Длительность видеозаписи при срабатывании PIR.")
    parser.add_argument(
        "--movement-threshold",
        type=float,
        default=2500.0,
        help="Порог площади движущихся пикселей для подтверждения движения.",
    )
    parser.add_argument("--debug", action="store_true", help="Показать окна OpenCV с текущим кадром и маской.")
    return parser.parse_args()


@contextmanager
def open_camera(device: int | str) -> Iterator[cv2.VideoCapture]:
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру {device}")
    try:
        yield cap
    finally:
        cap.release()


class MotionCameraController:
    def __init__(
        self,
        led_pin: int,
        pir_pin: int,
        device: int | str,
        capture_seconds: float,
        movement_threshold: float,
        debug: bool,
    ):
        self.led = LED(led_pin)
        self.pir = MotionSensor(pir_pin)
        self.device = device
        self.capture_seconds = capture_seconds
        self.movement_threshold = movement_threshold
        self.debug = debug
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=250, detectShadows=True)

    def run(self) -> None:
        print("Скрипт запущен. Ожидание движения...")
        try:
            self.pir.when_motion = self.on_motion
            self.pir.when_no_motion = self.on_no_motion
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            print("\nОстановка по Ctrl+C")
        finally:
            self.cleanup()

    def on_motion(self) -> None:
        print("Движение обнаружено PIR -> включаем LED и запускаем камеру.")
        self.led.on()
        try:
            detected = self.process_camera_stream()
            if detected:
                print("По видеопотоку: обнаружено движение человека.")
            else:
                print("По видеопотоку: значимого движения не обнаружено.")
        except Exception as exc:
            print(f"Ошибка при обработке видеопотока: {exc}", file=sys.stderr)
        finally:
            self.led.off()

    def on_no_motion(self) -> None:
        print("PIR: движение отсутствует.")

    def process_camera_stream(self) -> bool:
        with open_camera(self.device) as cap:
            start = time.time()
            detected = False
            while time.time() - start < self.capture_seconds:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Камера перестала отдавать кадры.")
                motion_score = self.detect_motion(frame)
                if self.debug:
                    self.show_debug_windows(frame)
                if motion_score > self.movement_threshold:
                    detected = True
                    break
            if self.debug:
                cv2.destroyAllWindows()
            return detected

    def detect_motion(self, frame) -> float:
        mask = self.bg_subtractor.apply(frame)
        _, thresh = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)
        motion_pixels = cv2.countNonZero(thresh)
        return float(motion_pixels)

    def show_debug_windows(self, frame) -> None:
        mask = self.bg_subtractor.apply(frame)
        cv2.imshow("Camera frame", frame)
        cv2.imshow("Motion mask", mask)
        cv2.waitKey(1)

    def cleanup(self) -> None:
        self.led.off()
        self.led.close()
        self.pir.close()
        cv2.destroyAllWindows()
        print("Очистка завершена.")


def main() -> None:
    args = parse_args()
    controller = MotionCameraController(
        led_pin=args.led_pin,
        pir_pin=args.pir_pin,
        device=args.device,
        capture_seconds=args.capture_seconds,
        movement_threshold=args.movement_threshold,
        debug=args.debug,
    )
    controller.run()


if __name__ == "__main__":
    main()
