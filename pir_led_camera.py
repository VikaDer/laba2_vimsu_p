#!/usr/bin/env python3
"""
Combine SR505 PIR sensor, LED indicator, and camera capture.

When the PIR reports motion:
    * turn the LED on,
    * start receiving frames from the camera for a short interval,
    * optionally display the frames just like check_camera.py.

Recognition of a person is intentionally not implemented yet.
"""
from __future__ import annotations

import argparse
import sys
import time
from typing import Union

import cv2
import numpy as np
import RPi.GPIO as GPIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PIR + LED + camera pipeline.")
    parser.add_argument("--pir-pin", type=int, default=27, help="BCM pin of SR505 output.")
    parser.add_argument("--led-pin", type=int, default=17, help="BCM pin of LED.")
    parser.add_argument("--device", default=0, help="Camera index or /dev/video path.")
    parser.add_argument("--capture-seconds", type=float, default=5.0, help="Capture duration after trigger.")
    parser.add_argument("--interval", type=float, default=0.1, help="Polling interval for PIR (seconds).")
    parser.add_argument("--show", action="store_true", help="Show the first frame in a window.")
    parser.add_argument(
        "--no-stream",
        dest="stream",
        action="store_false",
        help="Отключить окно с живым видеопотоком (по умолчанию включено).",
    )
    parser.set_defaults(stream=True)
    parser.add_argument("--mirror", action="store_true", help="Display mirrored window like check_camera.")
    return parser.parse_args()


def setup_gpio(pir_pin: int, led_pin: int) -> None:
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(pir_pin, GPIO.IN)
    GPIO.setup(led_pin, GPIO.OUT, initial=GPIO.LOW)


def cleanup_gpio() -> None:
    GPIO.cleanup()


def open_capture(device: Union[int, str]) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device)
    if not cap.isOpened():
        raise RuntimeError(f"Не удалось открыть камеру {device}.")
    return cap


def mirror_frame(frame):
    if frame is None:
        return None
    return cv2.flip(frame, 1)


def build_status_frame(text: str) -> np.ndarray:
    img = np.zeros((120, 360, 3), dtype=np.uint8)
    cv2.putText(img, text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return img


def capture_sequence(device, duration, show, stream, mirror) -> None:
    cap = open_capture(device)
    first_frame = None
    start = time.time()
    status_window = "Recording status"
    status_frame = build_status_frame("Ведётся видеосъёмка")
    windows_open = False
    try:
        cv2.imshow(status_window, status_frame)
        windows_open = True
        while time.time() - start < duration:
            if cv2.getWindowProperty(status_window, cv2.WND_PROP_VISIBLE) < 1:
                print("Окно статуса закрыто пользователем. Останавливаю съёмку.")
                break
            cv2.imshow(status_window, status_frame)
            ok, frame = cap.read()
            if not ok or frame is None:
                raise RuntimeError("Камера перестала отдавать кадры.")
            if first_frame is None:
                first_frame = frame
                h, w = frame.shape[:2]
                print(f"Началась видеосъемка: первый кадр {w}x{h}.")
                if not stream and not show:
                    # even if no windows requested we still log single capture
                    pass
            if show and first_frame is frame:
                cv2.imshow("Camera snapshot", frame)
                if mirror:
                    cv2.imshow("Camera mirror", mirror_frame(frame))
                cv2.waitKey(1)
                show = False  # only show once
            if stream:
                cv2.imshow("Camera stream", frame)
                if mirror:
                    cv2.imshow("Camera mirror", mirror_frame(frame))
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    print("Поток остановлен пользователем.")
                    break
        print("Съёмка завершена.")
    finally:
        cap.release()
        if windows_open or show or stream:
            cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    setup_gpio(args.pir_pin, args.led_pin)
    print("Скрипт готов. Ожидание движения...")
    last_state = 0
    try:
        while True:
            state = GPIO.input(args.pir_pin)
            if state and not last_state:
                print("PIR: движение обнаружено. Включаю LED и камеру.")
                GPIO.output(args.led_pin, GPIO.HIGH)
                try:
                    capture_sequence(args.device, args.capture_seconds, args.show, args.stream, args.mirror)
                except Exception as exc:
                    print(f"Ошибка при работе с камерой: {exc}", file=sys.stderr)
                finally:
                    GPIO.output(args.led_pin, GPIO.LOW)
                # небольшая задержка чтобы избежать множественных срабатываний
                time.sleep(1.0)
            elif not state and last_state:
                print("PIR: движение прекратилось.")
            last_state = state
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nОстановка по Ctrl+C")
    finally:
        cleanup_gpio()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
