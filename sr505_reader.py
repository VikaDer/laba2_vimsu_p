#!/usr/bin/env python3
"""
Read PIR motion sensor SR505 on Raspberry Pi (GPIO 27 by default).

Outputs message when motion is detected or cleared.
"""
from __future__ import annotations

import argparse
import time

import RPi.GPIO as GPIO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SR505 PIR reader.")
    parser.add_argument("--pin", type=int, default=27, help="BCM pin for SR505 output.")
    parser.add_argument("--interval", type=float, default=0.1, help="Polling interval in seconds.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    GPIO.setmode(GPIO.BCM)
    GPIO.setup(args.pin, GPIO.IN)
    print(f"Monitoring SR505 on BCM pin {args.pin}. Press Ctrl+C to exit.")
    last_state = None
    try:
        while True:
            state = GPIO.input(args.pin)
            if state != last_state:
                if state:
                    print("SR505: движение обнаружено.")
                else:
                    print("SR505: движение отсутствует.")
                last_state = state
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nStopping sensor monitoring.")
    finally:
        GPIO.cleanup()


if __name__ == "__main__":
    main()
