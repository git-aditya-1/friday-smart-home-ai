"""Enumerate serial devices without connecting to them."""

import os
from pathlib import Path
from shutil import which

import serial
from serial.tools import list_ports

from smart_home_ai.config import Settings


def run(settings: Settings) -> int:
    print(f"Active hardware mode: {settings.hardware_mode}; default is simulation.")
    try:
        ports = sorted(list_ports.comports())
    except (OSError, serial.SerialException):
        print("FAILED serial port enumeration.")
        return 1
    print(f"PASSED PySerial {serial.VERSION}; {len(ports)} serial port(s) found.")
    for port in ports:
        print(f"{port.device}: {port.description}")
    install_roots = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files")),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs",
    )
    ide = which("Arduino IDE.exe") or any(
        (root / "Arduino IDE" / "Arduino IDE.exe").is_file() for root in install_roots
    )
    print(f"Arduino CLI on PATH: {'found' if which('arduino-cli') else 'not found'}.")
    print(f"Arduino IDE on PATH or in common locations: {'found' if ide else 'not found'}.")
    print("DEFERRED physical ESP32 and LED verification.")
    return 0
