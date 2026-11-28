"""Bounded confirmation prompts for an interactive Windows console."""

import sys
from time import monotonic, sleep


def confirm(prompt: str, timeout: float = 30.0) -> bool:
    if sys.platform != "win32" or not sys.stdin.isatty():
        print("MANUAL CONFIRMATION PENDING: run in an interactive Windows terminal.")
        return False
    import msvcrt

    while msvcrt.kbhit():
        msvcrt.getwch()
    print(f"{prompt} [Y/N, {timeout:g}s] ", end="", flush=True)
    deadline = monotonic() + timeout
    while monotonic() < deadline:
        if msvcrt.kbhit():
            answer = msvcrt.getwch().lower()
            if answer in ("y", "n", "\x1b"):
                print("yes" if answer == "y" else "no")
                return answer == "y"
        sleep(0.05)
    print("timed out")
    return False
