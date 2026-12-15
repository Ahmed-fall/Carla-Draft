"""Windows stand-in for ``fcntl.flock`` (M5 side; M6's logger is not edited).

M6's ``drivesplit.utils.experiment_logger`` imports the Unix-only ``fcntl`` module and locks the
shared CSV with ``fcntl.flock``. On Windows, ``install()`` registers a small ``fcntl`` module whose
``flock`` takes an exclusive ``msvcrt`` lock on the file's first byte (retried until free), so the
logger and the M5 CLIs run unchanged. Where a real ``fcntl`` exists, ``install()`` does nothing.
"""

from __future__ import annotations

import os
import sys
import time
import types

LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN = 1, 2, 4, 8


def _at_start(fd: int, fn) -> bool:
    pos = os.lseek(fd, 0, os.SEEK_CUR)
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        return fn()
    finally:
        os.lseek(fd, pos, os.SEEK_SET)


def try_lock(fd: int) -> bool:
    import msvcrt

    def go() -> bool:
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            return False

    return _at_start(fd, go)


def flock(fd: int, operation: int) -> None:
    import msvcrt

    if operation & LOCK_UN:
        _at_start(fd, lambda: msvcrt.locking(fd, msvcrt.LK_UNLCK, 1))
        return
    while not try_lock(fd):
        if operation & LOCK_NB:
            raise BlockingIOError("file is locked")
        time.sleep(0.05)


def install() -> bool:
    """Register the stand-in as ``fcntl`` if there is no real one. True when installed."""
    if "fcntl" in sys.modules:
        return False
    try:
        import fcntl  # noqa: F401

        return False
    except ImportError:
        pass
    if os.name != "nt":
        return False
    mod = types.ModuleType("fcntl")
    mod.__doc__ = __doc__
    mod.flock = flock
    mod.LOCK_SH, mod.LOCK_EX, mod.LOCK_NB, mod.LOCK_UN = LOCK_SH, LOCK_EX, LOCK_NB, LOCK_UN
    mod.__m5_winlock__ = True
    sys.modules["fcntl"] = mod
    return True
