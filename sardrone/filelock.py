"""One program per file: two that save the same file would undo each other's work."""

from __future__ import annotations

from pathlib import Path


def hold(path: Path, busy: str):
    """Lock `path` (made if needed) until the returned handle is closed or the program ends, also by a crash."""
    handle = open(path, "a+b")
    try:
        try:
            import fcntl
        except ImportError:  # Windows
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        raise ValueError(busy) from None
    return handle
