"""Small cross-process locks shared by Head Mouse and its wake launcher."""

from __future__ import annotations

import fcntl
import os
import time
from pathlib import Path
from typing import IO, Optional


APP_SUPPORT_DIRECTORY = (
    Path.home() / "Library" / "Application Support" / "HeadMouse"
)
HEAD_MOUSE_LOCK_NAME = "head-mouse-running.lock"
WAKE_LAUNCHER_LOCK_NAME = "background-wake-launcher.lock"


def app_support_directory() -> Path:
    return APP_SUPPORT_DIRECTORY


def head_mouse_lock_path() -> Path:
    return app_support_directory() / HEAD_MOUSE_LOCK_NAME


def wake_launcher_lock_path() -> Path:
    return app_support_directory() / WAKE_LAUNCHER_LOCK_NAME


class ExclusiveProcessLock:
    """Hold one advisory lock until ``close`` or process exit."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._handle: Optional[IO[str]] = None

    @property
    def acquired(self) -> bool:
        return self._handle is not None

    def acquire(self, *, write_identity: bool = True) -> bool:
        if self._handle is not None:
            return True
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        try:
            os.chmod(self.path.parent, 0o700)
        except OSError:
            pass
        handle = self.path.open("a+", encoding="utf-8")
        try:
            os.chmod(self.path, 0o600)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if write_identity:
                handle.seek(0)
                handle.truncate()
                handle.write(f"{os.getpid()}\n")
                handle.flush()
        except BlockingIOError:
            handle.close()
            return False
        except Exception:
            handle.close()
            raise
        self._handle = handle
        return True

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()

    def acquire_with_retry(
        self,
        wait_seconds: float = 0.30,
        retry_interval: float = 0.02,
    ) -> bool:
        deadline = time.monotonic() + max(0.0, float(wait_seconds))
        while True:
            if self.acquire():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(max(0.001, float(retry_interval)))

    def __enter__(self) -> "ExclusiveProcessLock":
        if not self.acquire():
            raise BlockingIOError(f"process lock is already held: {self.path}")
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.close()


def process_lock_is_held(path: Path) -> bool:
    """Return true when another process currently owns ``path``."""

    probe = ExclusiveProcessLock(path)
    acquired = probe.acquire(write_identity=False)
    probe.close()
    return not acquired
