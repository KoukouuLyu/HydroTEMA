"""Small cross-process locking helpers for shared memory artifacts."""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, Optional


@contextmanager
def interprocess_file_lock(path: Path, *, timeout_seconds: float = 30.0) -> Iterator[None]:
    """Lock an adjacent sentinel file using only the Python standard library."""

    target = Path(path)
    lock_path = target.with_name(target.name + ".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    handle.seek(0, os.SEEK_END)
    if handle.tell() == 0:
        handle.write(b"0")
        handle.flush()
    deadline = time.monotonic() + max(0.1, float(timeout_seconds))

    while True:
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except (OSError, PermissionError):
            if time.monotonic() >= deadline:
                handle.close()
                raise TimeoutError(f"Timed out acquiring memory lock: {lock_path}")
            time.sleep(0.02)

    try:
        yield
    finally:
        handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        handle.close()


def locked_append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    """Append one compact JSON line while holding the file lock."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
    with interprocess_file_lock(target):
        with target.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())


def locked_append_jsonl_unique(
    path: Path,
    payload: Dict[str, Any],
    *,
    unique_fields: Iterable[str] = (),
    key_builder: Optional[Callable[[Dict[str, Any]], Any]] = None,
) -> bool:
    """Atomically check and append a JSONL record by selected top-level fields."""

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fields = tuple(unique_fields)
    if not fields and key_builder is None:
        raise ValueError("unique_fields or key_builder is required")
    incoming_key = key_builder(payload) if key_builder is not None else _record_key(payload, fields)
    with interprocess_file_lock(target):
        if target.exists():
            with target.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        existing = json.loads(line)
                    except (TypeError, ValueError):
                        continue
                    existing_key = key_builder(existing) if key_builder is not None else _record_key(existing, fields)
                    if existing_key == incoming_key:
                        return False
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str) + "\n"
        with target.open("a", encoding="utf-8") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
    return True


def _record_key(payload: Dict[str, Any], fields: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        json.dumps(payload.get(field), ensure_ascii=True, sort_keys=True, separators=(",", ":"), default=str)
        for field in fields
    )
