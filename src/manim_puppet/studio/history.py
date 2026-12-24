"""Undo and redo for the studio.

Every change the studio makes to your files or settings is recorded as an
action with an undo and a redo step. Files are never deleted straight away:
a deleted take is moved into this session's folder in the cache
(``~/.cache/manim-puppet/studio/<session>/``), so undo can put it back.
Session folders are kept for a week, then cleared when a studio starts.
"""

from __future__ import annotations

import os
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..bundle import _cache_dir

KEEP_DAYS = 7


@dataclass
class Action:
    label: str
    undo: Callable[[], None]
    redo: Callable[[], None]
    key: str | None = None      # actions with the same key, close in time, merge (slider drags)
    t: float = field(default_factory=time.monotonic)


class History:
    """Undo / redo stacks, plus a session folder that holds removed files."""

    def __init__(self, limit: int = 200, cache: Path | None = None, merge_seconds: float = 1.5):
        self.limit = limit
        self.merge_seconds = merge_seconds
        self._undo: list[Action] = []
        self._redo: list[Action] = []
        self._lock = threading.RLock()
        root = Path(cache) if cache else _cache_dir() / "studio"
        _prune(root)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        self.folder = root / f"{stamp}-{os.getpid()}"
        self._n = 0

    # ------------------------------------------------------------ stacks
    def clear(self):
        """Forget every step (the studio opened another puppet)."""
        with self._lock:
            self._undo.clear()
            self._redo.clear()

    def push(self, label: str, undo, redo, key: str | None = None):
        """Record an action that has just been done."""
        with self._lock:
            now = time.monotonic()
            top = self._undo[-1] if self._undo else None
            if key and top and top.key == key and now - top.t < self.merge_seconds:
                # one slider drag is one step: keep the first undo, take the latest redo
                top.redo, top.t, top.label = redo, now, label
            else:
                self._undo.append(Action(label, undo, redo, key, now))
                del self._undo[:-self.limit]
            self._redo.clear()

    def undo(self) -> str | None:
        with self._lock:
            if not self._undo:
                return None
            a = self._undo.pop()
            try:
                a.undo()
            except Exception:
                self._undo.append(a)
                raise
            a.key = None            # a redone action never merges with the next change
            self._redo.append(a)
            return a.label

    def redo(self) -> str | None:
        with self._lock:
            if not self._redo:
                return None
            a = self._redo.pop()
            try:
                a.redo()
            except Exception:
                self._redo.append(a)
                raise
            self._undo.append(a)
            return a.label

    def labels(self) -> dict:
        with self._lock:
            return {"undo": self._undo[-1].label if self._undo else None,
                    "redo": self._redo[-1].label if self._redo else None,
                    "undo_count": len(self._undo), "redo_count": len(self._redo)}

    # ------------------------------------------------------------ files
    def stash(self, paths) -> list[tuple[Path, Path]]:
        """Move files into the session folder; returns ``[(original, stashed)]``."""
        with self._lock:
            self._n += 1
            box = self.folder / f"{self._n:04d}"
            box.mkdir(parents=True, exist_ok=True)
            moved = []
            for p in paths:
                p = Path(p)
                if p.exists():
                    dest = box / p.name
                    shutil.move(str(p), dest)
                    moved.append((p, dest))
            return moved

    def unstash(self, moved: list[tuple[Path, Path]]):
        """Put stashed files back. Refuses (changing nothing) if a file is in the way."""
        clash = [str(orig.name) for orig, _ in moved if orig.exists()]
        if clash:
            raise FileExistsError(f"can't restore {', '.join(clash)}: a file with that name exists")
        for orig, dest in moved:
            orig.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dest), orig)

    def snapshot(self, path: Path) -> bytes | None:
        """The bytes of a file before it changes (``None`` if it doesn't exist)."""
        path = Path(path)
        return path.read_bytes() if path.exists() else None


def restore_bytes(path: Path, data: bytes | None):
    path = Path(path)
    if data is None:
        path.unlink(missing_ok=True)
    else:
        path.write_bytes(data)


def _prune(root: Path):
    """Remove session folders older than a week."""
    if not root.is_dir():
        return
    limit = time.time() - KEEP_DAYS * 86400
    for d in root.iterdir():
        try:
            if d.is_dir() and d.stat().st_mtime < limit:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
