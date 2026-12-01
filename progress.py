"""Report a long job's progress as .progress/<name>.json for the job-progress mod.

The file is replaced atomically (temp file + rename), so a reader never sees a
half-written file. Updates are throttled to one write per `min_interval` s.
"""

import json
import os
import tempfile
import time


class ProgressFile:
    def __init__(self, name, label, total=0, unit="", directory=None, min_interval=1.0):
        self.directory = directory or os.environ.get("PROGRESS_DIR", ".progress")
        self.path = os.path.join(self.directory, f"{name}.json")
        self.state = {
            "label": label,
            "done": 0,
            "total": total,
            "unit": unit,
            "status": "running",
            "startedAt": self._now(),
            "updatedAt": self._now(),
            "detail": "",
        }
        self.min_interval = min_interval
        self._last_write = 0.0
        self._write()

    @staticmethod
    def _now():
        return int(time.time() * 1000)

    def _write(self):
        os.makedirs(self.directory, exist_ok=True)
        self.state["updatedAt"] = self._now()
        fd, tmp = tempfile.mkstemp(dir=self.directory, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(self.state, f, ensure_ascii=False)
        os.replace(tmp, self.path)
        self._last_write = time.monotonic()

    def update(self, done, detail=None):
        self.state["done"] = done
        if detail is not None:
            self.state["detail"] = detail
        if time.monotonic() - self._last_write >= self.min_interval:
            self._write()

    def finish(self, status="done", detail=None):
        self.state["status"] = status
        if detail is not None:
            self.state["detail"] = detail
        self._write()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.finish("failed" if exc_type else "done")
        return False
