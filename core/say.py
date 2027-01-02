"""One log line a minute per kind, and nothing that is held back is forgotten.

# ---- Changelog ----
# [2027-01-01 22:02] DudeMan CC (Claude Opus 5.6, laptop; rework0101 wiring) -- moved here from core/mind_conduit.py, unchanged
#   What: Say. Why: the file it stood in (the reader of the conduit's file) is deleted. How: no line of the class changed.
# -------------------
"""

from __future__ import annotations

import logging
import time
from typing import Any

_SAY_EVERY_S = 60.0


class Say:
    """At once the first time a kind happens, then at most one line a minute for it. What is held back is counted, with its first and last place
    (`at`; the time of day when there is none), until the next line of its kind, or owed(), carries it: no count outlives its line."""

    MORE = "; %d more of this kind since the last line, the first at %s, the last at %s"

    def __init__(self, log: logging.Logger):
        self._log, self._seen, self._held = log, {}, {}

    def __call__(self, level: int, kind: str, msg: str, *args: Any, at: Any = None) -> None:
        now, at = time.monotonic(), time.strftime("%H:%M:%S") if at is None else at
        if now - self._seen.get(kind, -1e18) >= _SAY_EVERY_S:
            self._seen[kind] = now
            more = self._held.pop(kind, None)
            self._log.log(level, msg + ("" if more is None else self.MORE % more[1:]), *args)
        else:
            h = self._held.get(kind) or (level, 0, at, at)
            self._held[kind] = (max(level, h[0]), h[1] + 1, h[2], at)

    def owed(self, now: bool = False) -> None:
        """Say what is still held back of each kind whose quiet minute is over; `now` = of every kind (the end of the process)."""
        for kind in list(self._held):
            if now or time.monotonic() - self._seen.get(kind, -1e18) >= _SAY_EVERY_S:
                self._seen[kind] = time.monotonic()
                level, *more = self._held.pop(kind, (0,))        # the stop and a pulse that would not end may both be here
                if more:
                    self._log.log(level, "Elmer: \"%s\"" + self.MORE, kind, *more)
