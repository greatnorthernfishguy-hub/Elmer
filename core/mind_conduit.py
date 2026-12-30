"""
mind_conduit.py -- the reading side of the mind's conduit to its own body (tracts/neurograph/proto_unibrain.tract).

The mind writes one BTF topology entry per step (NeuroGraph ng_topology_delta.py). This module reads them one whole
frame at a time and keeps the cursor. It deposits nothing: elmer_hook's pulse takes each entry in and then says so
(``ack``).

NOTHING IS LOST SILENTLY. Not: nothing is lost. What flows here is the mind's own activity as its body perceives it: the
firing stays in the mind, and the next steps carry the same gist. An entry that cannot be used is counted, said with its
place, and passed. Nothing is parked, retried or journalled (the tract is no message broker: retention and offset
bookkeeping were rejected in prd/2026-06-14-syl-recall-heal-phase1-design.md).

DECLARED: one writer (this mind, through the wheel's append), one reader (this pulse), and nobody replaces or restores the
file, with the daemon running OR stopped, without removing its cursor file: another file under the old inode number would be
read from the old offset. Under that, no exit, restart or damage skips unread data silently:
  - One open handle a pass: the file that is read is the file that is checked and cut.
  - The cursor names its file by the handle's device and inode. Any other file, an offset past the end, or (at a start)
    an offset where no whole entry begins: reading starts at 0, said at WARNING.
  - Emptying holds the wheel's own append lock (flock LOCK_EX; ng-tract-rs e848af1, src/tract_write.rs:101) from the check
    of the length to the cut, so no append can fall between. The cursor is set to 0 and synced FIRST, the cut comes
    after: an exit between the two reads the file again (counted), it never skips.
  - Damage at the file's end moves no position: it is judged again and passed only under the lock of the emptying, because
    the wheel's first append repairs a torn tail (cuts it off) and writes a new frame in its place.
  - An exit while an entry is being taken in reads that one entry again: some of its vectors may reinforce twice. Counted.

EVERY BYTE PASSED OVER IS NAMED, with its place. A frame is checked here (magic, version, type, length, checksum) before the wheel
decodes it, because the wheel's reader passes over damage without a word.

# ---- Changelog ----
# [2026-12-30 14:05] DudeMan CC (laptop; brief conduit1229 addendum 23; outside review 5: H2, M1, M2)
#   What: Say keeps what it holds back, counted with its first and last place, until a line of that kind carries it (or owed() does); damage is an ERROR.
#   DECLARED: (ii) the wheel cuts a last frame over its cap as torn, also one this reader has acknowledged, and may put one of the same length there. No such
#         frame is written while the cap is at or above the conduit's bound, and the writer does not arm otherwise (ng_topology_delta._cap_problem).
#         (jj) a cut of the wheel's whose sync failed is announced as "nothing truncated": a silent loss until the wheel is repaired at its source,
#         which comes before this work lands. This reader does not read the wheel's .damaged file (LAW 4).
# [2026-12-30 10:15] DudeMan CC (laptop; brief conduit1229 addendum 22; outside review 4: H2, M2)
#   What: (1) a frame with a version or type byte the wheel does not know is damage, as it is for the wheel's own tail repair: this reader no longer
#         acknowledges a tail that the next writer's first append cuts off and replaces, perhaps by a frame of the same length.
#         (2) A whole frame for which the wheel gives no object, and any exception while a frame is read, is this reader's failure: the frame
#         names it, nothing is passed.
#   DECLARED: the wheel does not expose its check (valid_frame_at, repair_torn_tail). Its VALUES are asked of it; the rule's shape, "this version, one
#         of these three types", is kept in _wheel_knows(), pinned to ng-tract-rs e848af1 and held to the real wheel by a test. The wheel also
#         takes a frame over NG_TRACT_DRAIN_CHUNK_BYTES (64 MiB) for torn: not looked at here. Its own message comes after its cut: the wheel's.
# [2026-12-30 05:23] DudeMan CC (laptop; brief conduit1229 addendum 21; outside review 3: H2, M3, M6, M7)
#   What: a damaged tail is counted and said BEFORE it is cut, each time; frames() ends at a damaged tail (it read on when the file had grown
#         meanwhile, and the tail was then passed without a count); a whole frame the wheel cannot decode is an ERROR; EntryFault names what
#         is an entry's own fault, everything else is the reader's.
# [2026-12-30 02:06] DudeMan CC (laptop; brief conduit1229 addenda 15 and 20; outside reviews 1 and 2) -- created
#   What: the reader and its cursor, moved out of core/proto_brain_socket.py and repaired as above.
#   Why:  the old reader moved the cursor to the file's end and kept the vectors in memory for a later pulse, could cut
#         away bytes it had never read, and was tied to a body that may be absent or replaced.
#   How:  one frame in memory at a time (the checksum is taken in 1 MiB pieces first). No new thread, no new lock.
#   Removed again (addendum 20): a retry file, a quarantine and a book of owed vectors. They promised that nothing is
#         ever lost, which is a database's promise and the wrong one for this stream, and could not keep it across a crash.
# -------------------
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import struct
import time
import zlib
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

import numpy as np

from core.instance_paths import tracts_root

logger = logging.getLogger("elmer.mind_conduit")

# The BTF envelope, 24 bytes (ng-tract-rs src/format.rs): magic, version, entry type, total length, time, checksum.
_MAGIC = b"BT"
_ENVELOPE = 24
_PIECE = 1024 * 1024
_SAY_EVERY_S = 60.0


class Frame(NamedTuple):
    """One stretch of the file: a decoded entry, or (entry None) bytes passed over, with what they are."""
    start: int
    end: int
    entry: Any
    what: str            # "entry"; or the name of the count the passed-over bytes belong to (PASSED); or why this reader cannot read it
    tail: bool = False   # passed over up to the file's end: no whole entry follows


def _wheel_knows(version: int, entry_type: int) -> bool:
    """The header half of the wheel's own test for a whole frame (e848af1 src/tract_write.rs, valid_frame_at), by the wheel's values."""
    import ng_tract as wheel
    return (wheel.format_version().startswith("BTF v%d " % version)
            and entry_type in (wheel.ENTRY_OUTCOME, wheel.ENTRY_TOPOLOGY, wheel.ENTRY_EXPERIENCE))


class EntryFault(ValueError):
    """The entry itself cannot be used, whoever reads it: its payload is no msgpack, or not of the mind's shape."""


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


def fired_vectors(entry: Any, dim: Optional[int], tally: Dict[str, int]) -> List[np.ndarray]:
    """Every fired node's vector on one entry, in the entry's own firing order. Nothing is capped, sorted or judged.

    A vector that is nil, or fails the check made here BEFORE any intake (`dim` finite numbers, not all zero), cannot be
    deposited: counted, never made up. Raises EntryFault when the entry cannot be unpacked. Any other exception (no unpacker,
    no memory) is not the entry's fault.
    """
    import msgpack
    raw = bytes(entry.raw())
    try:
        step = msgpack.unpackb(raw, raw=False)
    except (ValueError, msgpack.exceptions.UnpackException) as exc:      # what msgpack raises for the bytes it was given
        raise EntryFault("%s: %s" % (type(exc).__name__, exc)) from exc
    fired, vectors = (step.get("fired_node_ids") or [], step.get("fired_node_embeddings")) if isinstance(step, dict) else (None, None)
    if not isinstance(fired, list) or not isinstance(vectors, (list, type(None))):
        raise EntryFault("it is not of the shape the mind writes")
    tally["fired_nodes"] += len(fired)
    if vectors is None:                                  # an entry of the older shape: ids and no vectors
        if fired:
            tally["entries_of_the_older_shape"] += 1
            tally["vectors_missing"] += len(fired)
        return []
    if len(vectors) > len(fired):                        # belongs to no fired node this entry names
        tally["vectors_beyond_the_ids"] += len(vectors) - len(fired)
        vectors = vectors[:len(fired)]
    tally["vectors_missing"] += len(fired) - len(vectors)
    out = []
    for raw in vectors:
        if raw is None:
            tally["vectors_missing"] += 1
            continue
        vec = np.frombuffer(bytes(raw), dtype="<f4").astype(np.float32) if isinstance(raw, bytes) and len(raw) % 4 == 0 else None
        if vec is None or not vec.size or (dim is not None and vec.size != dim) or not np.isfinite(vec).all() or not vec.any():
            tally["vectors_unusable"] += 1
            continue
        out.append(vec)
    return out


class MindConduitReader:
    """The one reader of the mind's conduit. Used by one thread (elmer_hook's pulse); the counts may be read by any.

    One pass: begin(), then frames(), each ack()ed, then finish() when all was read; close() always.
    """

    # what a stretch without an entry can be -> what is said about it
    PASSED = {
        "frames_damaged": "a frame whose checksum, version or type is wrong",
        "frames_cut_short": "a frame that says it is longer than what is left of the file",
        "residue_not_a_frame": "bytes that are not a frame",
    }

    def __init__(self) -> None:
        self._f: Any = None                              # the one open handle of a pass
        self._file: Optional[List[int]] = None           # [device, inode] of the file `position` belongs to
        self.position = 0                                # taken in up to here
        self._tail: Optional[Frame] = None               # damage up to the file's end, met in this pass
        self._say = Say(logger)
        self.counts: Dict[str, int] = {
            "entries_acknowledged": 0, "entries_of_another_type": 0, "entries_reread_after_an_exit": 0, "bytes_passed_over": 0,
            "started_over": 0, "emptied": 0, "emptied_but_not_synced": 0, "empty_failures": 0, "cursor_failures": 0,
            "read_failures": 0, **{k: 0 for k in self.PASSED}}

    @staticmethod
    def paths() -> Tuple[str, str]:
        """(tract, cursor): <tracts root>/neurograph/proto_unibrain.{tract,cursor}."""
        base = os.path.join(tracts_root(), "neurograph", "proto_unibrain")
        return base + ".tract", base + ".cursor"

    # ----------------------------------------------------------------- the cursor

    def _load_cursor(self) -> Dict[str, Any]:
        try:
            with open(self.paths()[1]) as f:
                cur = json.load(f)
            return {"file": cur["file"], "offset": max(0, int(cur["offset"])), "in_hand": cur.get("in_hand"), "cutting": cur.get("cutting")}
        except FileNotFoundError:
            return {"file": None, "offset": 0, "in_hand": None, "cutting": None}
        except Exception as exc:  # noqa: BLE001 -- offset 1 of no file: begin() starts over and says so
            self.counts["cursor_failures"] += 1
            self._say(logging.WARNING, "cursor", "Mind conduit: the cursor cannot be read (%s: %s)", type(exc).__name__, exc)
            return {"file": None, "offset": 1, "in_hand": None, "cutting": None}

    def _store_cursor(self, offset: int, in_hand: Optional[int] = None, cutting: Optional[int] = None, sync: bool = False) -> bool:
        path = self.paths()[1]
        try:
            with open(path + ".tmp", "w") as f:
                json.dump({"file": self._file, "offset": offset, "in_hand": in_hand, "cutting": cutting, "ts": time.time()}, f)
                if sync:
                    f.flush()
                    os.fsync(f.fileno())
            os.replace(path + ".tmp", path)
            if sync:
                folder = os.open(os.path.dirname(path), os.O_RDONLY)
                try:
                    os.fsync(folder)
                finally:
                    os.close(folder)
            return True
        except Exception as exc:  # noqa: BLE001
            self.counts["cursor_failures"] += 1
            self._say(logging.ERROR, "cursor_write", "Mind conduit: the cursor %s cannot be written (%s: %s); nothing more is taken in "
                      "until it can; %d failures so far", path, type(exc).__name__, exc, self.counts["cursor_failures"])
            return False

    # ----------------------------------------------------------------- one pass

    def begin(self) -> bool:
        """Open the file for one pass and find the place to read from. False = there is nothing to read."""
        tract = self.paths()[0]
        try:
            self._f = open(tract, "r+b")
        except FileNotFoundError:
            return False
        except OSError as exc:
            self.counts["read_failures"] += 1
            self._say(logging.ERROR, "read", "Mind conduit: %s cannot be opened (%s); %d such failures so far", tract, exc,
                      self.counts["read_failures"])
            return False
        st = os.fstat(self._f.fileno())
        this, size, why = [st.st_dev, st.st_ino], st.st_size, None
        if this != self._file:                           # the first pass of this process, or another file: the cursor file decides
            first, self._file = self._file is None, this
            cur = self._load_cursor() if first else {"file": None, "offset": self.position, "in_hand": None, "cutting": None}
            self.position = cur["offset"]
            if cur["file"] != this and cur["offset"]:
                why = "the cursor was made for another file"
            elif cur["offset"] > size:
                why = "the cursor (%d) is past the file's end (%d)" % (cur["offset"], size)
            elif 0 < cur["offset"] < size and self._check(self._f, cur["offset"], size)[1] != "entry":
                why = "no whole entry begins where the cursor points (%d)" % cur["offset"]
            elif cur["file"] == this and (cur["in_hand"] is not None or (cur["cutting"] and size >= cur["cutting"])):
                self.counts["entries_reread_after_an_exit"] += 1
                self._say(logging.WARNING, "reread", "Mind conduit: the last process ended %s; that is taken in again (its vectors may "
                          "reinforce twice); %d times so far", "while taking in the entry at %s" % cur["in_hand"]
                          if cur["in_hand"] is not None else "while emptying the file (or it has grown as long again since)",
                          self.counts["entries_reread_after_an_exit"])
        elif self.position > size:
            why = "the file is shorter (%d) than what was read of it (%d)" % (size, self.position)
        if why is not None:
            self.counts["started_over"] += 1
            self.position = 0
            self._say(logging.WARNING, "started_over", "Mind conduit: reading %s from 0: %s; what was taken in before may be taken in "
                      "again; %d times so far", tract, why, self.counts["started_over"])
        return size > 0

    def frames(self, start: Optional[int] = None) -> Iterator[Frame]:
        """Every stretch of the open file from `start` (default: the position), in order. Moves nothing. The wheel's append is
        held off only while one stretch is read."""
        f, pos = self._f, self.position if start is None else start
        while True:
            fcntl.flock(f.fileno(), fcntl.LOCK_SH)
            try:
                size = os.fstat(f.fileno()).st_size
                if pos >= size:
                    return
                frame = self._read(f, pos, size)
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            yield frame
            if frame.tail or frame.end == frame.start:
                return                                   # what was appended meanwhile is read by the next pass, from this same place
            pos = frame.end

    def hold(self, frame: Frame) -> bool:
        """Name the entry that is about to be taken in. False = the cursor cannot be written: take nothing in."""
        return self._store_cursor(self.position, in_hand=frame.start)

    def ack(self, frame: Frame) -> bool:
        """This stretch was taken in, or passed (what was passed is counted and said here). False = the cursor cannot be
        written: stop; this process still knows its place."""
        if frame.tail:
            self._tail = frame                           # finish() judges it
            return True
        if frame.entry is None:
            self._passed(frame)
        else:
            self.counts["entries_acknowledged"] += 1
        self.position = frame.end
        return self._store_cursor(frame.end)

    def _passed(self, frame: Frame) -> None:
        n = frame.end - frame.start
        self.counts[frame.what] += 1
        self.counts["bytes_passed_over"] += n
        args = ("Mind conduit: %d bytes at %d were passed over: %s; %d such places, %d bytes so far%s", n, frame.start,
                self.PASSED[frame.what], self.counts[frame.what], self.counts["bytes_passed_over"], "; this tail is being cut" if frame.tail else "")
        if frame.tail:
            logger.error(*args)                          # every time: after the cut nothing else tells of it (at most one a pass)
        else:
            self._say(logging.ERROR, frame.what, *args, at=frame.start)

    def finish(self) -> bool:
        """Empty the file, if all of it was read and nothing was appended since. True = it was emptied."""
        f = self._f
        try:
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                size, tail = os.fstat(f.fileno()).st_size, self._tail
                if not size or size != (tail.end if tail else self.position):
                    return False                         # appended to meanwhile: the next pass reads on
                if tail and self._check(f, tail.start, size)[1] == "entry":
                    return False                         # the tail was repaired and an entry stands there now
                if not self._store_cursor(0, cutting=size, sync=True):
                    return False                         # the cursor first: without it an exit would leave it past new data
                if tail:
                    self._passed(tail)                   # before the cut: an exit in between says it and reads it again
                os.ftruncate(f.fileno(), 0)
                self.position = 0
                try:
                    os.fsync(f.fileno())
                    self.counts["emptied"] += 1
                except OSError as exc:
                    self.counts["emptied_but_not_synced"] += 1
                    self._say(logging.ERROR, "empty_sync", "Mind conduit: the file was cut but the cut is not synced (%s): after a power "
                              "loss it is read again; %d times so far", exc, self.counts["emptied_but_not_synced"])
                self._store_cursor(0)
                return True
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception as exc:  # noqa: BLE001 -- what was read stays read (this process knows its place); the next pass tries again
            self.counts["empty_failures"] += 1
            self._say(logging.ERROR, "empty", "Mind conduit: the file was read to its end but could not be emptied (%s: %s); %d failures "
                      "so far", type(exc).__name__, exc, self.counts["empty_failures"])
            return False

    def close(self) -> None:
        self._tail = None
        if self._f is not None:
            self._f.close()
            self._f = None

    # ----------------------------------------------------------------- frames

    def _read(self, f: Any, pos: int, size: int) -> Frame:
        """The stretch at `pos`. A frame of no length = this reader could not read it (`what` says why): not to be acknowledged."""
        try:
            total, what = self._check(f, pos, size)
            if what == "entry":
                f.seek(pos)
                entry = self._decode(f.read(total))
                return Frame(pos, pos + total, entry, what) if entry is not None else Frame(pos, pos, None, "the wheel gives no object for a whole frame")
            nxt = self._next_whole_frame(f, pos + 1, size)
        except Exception as exc:  # noqa: BLE001 -- the wheel, the memory, the disk: not the frame's fault
            return Frame(pos, pos, None, "it cannot be read (%s: %s)" % (type(exc).__name__, exc))
        return Frame(pos, size if nxt is None else nxt, None, what, tail=nxt is None)

    @staticmethod
    def _decode(data: bytes) -> Any:
        """The wheel's own entry object, if its reader yields one and really read the whole frame."""
        import ng_tract
        reader = ng_tract.TractReader(data)
        entry = next(iter(reader), None)
        return entry if entry is not None and reader.position() == len(data) else None

    @staticmethod
    def _check(f: Any, pos: int, size: int) -> Tuple[int, str]:
        """(length, "entry") for a frame the wheel's tail repair would leave standing, else (0, what is wrong). The checksum is taken in pieces."""
        f.seek(pos)
        env = f.read(_ENVELOPE)
        if env[:2] != _MAGIC:
            return 0, "residue_not_a_frame"
        if len(env) < _ENVELOPE:
            return 0, "frames_cut_short"
        total, checksum = struct.unpack_from("=I", env, 4)[0], struct.unpack_from("=I", env, 16)[0]
        if total < _ENVELOPE or not _wheel_knows(env[2], env[3]):
            return 0, "frames_damaged"
        if pos + total > size:
            return 0, "frames_cut_short"
        crc, left = 0, total - _ENVELOPE
        while left:
            piece = f.read(min(_PIECE, left))
            if not piece:
                return 0, "frames_cut_short"
            crc, left = zlib.crc32(piece, crc), left - len(piece)
        return (total, "entry") if crc == checksum else (0, "frames_damaged")

    def _next_whole_frame(self, f: Any, start: int, size: int) -> Optional[int]:
        """Where the next whole, checksum-valid frame begins, or None when there is none before the file's end."""
        base = start
        while base < size:
            f.seek(base)
            piece = f.read(_PIECE + 1)                   # one byte over: a magic across the seam is not missed
            i = piece.find(_MAGIC)
            while i >= 0:
                if self._check(f, base + i, size)[1] == "entry":
                    return base + i
                i = piece.find(_MAGIC, i + 1)
            base += _PIECE
        return None

    # ----------------------------------------------------------------- status

    def status(self) -> Dict[str, Any]:
        """Counts only, with the file's length and how much of it is not taken in yet."""
        out: Dict[str, Any] = dict(self.counts)
        try:
            size = os.stat(self.paths()[0]).st_size
            out.update(file_bytes=size, bytes_not_yet_taken_in=max(0, size - self.position))
        except FileNotFoundError:
            out.update(file_bytes=0, bytes_not_yet_taken_in=0)
        except OSError as exc:
            out["file_error"] = type(exc).__name__
        return out
