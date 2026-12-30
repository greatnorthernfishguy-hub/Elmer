"""
mind_conduit.py -- the reading side of the mind's conduit to its own body (tracts/neurograph/proto_unibrain.tract).

The mind writes one BTF topology entry per step (NeuroGraph ng_topology_delta.py). This module reads them one whole
frame at a time and keeps the cursor. It deposits nothing: elmer_hook's pulse takes each entry in and then says so
(``ack``). One reader (the pulse thread) and one cursor.

THE CURSOR MOVES ONLY PAST WHAT WAS TAKEN IN, one entry at a time, and only to where the wheel's own reader really read.
An exit, a crash or an interrupted pulse therefore loses nothing: what was not acknowledged is read again. The price is
the entry in hand: if the process ends while its vectors are being deposited, that one entry is deposited again after
the restart, and its vectors reinforce twice. That is counted (``entries_reread_after_an_exit``): the cursor file names
the entry in hand before the first of its vectors is deposited.

THE CURSOR BELONGS TO ONE FILE. Beside the offset it holds the first 24 bytes of the file it was made for: the first
frame's own envelope, with its time and checksum. A file that was emptied, replaced or grown again since does not begin
with those bytes, so the reader starts at 0 and says so. Emptying cuts the file first and resets the cursor second; if
the reset fails, the old cursor no longer fits the new file, and nothing new is skipped.

EVERY BYTE PASSED OVER IS NAMED, with its position. A frame is checked here (magic, length, checksum) before the wheel
decodes it, because the wheel's reader passes over damage without a word. After damage the next whole, checksum-valid
frame is looked for; what lies between is counted by kind and said.

AN ENTRY THAT CANNOT BE TAKEN IN HOLDS UP NOTHING. The gateway drain's pattern (#920, cc_ng_organism.drain_ingest_tract), with
its own limit: the raw frame goes WHOLE and synced to <tract>.retry, and the cursor moves on. Every pulse offers each entry of
the retry file again, once. After CC_NG_DRAIN_MAX_RETRIES retries (default 5, so 6 tries) it goes whole to <tract>.quarantine
(append-only). <tract>.retries is the book: by the frame's sha256, how often it was tried and WHICH of its vectors are still
owed, so a vector that is in is not deposited again. With no substrate at all nothing is taken in and nothing is counted.

Locks: flock(LOCK_SH) while a frame is read, flock(LOCK_EX) while the file is emptied, on the file itself. The wheel's
append takes LOCK_EX on it and re-checks the inode (ng-tract-rs e848af1, src/tract_write.rs), so no frame is ever seen
half-written and none is lost to an emptying. A writer without that lock must not be used on this file.

# ---- Changelog ----
# [2026-12-29 22:40] DudeMan CC (laptop; brief conduit1229 addendum 17 point 1) -- the retry file: a failing entry holds up nothing
#   What: to_retry(), retries(), retried(), settle_retries() and the book; failed() (tries made in place) is gone.
#   Why:  while its tries lasted a bad entry held up everything behind it; if all failed, the conduit filled.
#   How:  the gateway drain's pattern whole. The book also names the vectors still owed: this entry can fail in part.
# [2026-12-29 22:26] DudeMan CC (laptop; brief conduit1229 addendum 16 point 1) -- an entry that keeps failing goes to a quarantine
#   What: failed(): tries counted per frame, then the raw frame WHOLE in <tract>.quarantine and the cursor past it.
#   Why:  one entry that can never be deposited held up everything behind it until the file reached its bound.
#   How:  the gateway drain's rule and its own key (CC_NG_DRAIN_MAX_RETRIES), in kind; no number of this file's own.
# [2026-12-29 22:08] DudeMan CC (laptop; brief conduit1229 addendum 15 point 2, outside review 1: H3, H4, H5, L2) -- created
#   What: the reader and its cursor, moved out of core/proto_brain_socket.py (_read_river_delta) and repaired as above.
#   Why:  the old reader moved the cursor to the file's end and kept the vectors in memory for a later pulse; it could
#         cut away bytes it had never read; its cursor could not tell one file from the next. In the socket it was also
#         tied to a body that may be absent or replaced.
#   How:  one frame in memory at a time (the checksum is taken in 1 MiB pieces first). No new thread, no new lock.
# -------------------
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import struct
import time
import uuid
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
_MAX_RETRIES_DEFAULT = 5                    # the gateway drain's own (cc-ng-daemon.py DRAIN_MAX_RETRIES_DEFAULT)


def max_retries() -> int:
    """The gateway drain's own bound and key: retries after the first failed try. Zero, negative or no number = the default."""
    raw = os.environ.get("CC_NG_DRAIN_MAX_RETRIES", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else _MAX_RETRIES_DEFAULT


class Frame(NamedTuple):
    """One stretch of the file: a decoded entry, or (entry None) bytes passed over, with what they are."""
    start: int
    end: int
    entry: Any
    what: str            # "entry", or the name of the count the passed-over bytes belong to


class Say:
    """At once the first time a kind happens, then at most one line a minute for it. The counts are exact either way."""

    def __init__(self, log: logging.Logger):
        self._log, self._seen = log, {}

    def __call__(self, level: int, kind: str, msg: str, *args: Any) -> None:
        now = time.monotonic()
        if now - self._seen.get(kind, -1e18) >= _SAY_EVERY_S:
            self._seen[kind] = now
            self._log.log(level, msg, *args)


def fired_vectors(entry: Any, dim: Optional[int], tally: Dict[str, int]) -> List[np.ndarray]:
    """Every fired node's vector on one entry, in the entry's own firing order. Nothing is capped, sorted or judged.

    A vector that is nil, or is not `dim` finite float32 numbers, cannot be deposited: counted, never made up.
    """
    import msgpack
    step = msgpack.unpackb(bytes(entry.raw()), raw=False)
    fired = step.get("fired_node_ids") or []
    vectors = step.get("fired_node_embeddings")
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
        if vec is None or not vec.size or (dim is not None and vec.size != dim) or not np.isfinite(vec).all():
            tally["vectors_unusable"] += 1
            continue
        out.append(vec)
    return out


class MindConduitReader:
    """The one reader of the mind's conduit. Used by one thread (elmer_hook's pulse); the counts may be read by any."""

    # what a stretch without an entry can be -> what is said about it
    PASSED = {
        "frames_damaged": "a frame whose checksum does not fit its bytes",
        "frames_cut_short": "a frame that says it is longer than what is left of the file",
        "frames_of_another_shape": "a whole frame the wheel's reader does not decode (an older or foreign format)",
        "residue_not_a_frame": "bytes that are not a frame",
    }

    def __init__(self) -> None:
        self._id = uuid.uuid4().hex                      # this reader's life: a cursor's entry in hand from another is a re-read
        self._head: Optional[str] = None                 # the file's first bytes, as begin() saw them
        self._owed: Optional[Tuple[str, int]] = None     # (head, offset) taken in, but the cursor file could not be written
        self._book: Optional[Dict[str, Dict[str, Any]]] = None   # <tract>.retries, read once
        self._say = Say(logger)
        self.position = 0                                # acknowledged up to here
        self.counts: Dict[str, int] = {
            "entries_acknowledged": 0, "entries_of_another_type": 0, "entries_reread_after_an_exit": 0,
            "bytes_passed_over": 0, "emptied": 0, "empty_failures": 0, "cursor_write_failures": 0,
            "cursors_of_another_file": 0, "read_failures": 0, "entries_moved_to_retry": 0, "entries_taken_in_on_a_retry": 0,
            "retries_failed": 0, "entries_quarantined": 0, "retry_file_failures": 0, **{k: 0 for k in self.PASSED}}

    # ----------------------------------------------------------------- paths and cursor

    @staticmethod
    def paths() -> Tuple[str, str]:
        """(tract, cursor): <tracts root>/neurograph/proto_unibrain.{tract,cursor}."""
        base = os.path.join(tracts_root(), "neurograph", "proto_unibrain")
        return base + ".tract", base + ".cursor"

    def _load_cursor(self) -> Dict[str, Any]:
        path = self.paths()[1]
        try:
            with open(path) as f:
                cur = json.load(f)
            return {"offset": max(0, int(cur["offset"])), "head": cur.get("head"), "in_hand": cur.get("in_hand"), "by": cur.get("by")}
        except FileNotFoundError:
            return {"offset": 0, "head": None, "in_hand": None, "by": None}
        except Exception as exc:  # noqa: BLE001
            self.counts["cursors_of_another_file"] += 1
            self._say(logging.ERROR, "cursor", "Mind conduit: the cursor %s cannot be read (%s: %s); reading from 0: entries "
                      "taken in before are taken in again", path, type(exc).__name__, exc)
            return {"offset": 0, "head": None, "in_hand": None, "by": None}

    def _store_cursor(self, offset: int, in_hand: Optional[int] = None) -> bool:
        path = self.paths()[1]
        tmp = path + ".tmp"
        try:
            with open(tmp, "w") as f:
                json.dump({"offset": int(offset), "head": self._head if offset or in_hand is not None else None,
                           "in_hand": in_hand, "by": self._id, "ts": time.time()}, f)
            os.replace(tmp, path)
            return True
        except Exception as exc:  # noqa: BLE001
            self.counts["cursor_write_failures"] += 1
            self._say(logging.ERROR, "cursor_write", "Mind conduit: the cursor %s cannot be written (%s: %s); nothing more is "
                      "taken in until it can; %d failures so far", path, type(exc).__name__, exc, self.counts["cursor_write_failures"])
            return False

    # ----------------------------------------------------------------- one pass

    def begin(self) -> Optional[int]:
        """Where to read from: the acknowledged position in THIS file. None = there is nothing to read, or it may not be read."""
        tract, _ = self.paths()
        try:
            with open(tract, "rb") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                try:
                    size = os.fstat(f.fileno()).st_size
                    head = f.read(_ENVELOPE).hex()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except FileNotFoundError:
            return None
        except OSError as exc:
            self.counts["read_failures"] += 1
            self._say(logging.ERROR, "read", "Mind conduit: %s cannot be read (%s)", tract, exc)
            return None
        if not size:
            self._head, self.position = None, 0
            return None
        cur = self._load_cursor()
        self._head = head
        if self._owed is not None and self._owed[0] == head and self._owed[1] > cur["offset"]:
            if not self._store_cursor(self._owed[1]):    # taken in already: reading on without the cursor would repeat it for ever
                return None
            self.position, self._owed = self._owed[1], None
            return self.position if self.position < size else self._at_end(size)
        self._owed = None
        offset = cur["offset"]
        fits = bool(cur["head"]) and head.startswith(cur["head"])
        if offset and not fits:
            self.counts["cursors_of_another_file"] += 1
            self._say(logging.ERROR, "generation", "Mind conduit: the cursor (%d) was made for another file than %s (%d bytes): it was "
                      "emptied, replaced or grown again since; reading this one from 0", offset, tract, size)
            offset = 0
        elif offset > size:
            self._say(logging.ERROR, "shorter", "Mind conduit: %s is shorter (%d) than what was read of it (%d): its tail was cut away "
                      "by something else; going on from its end", tract, size, offset)
            offset = size
        if cur["in_hand"] is not None and cur["by"] != self._id and fits:
            self.counts["entries_reread_after_an_exit"] += 1
            self._say(logging.WARNING, "reread", "Mind conduit: the last process ended while the entry at %s was being taken in; it is "
                      "taken in again (some of its vectors may reinforce twice); %d so far", cur["in_hand"],
                      self.counts["entries_reread_after_an_exit"])
        self.position = offset
        return offset if offset < size else self._at_end(size)

    def _at_end(self, size: int) -> None:
        self.empty(size)                                 # all of it was taken in before (the emptying had failed or was cut off)
        return None

    def frames(self, start: int) -> Iterator[Frame]:
        """Every stretch of the file from `start`, in order. Moves no cursor. The file is locked only while one is read."""
        tract, _ = self.paths()
        with open(tract, "rb") as f:
            pos = start
            while True:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                try:
                    size = os.fstat(f.fileno()).st_size
                    if pos >= size or os.stat(tract).st_ino != os.fstat(f.fileno()).st_ino:
                        return
                    frame = self._read(f, pos, size)
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
                yield frame
                pos = frame.end

    def hold(self, frame: Frame) -> bool:
        """Name the entry whose vectors are about to be deposited. False = the cursor cannot be written: deposit nothing."""
        return self._store_cursor(self.position, in_hand=frame.start)

    def ack(self, frame: Frame, moved: bool = False) -> bool:
        """This stretch was taken in (or passed over: counted and said here; or moved to the retry file). False = the cursor could not be written."""
        if frame.entry is None:
            n = frame.end - frame.start
            self.counts[frame.what] += 1
            self.counts["bytes_passed_over"] += n
            self._say(logging.WARNING, frame.what, "Mind conduit: %d bytes at %d were passed over: %s; %d such places, %d bytes so far",
                      n, frame.start, self.PASSED[frame.what], self.counts[frame.what], self.counts["bytes_passed_over"])
        elif not moved:
            self.counts["entries_acknowledged"] += 1
        self.position = frame.end
        if self._store_cursor(frame.end):
            return True
        self._owed = (self._head or "", frame.end)
        return False

    def empty(self, read_to: int) -> bool:
        """Cut the file to nothing when all of it was acknowledged and nothing was appended since. Always done at the end of
        the file, whatever its length: a fully read file can therefore never keep the writer at its bound."""
        tract, _ = self.paths()
        try:
            with open(tract, "r+b") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                try:
                    st = os.fstat(f.fileno())
                    if st.st_size != read_to or self.position != read_to or os.stat(tract).st_ino != st.st_ino:
                        return False                     # appended to meanwhile: the next pass reads on
                    os.ftruncate(f.fileno(), 0)
                    try:
                        os.fsync(f.fileno())
                    except OSError as exc:
                        self._say(logging.ERROR, "empty_sync", "Mind conduit: %s was emptied but the cut is not synced (%s): after a "
                                  "power loss it could be read again", tract, exc)
                    self._cursor_after_the_cut()
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except Exception as exc:  # noqa: BLE001
            self.counts["empty_failures"] += 1
            self._say(logging.ERROR, "empty", "Mind conduit: %s was read to its end (%d bytes) but could not be emptied (%s: %s); "
                      "%d failures so far", tract, read_to, type(exc).__name__, exc, self.counts["empty_failures"])
            return False
        self.counts["emptied"] += 1
        return True

    def _cursor_after_the_cut(self) -> None:
        """The file is empty: the cursor goes to 0. If that fails it is said, and the old one will not fit the next file."""
        self.position, self._owed = 0, None
        self._store_cursor(0)

    # ----------------------------------------------------------------- the retry file, its book, the quarantine

    def moved_before(self, frame: Frame) -> Optional[bool]:
        """None: a new entry. Else it already failed once and the process ended before the cursor passed it: it is (now) in
        the retry file and acknowledged, without another deposit. False = that could not be written."""
        if not self.book():
            return None
        raw = self._bytes(self.paths()[0], frame.start, frame.end)
        owed = self.book().get(hashlib.sha256(raw).hexdigest())
        return None if owed is None else self._move(frame, raw, owed)

    def to_retry(self, frame: Frame, owed: Optional[List[int]], cause: str) -> bool:
        """The first failed try: the entry goes WHOLE to the retry file and the cursor moves on. `owed` = which of its vectors
        are not in (None = all: it could not even be unpacked). False = the retry file cannot be written: it stays here."""
        raw = self._bytes(self.paths()[0], frame.start, frame.end)
        entry = {"tries": 1, "owed": owed, "moved": False}
        self.book()[hashlib.sha256(raw).hexdigest()] = entry
        self._store_book()                               # first: what is already in must not be deposited again after an exit
        self._say(logging.ERROR, "moved", "Mind conduit: the entry at %d was not taken in (%s): moved whole to the retry file, try 1 of %d; "
                  "%d moved so far", frame.start, cause, max_retries() + 1, self.counts["entries_moved_to_retry"] + 1)
        return self._move(frame, raw, entry)

    def _move(self, frame: Frame, raw: bytes, entry: Dict[str, Any]) -> bool:
        if not entry.get("moved"):
            if not self._append(self.paths()[0] + ".retry", raw):
                return False
            entry["moved"] = True
            self._store_book()
            self.counts["entries_moved_to_retry"] += 1
        return self.ack(frame, moved=True)

    def retry_length(self) -> int:
        """The retry file's length now: what a pulse offers again is what was there when it began."""
        try:
            return os.stat(self.paths()[0] + ".retry").st_size
        except FileNotFoundError:
            return 0

    def retries(self, length: int) -> Iterator[Tuple[Frame, str, Dict[str, Any]]]:
        """Each entry of the retry file up to `length`, with its key and its line of the book. The caller settles each one."""
        path = self.paths()[0] + ".retry"
        with open(path, "rb") as f:
            pos = 0
            while pos < length:
                frame = self._read(f, pos, length)
                pos = frame.end
                if frame.entry is None:                  # said and counted as damage on the conduit is
                    self.counts[frame.what] += 1
                    self.counts["bytes_passed_over"] += frame.end - frame.start
                    self._say(logging.WARNING, "retry_damage", "Mind conduit: %d bytes at %d of the retry file were passed over: %s",
                              frame.end - frame.start, frame.start, self.PASSED[frame.what])
                    yield frame, "", {"done": True}
                    continue
                key = hashlib.sha256(self._bytes(path, frame.start, frame.end)).hexdigest()
                yield frame, key, self.book().setdefault(key, {"tries": 1, "owed": None, "moved": True})

    def retried(self, frame: Frame, key: str, owed: Optional[List[int]], cause: Optional[str]) -> bool:
        """How one offer ended. cause None = all of it is in. True = the entry leaves the retry file."""
        line = self.book()[key]
        if cause is None:
            line["done"] = True
            self.counts["entries_taken_in_on_a_retry"] += 1
        else:
            line["tries"], line["owed"] = line["tries"] + 1, owed
            self.counts["retries_failed"] += 1
            if line["tries"] > max_retries():
                path = self.paths()[0]
                raw = self._bytes(path + ".retry", frame.start, frame.end)
                if self._append(path + ".quarantine", raw):
                    line["done"] = True
                    self.counts["entries_quarantined"] += 1
                    self._say(logging.ERROR, "quarantined", "Mind conduit: an entry (%d bytes, step written at %.3f) failed %d times (%s) and "
                              "was moved WHOLE to %s.quarantine; %d so far", len(raw), frame.entry.timestamp, line["tries"], cause, path,
                              self.counts["entries_quarantined"])
        self._store_book()                               # per entry: after an exit, what is in is not deposited again
        return bool(line.get("done"))

    def settle_retries(self, offered: List[Tuple[Frame, str, bool]]) -> None:
        """After a pulse's offers: the entries that are done leave the file; those that failed again go behind the ones not
        offered yet. The new file is written whole and synced, then put in place of the old one."""
        path = self.paths()[0] + ".retry"
        if not any(gone for _f, _k, gone in offered) and offered and offered[-1][0].end == self.retry_length():
            return                                       # every entry was offered and stays: nothing to rewrite
        try:
            end = offered[-1][0].end if offered else 0
            with open(path, "rb") as old, open(path + ".tmp", "wb") as new:
                old.seek(end)
                while True:
                    piece = old.read(_PIECE)
                    if not piece:
                        break
                    new.write(piece)
                for frame, _key, gone in offered:
                    if not gone:
                        old.seek(frame.start)
                        new.write(old.read(frame.end - frame.start))
                new.flush()
                os.fsync(new.fileno())
                left = new.tell()
            os.replace(path + ".tmp", path)
            if not left:
                os.unlink(path)
        except Exception as exc:  # noqa: BLE001 -- the old file stands; the book knows what is done
            self.counts["retry_file_failures"] += 1
            self._say(logging.ERROR, "settle", "Mind conduit: the retry file cannot be rewritten (%s: %s); what is done in it is known and is "
                      "not deposited again; %d such failures so far", type(exc).__name__, exc, self.counts["retry_file_failures"])
            return
        for _frame, key, gone in offered:
            if gone:
                self.book().pop(key, None)
        self._store_book(sync=True)

    @staticmethod
    def _bytes(path: str, start: int, end: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(start)
            return f.read(end - start)

    def book(self) -> Dict[str, Dict[str, Any]]:
        if self._book is None:
            path, self._book = self.paths()[0] + ".retries", {}
            try:
                with open(path) as f:
                    self._book = {str(k): {"tries": int(v["tries"]), "owed": v["owed"], "moved": bool(v.get("moved")),
                                           "done": bool(v.get("done"))} for k, v in json.load(f).items()}
            except FileNotFoundError:
                pass
            except Exception as exc:  # noqa: BLE001
                self._say(logging.ERROR, "book", "Mind conduit: %s cannot be read (%s: %s): tries are counted from one, and vectors that are "
                          "in may be deposited again", path, type(exc).__name__, exc)
        return self._book

    def _store_book(self, sync: bool = False) -> None:
        path = self.paths()[0] + ".retries"
        try:
            with open(path + ".tmp", "w") as f:
                json.dump(self.book(), f)
                if sync:
                    f.flush()
                    os.fsync(f.fileno())
            os.replace(path + ".tmp", path)
        except Exception as exc:  # noqa: BLE001
            self.counts["retry_file_failures"] += 1
            self._say(logging.ERROR, "book_store", "Mind conduit: %s cannot be written (%s: %s): after an exit vectors that are in may be "
                      "deposited again", path, type(exc).__name__, exc)

    def _append(self, path: str, raw: bytes) -> bool:
        """Append one raw frame, durably. A frame the file already ends with (an exit before the next step) is not doubled."""
        try:
            new = not os.path.exists(path)
            fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "r+b") as f:
                size = f.seek(0, os.SEEK_END)
                f.seek(max(0, size - len(raw)))
                if f.read(len(raw)) != raw:
                    f.seek(0, os.SEEK_END)
                    f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            if new:
                folder = os.open(os.path.dirname(path), os.O_RDONLY)
                try:
                    os.fsync(folder)
                finally:
                    os.close(folder)
            return True
        except Exception as exc:  # noqa: BLE001 -- never thrown away: the entry stays where it is
            self.counts["retry_file_failures"] += 1
            self._say(logging.ERROR, "append", "Mind conduit: an entry cannot be written to %s (%s: %s): it stays where it is; %d such "
                      "failures so far", path, type(exc).__name__, exc, self.counts["retry_file_failures"])
            return False

    # ----------------------------------------------------------------- frames

    def _read(self, f: Any, pos: int, size: int) -> Frame:
        total, what = self._check(f, pos, size)
        if what == "entry":
            f.seek(pos)
            entry = self._decode(f.read(total))
            if entry is not None:
                return Frame(pos, pos + total, entry, "entry")
            return Frame(pos, pos + total, None, "frames_of_another_shape")
        nxt = self._next_whole_frame(f, pos + 1, size)
        return Frame(pos, size if nxt is None else nxt, None, what)

    @staticmethod
    def _decode(data: bytes) -> Any:
        """The wheel's own entry object, if its reader yields one and really read the whole frame."""
        import ng_tract
        reader = ng_tract.TractReader(data)
        entry = next(iter(reader), None)
        return entry if entry is not None and reader.position() == len(data) else None

    @staticmethod
    def _check(f: Any, pos: int, size: int) -> Tuple[int, str]:
        """(length, "entry") for a whole frame whose checksum fits, else (0, what is wrong). The checksum is taken in pieces."""
        f.seek(pos)
        env = f.read(_ENVELOPE)
        if env[:2] != _MAGIC:
            return 0, "residue_not_a_frame"
        if len(env) < _ENVELOPE:
            return 0, "frames_cut_short"
        total, checksum = struct.unpack_from("=I", env, 4)[0], struct.unpack_from("=I", env, 16)[0]
        if total < _ENVELOPE:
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
        """Counts only, with the file's length and how much of it is not acknowledged yet."""
        out: Dict[str, Any] = dict(self.counts)
        try:
            size = os.stat(self.paths()[0]).st_size
            out.update(file_bytes=size, bytes_not_yet_taken_in=max(0, size - self.position))
        except FileNotFoundError:
            out.update(file_bytes=0, bytes_not_yet_taken_in=0)
        except OSError as exc:
            out["file_error"] = type(exc).__name__
        for name in ("retry", "quarantine"):
            try:
                out[name + "_bytes"] = os.stat(self.paths()[0] + "." + name).st_size
            except FileNotFoundError:
                out[name + "_bytes"] = 0
            except OSError as exc:
                out[name + "_error"] = type(exc).__name__
        out["entries_waiting_in_the_retry_file"] = sum(1 for v in dict(self._book or {}).values() if not v.get("done"))
        out["max_retries"] = max_retries()
        return out
