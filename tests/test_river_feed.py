"""
Tests for protoUniBrain's River feed (the Commons bucket), its ET_TRACTS_DIR-scoped deposits, and the
ELMER_WORKSPACE_DIR-scoped instance files (#1075 / #1079).

# ---- Changelog ----
# [2026-12-30 14:07] DudeMan CC (laptop; brief conduit1229 addendum 23; outside review 5) -- the real wheel's repair while a pass is open; no count outlives its line
# [2026-12-30 10:18] DudeMan CC (laptop; brief conduit1229 addendum 22; outside review 4 H2) -- the real wheel's tail repair and this reader judge a header alike
# [2026-12-30 05:25] DudeMan CC (laptop; brief conduit1229 addendum 21; outside review 3) -- an append behind a damaged tail; the tail is said each time
# [2026-12-30 02:13] DudeMan CC (laptop; brief conduit1229 addendum 20) -- one handle a pass, the file by device and inode, the cursor at zero before
#   the cut: another file of the same length, a file of two bytes, a tail repaired meanwhile (outside review 2: R1, R2).
# [2026-12-29 22:12] DudeMan CC (laptop; brief conduit1229 addendum 15 point 7) -- the reader's own tests (core/mind_conduit.py)
#   What: acknowledgement per entry, the file's identity, the failure between the cut and the cursor, damage in the middle and
#         at the end, an append waiting inside the emptying window, a writer and a reader side by side.
#   Why:  outside review 1 M7: the earlier race test appended before the emptying began.
# [2026-12-29 13:28] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 PART B) -- the River feed is the mind's conduit
#   What: the Commons-bucket tests are replaced by tests of the restored tract + cursor reader: real entries written
#         with the wheel's own deposit_topology under a made-up ET_TRACTS_DIR, read by _read_river_delta().
#   Why:  the body reads its own mind's conduit, not the Commons (proto_brain_socket.py changelog 2026-12-29).
#   How:  the real ng_tract wheel (no fake) for the conduit tests; a Commons or ng_embed that is touched fails the test.
# [2026-10-11] Claude Code (Opus 5.5, lane river-feed-fix) — created
#   What: _read_river_delta() buckets the Commons (watermark, oldest-first order, raw text embedded at the bucket,
#         embedding fallback, bounded, no re-delivery from the ms-rounded recency); deposits use the canonical deposit_experience(raw, source, tract_paths)
#         shape under ET_TRACTS_DIR; instance_paths defaults are byte-identical when the variables are unset.
#   Why:  the River moved to the Commons (no tracts/neurograph/<peer>.tract writer exists); LAW 5 path scoping.
#   How:  fake `commons`, `ng_embed` and `ng_tract` modules in sys.modules; no torch, no model load.
# -------------------
"""

import json
import os
import sys
import threading
import time
import types

import numpy as np
import pytest

from core import instance_paths
import core.proto_brain_socket as pbs
from core.mind_conduit import MindConduitReader
from core.proto_brain_socket import ProtoUniBrainSocket


class _Forbidden(types.ModuleType):
    """A module the body's intake must not touch any more: any attribute access fails the test."""

    def __getattr__(self, name):
        raise AssertionError("the body's intake touched %s.%s" % (self.__name__, name))


@pytest.fixture
def conduit(monkeypatch, tmp_path):
    """A made-up tracts root; the Commons and ng_embed are forbidden; returns (write, tract path, cursor path)."""
    import msgpack
    import ng_tract
    assert hasattr(ng_tract, "TractReader"), "the real wheel, not a fake"
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    monkeypatch.setitem(sys.modules, "commons", _Forbidden("commons"))
    monkeypatch.setitem(sys.modules, "ng_embed", _Forbidden("ng_embed"))
    tract = str(tmp_path / "tracts" / "neurograph" / "proto_unibrain.tract")
    cursor = str(tmp_path / "tracts" / "neurograph" / "proto_unibrain.cursor")
    os.makedirs(os.path.dirname(tract))

    def write(timestep, fired=(), hes=(), pruned=0, sprouted=0, confirmed=0, surprised=0):
        raw = msgpack.packb({
            "timestep": timestep, "fired_node_ids": list(fired), "fired_hyperedge_ids": list(hes),
            "synapses_pruned": pruned, "synapses_sprouted": sprouted,
            "predictions_confirmed": confirmed, "predictions_surprised": surprised}, use_bin_type=True)
        ng_tract.deposit_topology(raw, "neurograph", [tract])

    return write, tract, cursor


def _step(entry):
    import msgpack
    return msgpack.unpackb(bytes(entry.raw()), raw=False)


def _all(reader, ack=True):
    """One pass as the intake makes it, without a substrate: every stretch, acknowledged, then the emptying."""
    out = []
    try:
        if reader.begin():
            for f in reader.frames():
                out.append(f)
                if ack:
                    assert reader.ack(f)
            if ack:
                reader.finish()
    finally:
        reader.close()
    return out


def _steps(frames):
    return [_step(f.entry)["timestep"] for f in frames if f.entry is not None]


def _corrupt(path, at, data):
    with open(path, "r+b") as f:
        f.seek(at)
        f.write(data)


# ---------------------------------------------------------------- the encoder's side

def test_the_newest_entry_offered_reaches_the_encoder_whole(conduit):
    import msgpack
    import ng_tract
    write, tract, cursor = conduit
    vecs = [np.full(768, i / 10.0, dtype="<f4").tobytes() for i in range(40)] + [None]
    raw = msgpack.packb({"timestep": 9, "fired_node_ids": ["n%d" % i for i in range(41)], "fired_hyperedge_ids": ["h"],
                         "synapses_pruned": 1, "synapses_sprouted": 2, "predictions_confirmed": 3, "predictions_surprised": 4,
                         "fired_node_embeddings": vecs}, use_bin_type=True)
    write(8, fired=["a"])
    ng_tract.deposit_topology(raw, "neurograph", [tract])
    sock = ProtoUniBrainSocket()
    assert sock._read_river_delta() is None, "nothing offered: the encoder's idle path"
    for f in _all(MindConduitReader()):
        sock.offer_entry(f.entry)
    d = sock._read_river_delta()
    assert d["outcomes"] is None and type(d["topology"]).__name__ == "PyTopologyEntry" and bytes(d["topology"].raw()) == raw
    assert len(ng_tract.extract_topology_features(d["topology"], 8)[1]) == 8
    assert sock._read_river_delta() is None, "an entry is given once"
    assert sock.encoder_status() == {"entries_offered_to_the_body": 2, "entries_given_to_the_encoder": 1,
                                     "entries_passed_for_a_newer_one": 1}


# ---------------------------------------------------------------- the cursor

def test_no_file_and_an_empty_file_are_nothing_to_read(conduit):
    _write, tract, cursor = conduit
    r = MindConduitReader()
    assert _all(r) == []
    open(tract, "wb").close()
    assert _all(r) == [] and not os.path.exists(cursor)


def test_reading_moves_nothing_only_the_acknowledgement_does(conduit):
    write, tract, cursor = conduit
    for t in (1, 2, 3):
        write(t, fired=["a"])
    r = MindConduitReader()
    assert _steps(_all(r, ack=False)) == [1, 2, 3] and not os.path.exists(cursor)
    r.begin()
    assert r.ack(next(r.frames()))
    r.close()
    assert _steps(_all(r, ack=False)) == [2, 3] and _steps(_all(MindConduitReader(), ack=False)) == [2, 3]


def test_a_fully_read_file_is_emptied_whatever_its_length_and_the_writer_goes_on(conduit):
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    assert _steps(_all(r)) == [1] and os.path.getsize(tract) == 0 and r.counts["emptied"] == 1
    write(2)
    assert _steps(_all(r)) == [2] and r.counts["started_over"] == 0 == r.counts["entries_reread_after_an_exit"]


def test_the_file_that_was_read_is_the_file_that_is_cut(conduit):
    """Review 2 R1: another file under the same name, of the same length, is put there while a pass runs."""
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    assert r.begin()
    for f in r.frames():
        r.ack(f)
    os.rename(tract, tract + ".away")
    write(7)
    assert os.path.getsize(tract) == os.path.getsize(tract + ".away")
    r.finish()
    r.close()
    assert os.path.getsize(tract) > 0 and os.path.getsize(tract + ".away") == 0, "the unread file was not touched"
    assert _steps(_all(r)) == [7]


@pytest.mark.parametrize("same_life", [True, False])
def test_another_file_of_the_same_length_is_read_from_its_beginning(conduit, caplog, same_life):
    write, tract, cursor = conduit
    write(1), write(2)
    r = MindConduitReader()
    r.begin()
    r.ack(next(r.frames()))
    r.close()
    os.rename(tract, tract + ".away")
    write(8), write(9)
    r = r if same_life else MindConduitReader()
    with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
        assert _steps(_all(r)) == [8, 9]
    assert r.counts["started_over"] == 1 and "made for another file" in caplog.text


def test_a_file_of_two_bytes_then_a_new_entry(conduit):
    """Review 2 R2: a file holding only `BT` was acknowledged, and a fresh frame was then resumed at byte 2."""
    write, tract, cursor = conduit
    with open(tract, "wb") as f:
        f.write(b"BT")
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        r.ack(f)
    r.close()                                                # the process ends before the emptying
    with open(tract, "wb"):
        pass                                                 # cut by something else, the same inode
    write(5)
    assert _steps(_all(MindConduitReader())) == [5]


@pytest.mark.parametrize("cursor_text,why", [('{"file": null, "offset": 7}', "made for another file"), ("{not json", "cannot be read"), ("", "cannot be read")])
def test_an_unusable_cursor_starts_at_zero_and_is_said(conduit, caplog, cursor_text, why):
    write, tract, cursor = conduit
    write(3)
    open(cursor, "w").write(cursor_text)
    r = MindConduitReader()
    with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
        assert _steps(_all(r)) == [3]
    assert why in caplog.text and r.counts["started_over"] == 1


def test_a_cursor_past_the_end_or_off_a_boundary_starts_at_zero_and_is_said(conduit, caplog):
    write, tract, cursor = conduit
    write(1), write(2)
    st = os.stat(tract)
    for offset, why in ((10 ** 6, "past the file's end"), (30, "no whole entry begins")):
        json.dump({"file": [st.st_dev, st.st_ino], "offset": offset}, open(cursor, "w"))
        r = MindConduitReader()
        with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
            assert _steps(_all(r, ack=False)) == [1, 2]
        assert why in caplog.text and r.counts["started_over"] == 1


def test_a_cursor_that_cannot_be_written_stops_the_intake_and_repeats_nothing(conduit, monkeypatch, caplog):
    write, tract, cursor = conduit
    write(1), write(2)
    r = MindConduitReader()
    r.begin()
    frame = next(r.frames())
    real = os.replace
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with caplog.at_level("ERROR", logger="elmer.mind_conduit"):
        assert r.hold(frame) is False, "not named in the cursor: nothing of it may be taken in"
        assert r.ack(frame) is False
    r.close()
    monkeypatch.setattr(os, "replace", real)
    assert _steps(_all(r)) == [2], "this process knows its place"
    assert "cannot be written" in caplog.text and r.counts["cursor_failures"] == 2


def test_without_the_cursor_at_zero_nothing_is_cut(conduit, monkeypatch):
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    real, seen = r._store_cursor, []

    def store(offset, **k):
        if k.get("cutting"):
            seen.append((offset, k["sync"], os.path.getsize(tract)))
            return False
        return real(offset, **k)
    monkeypatch.setattr(r, "_store_cursor", store)
    size = os.path.getsize(tract)
    assert _steps(_all(r)) == [1] and os.path.getsize(tract) == size and seen == [(0, True, size)], "first the cursor, synced, then the cut"


# ---------------------------------------------------------------- damage: every byte is named

@pytest.mark.parametrize("what", ["frames_damaged", "residue_not_a_frame"])
def test_damage_in_the_middle_costs_only_itself_and_is_named_with_its_place(conduit, caplog, what):
    write, tract, cursor = conduit
    ends = []
    for t in (1, 2, 3):
        write(t, fired=["x" * 50])
        ends.append(os.path.getsize(tract))
    if what == "frames_damaged":
        _corrupt(tract, ends[0] + 60, b"\xff\xff\xff")                      # inside the payload of entry 2
    else:
        _corrupt(tract, ends[0], b"{ not a frame")                           # its magic is gone; it begins like a JSON line
    r = MindConduitReader()
    with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
        assert _steps(_all(r)) == [1, 3], "a residue that begins with a brace does not swallow the entry behind it"
    assert r.counts[what] == 1 and r.counts["bytes_passed_over"] == ends[1] - ends[0]
    assert "at %d were passed over" % ends[0] in caplog.text


def test_a_wrong_length_does_not_swallow_what_follows(conduit):
    import struct
    write, tract, cursor = conduit
    write(1)
    one = os.path.getsize(tract)
    write(2), write(3)
    for wrong in (10, 2 ** 31):                                              # too short for a frame; longer than the file
        _corrupt(tract, one + 4, struct.pack("=I", wrong))
        assert _steps(_all(MindConduitReader(), ack=False)) == [1, 3]


def test_a_torn_tail_is_counted_and_does_not_keep_the_file_full(conduit, caplog):
    write, tract, cursor = conduit
    write(1)
    one = os.path.getsize(tract)
    write(2)
    with open(tract, "r+b") as f:
        f.truncate(one + 40)                                                 # entry 2 was cut off by a crash
    r = MindConduitReader()
    with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
        assert _steps(_all(r)) == [1]
    assert r.counts["frames_cut_short"] == 1 and r.counts["bytes_passed_over"] == 40 and os.path.getsize(tract) == 0
    assert "40 bytes at %d were passed over" % one in caplog.text
    write(3)
    assert _steps(_all(r)) == [3]


def test_a_tail_that_was_repaired_meanwhile_is_not_cut_away_with_the_entry_in_its_place(conduit):
    """The wheel's first append cuts a torn tail off and writes its frame there: it may have exactly the tail's length."""
    write, tract, cursor = conduit
    write(1)
    one = os.path.getsize(tract)
    write(2)
    whole = open(tract, "rb").read()
    _corrupt(tract, one + 60, b"\xff\xff")                                   # damage of a whole frame's length at the end
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        r.ack(f)
    _corrupt(tract, 0, whole)                                                # an entry of the same length stands there now
    assert r.finish() is False and os.path.getsize(tract) == len(whole)
    r.close()
    assert _steps(_all(r)) == [2] and r.counts["bytes_passed_over"] == 0


def test_an_append_behind_a_damaged_tail_does_not_make_the_reader_forget_the_tail(conduit):
    """The file grew between the tail and the reader's next look: it read on, and the tail was passed without a count."""
    write, tract, cursor = conduit
    write(1), write(2)
    size = os.path.getsize(tract)
    _corrupt(tract, size - 4, b"\xff\xff\xff\xff")
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        if f.tail:
            write(3)
        r.ack(f)
    assert r.finish() is False
    r.close()
    assert _steps(_all(r)) == [3] and r.counts["frames_damaged"] == 1 and r.counts["bytes_passed_over"] == size - size // 2


def test_every_tail_that_is_cut_is_said_also_within_the_same_minute(conduit, caplog):
    write, tract, cursor = conduit
    r = MindConduitReader()
    with caplog.at_level("WARNING", logger="elmer.mind_conduit"):
        for _ in range(3):
            with open(tract, "wb") as f:
                f.write(b"BT")
            _all(r)
    assert caplog.text.count("this tail is being cut") == 3 == r.counts["frames_cut_short"]


def _a_new_writer(tract, timestep):
    """The first append of a new process, by the real wheel: it repairs the tail. Returns what the wheel printed."""
    import subprocess
    code = ("import msgpack, ng_tract, sys; ng_tract.deposit_topology(msgpack.packb({'timestep': int(sys.argv[2]), 'fired_node_ids': [], 'fired_hyperedge_ids': [], "
            "'synapses_pruned': 0, 'synapses_sprouted': 0, 'predictions_confirmed': 0, 'predictions_surprised': 0}, use_bin_type=True), 'neurograph', [sys.argv[1]])")
    return subprocess.run([sys.executable, "-c", code, tract, str(timestep)], check=True, capture_output=True, text=True, timeout=60).stderr


@pytest.mark.parametrize("same_life", [True, False], ids=["the same reader", "a restarted reader"])
@pytest.mark.parametrize("byte,value", [(2, 9), (3, 9)], ids=["version", "type"])
def test_a_tail_the_wheel_will_replace_by_a_frame_of_its_length_is_never_acknowledged(conduit, byte, value, same_life):
    """Review 4 H2: the checksum fits, so this reader took the frame; the wheel's first append cut it and wrote another in its place."""
    write, tract, cursor = conduit
    write(1), write(2)
    size = os.path.getsize(tract)
    _corrupt(tract, size // 2 + byte, bytes([value]))
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        r.ack(f)                                                             # its process does not come to the emptying
    r.close()
    assert "TORN TAIL repaired" in _a_new_writer(tract, 3) and os.path.getsize(tract) == size, "the same length"
    r = r if same_life else MindConduitReader()
    assert _steps(_all(r)) == [3], "the new entry is read, not cut away with the old tail"
    assert os.path.getsize(tract) == 0


@pytest.mark.parametrize("byte,value", [(2, 9), (3, 9), (30, 255)], ids=["version", "type", "checksum"])
def test_the_real_wheel_replaces_the_tail_while_the_pass_is_open(conduit, byte, value):
    """The reader has met the damaged tail and is about to empty the file; a new writer cuts it and puts a frame of its length there."""
    write, tract, cursor = conduit
    write(1), write(2)
    size = os.path.getsize(tract)
    _corrupt(tract, size // 2 + byte, bytes([value]))
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        r.ack(f)
    assert "TORN TAIL repaired" in _a_new_writer(tract, 3) and os.path.getsize(tract) == size, "the same length, the same file"
    assert r.finish() is False and os.path.getsize(tract) == size
    r.close()
    assert _steps(_all(r)) == [3] and os.path.getsize(tract) == 0


def test_the_second_damaged_place_of_a_minute_gets_its_line(conduit, caplog):
    """Review 5 M2: the line had the first count; the second place was counted and never said."""
    write, tract, cursor = conduit
    for t in range(1, 6):
        write(t)
    one = os.path.getsize(tract) // 5
    for i in (1, 3):
        _corrupt(tract, one * i + 40, b"\xff\xff")
    r = MindConduitReader()
    with caplog.at_level("ERROR", logger="elmer.mind_conduit"):
        assert _steps(_all(r)) == [1, 3, 5] and r.counts["frames_damaged"] == 2
        r._say.owed()
        assert len(caplog.records) == 1 and "at %d were passed over" % one in caplog.text, "the quiet minute"
        r._say._seen["frames_damaged"] -= 60
        r._say.owed(), r._say.owed()
    assert len(caplog.records) == 2 and "1 more of this kind since the last line, the first at %d, the last at %d" % (one * 3, one * 3) in caplog.text


@pytest.mark.parametrize("byte,value", [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2), (3, 3), (3, 4), (3, 255)])
def test_this_reader_and_the_wheels_repair_agree_on_every_header(conduit, byte, value):
    """The rule's shape is a copy (the wheel does not expose its check): if the wheel's changes, this fails."""
    write, tract, cursor = conduit
    write(1), write(2)
    size = os.path.getsize(tract)
    _corrupt(tract, size // 2 + byte, bytes([value]))
    with open(tract, "rb") as f:
        whole = MindConduitReader._check(f, size // 2, size)[1] == "entry"
    assert ("TORN TAIL repaired" not in _a_new_writer(tract, 3)) == whole


def test_a_whole_frame_without_an_object_is_this_readers_failure_and_moves_nothing(conduit, caplog):
    import struct
    import zlib
    write, tract, cursor = conduit
    payload = b"an older payload"
    with open(tract, "wb") as f:
        f.write(b"BT\x01\x02" + struct.pack("=I", 24 + len(payload)) + struct.pack("=d", 1.0) + struct.pack("=I", zlib.crc32(payload))
                + b"\x01\x00\x00\x00" + payload)
    write(5)
    r = MindConduitReader()
    got = _all(r, ack=False)
    assert len(got) == 1 and got[0].entry is None and got[0].end == got[0].start == 0 and "no object" in got[0].what and got[0].what not in r.PASSED
    assert r.position == 0 and r.counts["bytes_passed_over"] == 0


def test_the_file_is_never_read_in_one_allocation(conduit, monkeypatch):
    write, tract, cursor = conduit
    for t in range(1, 60):
        write(t, fired=["y" * 200] * 20)
    size, asked = os.path.getsize(tract), []
    r = MindConduitReader()
    real = r._check
    monkeypatch.setattr(type(r), "_decode", staticmethod(lambda d, _r=type(r)._decode: (asked.append(len(d)), _r(d))[1]))
    assert len(_steps(_all(r))) == 59 and max(asked) < size / 20


# ---------------------------------------------------------------- the writer and the emptying at the same time

def test_an_append_that_arrives_inside_the_emptying_is_never_lost(conduit, monkeypatch):
    """The writer is released only when the reader holds the exclusive lock and has already checked the file's length."""
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    waited, t = [], None
    real = os.ftruncate

    def cut(fd, n):
        nonlocal t
        t = threading.Thread(target=write, args=(2,))
        t.start()
        time.sleep(0.3)                                                      # the wheel's append is waiting for this lock
        waited.append(t.is_alive())                                          # (asserted outside: finish() lets no exception out)
        real(fd, n)
    monkeypatch.setattr(os, "ftruncate", cut)
    assert _steps(_all(r)) == [1]
    t.join(10)
    monkeypatch.setattr(os, "ftruncate", real)
    assert waited == [True], "the append waited outside while the file was cut"
    assert _steps(_all(r)) == [2]


def test_what_was_appended_after_the_last_read_is_never_cut(conduit):
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    r.begin()
    for f in r.frames():
        r.ack(f)
    write(2)                                                                 # between the last read and the emptying
    assert r.finish() is False and r.counts["emptied"] == 0
    r.close()
    assert _steps(_all(r)) == [2] and r.counts["bytes_passed_over"] == 0


def test_a_writer_and_a_reader_side_by_side_lose_and_repeat_nothing(conduit):
    write, tract, cursor = conduit
    r, got, done = MindConduitReader(), [], threading.Event()

    def writing():
        for t in range(1, 401):
            write(t, fired=["z"] * (t % 7))
            if t % 20 == 0:
                time.sleep(0.02)                                             # so that the file is emptied many times meanwhile
        done.set()
    w = threading.Thread(target=writing)
    w.start()
    while not done.is_set() or os.path.getsize(tract):
        got += _steps(_all(r))
    w.join()
    assert got == list(range(1, 401)) and r.counts["bytes_passed_over"] == 0 and r.counts["emptied"] >= 1


def test_the_intake_has_no_commons_bucket_and_no_embedder():
    import core.mind_conduit as mc
    for src in (open(mc.__file__).read(), open(pbs.__file__).read().split("    def offer_entry(")[1].split("    def health(self)")[0]):
        code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
        for word in ("bucket_recent", "get_commons", "ng_embed", "embed(", "record_outcome"):
            assert word not in code, word


def test_tracts_root_follows_et_tracts_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("ET_TRACTS_DIR", raising=False)
    assert instance_paths.tracts_root() == os.path.expanduser("~/.et_modules/tracts")
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    assert instance_paths.tracts_root() == str(tmp_path / "tracts")


def test_instance_file_default_unchanged_and_scoped_when_set(monkeypatch, tmp_path):
    monkeypatch.delenv("ELMER_WORKSPACE_DIR", raising=False)
    assert instance_paths.instance_file("~/.elmer/competence_delta.jsonl", "competence_delta.jsonl") == \
        os.path.expanduser("~/.elmer/competence_delta.jsonl")
    monkeypatch.setenv("ELMER_WORKSPACE_DIR", str(tmp_path / "ws"))
    assert instance_paths.instance_file("~/.elmer/competence_delta.jsonl", "competence_delta.jsonl") == \
        str(tmp_path / "ws" / "competence_delta.jsonl")


def test_brain_switcher_lock_path_scoping(monkeypatch, tmp_path):
    from core.brain_switcher import BrainSwitcher
    monkeypatch.delenv("ELMER_WORKSPACE_DIR", raising=False)
    get = BrainSwitcher._get_lock_file_path
    assert get(None) == os.path.expanduser("~/.et_modules/elmer/proto_body.lock")
    monkeypatch.setenv("ELMER_WORKSPACE_DIR", str(tmp_path))
    assert get(None) == str(tmp_path / "proto_body.lock")


def test_latent_deposit_uses_canonical_shape_under_et_tracts_dir(monkeypatch, tmp_path):
    calls = []
    nt = types.ModuleType("ng_tract")

    def deposit_experience(raw, source, tract_paths):   # the canonical wheel's positional shape
        calls.append((raw, source, tract_paths))

    nt.deposit_experience = deposit_experience
    monkeypatch.setitem(sys.modules, "ng_tract", nt)
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path))

    class _H:
        def squeeze(self, _):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.ones((2, 3), dtype=np.float32)

    sock = ProtoUniBrainSocket()
    sock._deposit_to_river(_H())
    assert len(calls) == 1
    raw, source, paths = calls[0]
    assert raw == np.ones((2, 3), dtype=np.float32).tobytes()
    assert source == "proto_unibrain"
    assert paths == [str(tmp_path / "proto_unibrain" / "latent.tract")]


def test_latent_deposit_failure_warns_once(monkeypatch, tmp_path, caplog):
    nt = types.ModuleType("ng_tract")

    def deposit_experience(raw, source, tract_paths):
        raise TypeError("bad shape")

    nt.deposit_experience = deposit_experience
    monkeypatch.setitem(sys.modules, "ng_tract", nt)
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path))

    class _H:
        def squeeze(self, _):
            return self

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self):
            return np.ones(1, dtype=np.float32)

    sock = ProtoUniBrainSocket()
    with caplog.at_level("DEBUG", logger="elmer.proto_brain"):
        sock._deposit_to_river(_H())
        sock._deposit_to_river(_H())
    warns = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warns) == 1
