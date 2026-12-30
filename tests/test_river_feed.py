"""
Tests for protoUniBrain's River feed (the Commons bucket), its ET_TRACTS_DIR-scoped deposits, and the
ELMER_WORKSPACE_DIR-scoped instance files (#1075 / #1079).

# ---- Changelog ----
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
    start = reader.begin()
    if start is None:
        return []
    out = []
    for f in reader.frames(start):
        out.append(f)
        if ack:
            assert reader.ack(f)
    if ack:
        reader.empty(reader.position)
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
    assert r.begin() is None
    open(tract, "wb").close()
    assert r.begin() is None and not os.path.exists(cursor)


def test_reading_moves_nothing_only_the_acknowledgement_does(conduit):
    write, tract, cursor = conduit
    for t in (1, 2, 3):
        write(t, fired=["a"])
    r = MindConduitReader()
    assert _steps(_all(r, ack=False)) == [1, 2, 3] and not os.path.exists(cursor)
    first = next(r.frames(r.begin()))
    assert r.ack(first)
    assert _steps(_all(MindConduitReader(), ack=False)) == [2, 3], "a new process goes on after what was acknowledged"


def test_a_fully_read_file_is_emptied_whatever_its_length_and_the_writer_goes_on(conduit):
    write, tract, cursor = conduit
    write(1)
    r = MindConduitReader()
    assert _steps(_all(r)) == [1] and os.path.getsize(tract) == 0 and r.counts["emptied"] == 1
    write(2)
    assert _steps(_all(r)) == [2] and r.counts["cursors_of_another_file"] == 0


def test_a_failure_between_the_cut_and_the_cursor_never_skips_new_data(conduit, monkeypatch, caplog):
    write, tract, cursor = conduit
    write(1, fired=["a" * 30])
    r = MindConduitReader()
    monkeypatch.setattr(r, "_cursor_after_the_cut", lambda: None)          # the process ends right after the cut
    assert _steps(_all(r)) == [1] and os.path.getsize(tract) == 0
    old = json.load(open(cursor))["offset"]
    for t in (2, 3, 4):
        write(t, fired=["b" * 30])
    assert os.path.getsize(tract) > old > 0, "the file grew past the old cursor: an offset alone would skip entries"
    again = MindConduitReader()
    with caplog.at_level("ERROR", logger="elmer.mind_conduit"):
        assert _steps(_all(again)) == [2, 3, 4]
    assert again.counts["cursors_of_another_file"] == 1 and "made for another file" in caplog.text


def test_a_replaced_or_shorter_file_and_an_unreadable_cursor_are_read_from_zero_and_said(conduit, caplog):
    write, tract, cursor = conduit
    for t in (1, 2):
        write(t)
    r = MindConduitReader()
    r.ack(next(r.frames(r.begin())))
    os.remove(tract)
    write(3)
    with caplog.at_level("ERROR", logger="elmer.mind_conduit"):
        assert _steps(_all(MindConduitReader(), ack=False)) == [3]
        open(cursor, "w").write("{not json")
        bad = MindConduitReader()
        assert _steps(_all(bad, ack=False)) == [3] and bad.counts["cursors_of_another_file"] == 1
    assert "cannot be read" in caplog.text


def test_a_cursor_that_cannot_be_written_stops_the_reading_and_repeats_nothing(conduit, monkeypatch, caplog):
    write, tract, cursor = conduit
    write(1), write(2)
    r = MindConduitReader()
    frame = next(r.frames(r.begin()))
    real = r._store_cursor
    monkeypatch.setattr(os, "replace", lambda *a: (_ for _ in ()).throw(OSError("full")))
    with caplog.at_level("ERROR", logger="elmer.mind_conduit"):
        assert r.hold(frame) is False, "not named in the cursor: nothing of it may be deposited"
        assert r.ack(frame) is False
        assert r.begin() is None, "still not writable: nothing more is taken in"
    monkeypatch.undo()
    monkeypatch.setenv("ET_TRACTS_DIR", os.path.dirname(os.path.dirname(tract)))
    assert _steps(r.frames(r.begin())) == [2], "what was taken in is not taken in again once it can be written"
    assert "cannot be written" in caplog.text and r.counts["cursor_write_failures"] >= 2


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
    write(3)
    assert _steps(_all(r)) == [3]


def test_a_whole_frame_the_wheel_does_not_decode_is_named(conduit):
    import struct
    import zlib
    write, tract, cursor = conduit
    payload = b"an older payload"
    with open(tract, "wb") as f:
        f.write(b"BT\x01\x02" + struct.pack("=I", 24 + len(payload)) + struct.pack("=d", 1.0) + struct.pack("=I", zlib.crc32(payload))
                + b"\x01\x00\x00\x00" + payload)
    write(5)
    r = MindConduitReader()
    assert _steps(_all(r)) == [5] and r.counts["frames_of_another_shape"] == 1 and r.counts["bytes_passed_over"] == 40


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
        waited.append(t.is_alive())                                          # (asserted outside: empty() lets no exception out)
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
    for f in r.frames(r.begin()):
        r.ack(f)
    write(2)                                                                 # between the last read and the emptying
    assert r.empty(r.position) is False and r.counts["emptied"] == 0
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
