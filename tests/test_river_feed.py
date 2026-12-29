"""
Tests for protoUniBrain's River feed (the Commons bucket), its ET_TRACTS_DIR-scoped deposits, and the
ELMER_WORKSPACE_DIR-scoped instance files (#1075 / #1079).

# ---- Changelog ----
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
import types

import numpy as np
import pytest

from core import instance_paths
import core.proto_brain_socket as pbs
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


def test_no_conduit_and_empty_conduit_are_idle(conduit):
    _write, tract, cursor = conduit
    sock = ProtoUniBrainSocket()
    assert sock._read_river_delta() is None                  # no file
    open(tract, "wb").close()
    assert sock._read_river_delta() is None                  # empty file
    assert not os.path.exists(cursor)
    assert (sock._river_reads, sock._river_entries, sock._river_passed) == (0, 0, 0)


def test_the_newest_step_reaches_the_encoder_as_the_wheels_own_entry(conduit):
    write, tract, cursor = conduit
    write(11, fired=["a", "b"], confirmed=2)
    write(12, fired=["c"], hes=["h1"], pruned=3, sprouted=1, surprised=4)
    sock = ProtoUniBrainSocket()
    d = sock._read_river_delta()
    assert d["outcomes"] is None
    e = d["topology"]
    assert type(e).__name__ == "PyTopologyEntry", "the type the encoder takes on its Rust path (not a dict)"
    assert _step(e) == {"timestep": 12, "fired_node_ids": ["c"], "fired_hyperedge_ids": ["h1"],
                        "synapses_pruned": 3, "synapses_sprouted": 1,
                        "predictions_confirmed": 0, "predictions_surprised": 4}
    import ng_tract
    he, glob = ng_tract.extract_topology_features(e, 8)      # what the encoder does with it
    assert glob.shape[0] == 8
    assert (sock._river_reads, sock._river_entries, sock._river_passed) == (1, 2, 1)
    assert json.load(open(cursor))["offset"] == os.path.getsize(tract)


def test_the_cursor_gives_only_what_is_new_and_survives_a_new_socket(conduit):
    write, tract, cursor = conduit
    write(1, fired=["a"])
    sock = ProtoUniBrainSocket()
    assert _step(sock._read_river_delta()["topology"])["timestep"] == 1
    assert sock._read_river_delta() is None                  # nothing new: the encoder's idle path
    write(2)
    write(3, fired=["z"])
    again = ProtoUniBrainSocket()                            # a restart: the cursor is on disk
    assert _step(again._read_river_delta()["topology"])["timestep"] == 3
    assert (again._river_entries, again._river_passed) == (2, 1)
    assert again._read_river_delta() is None


def test_a_cursor_past_the_end_restarts_at_zero_and_says_so(conduit, caplog):
    write, tract, cursor = conduit
    write(5)
    json.dump({"offset": 10 ** 9, "ts": 0, "entries": 0}, open(cursor, "w"))
    sock = ProtoUniBrainSocket()
    with caplog.at_level("WARNING", logger="elmer.proto_brain"):
        assert _step(sock._read_river_delta()["topology"])["timestep"] == 5
    assert any("past the end" in r.getMessage() for r in caplog.records)


def test_a_cursor_inside_an_entry_finds_the_next_entry(conduit):
    write, tract, cursor = conduit
    write(1, fired=["a" * 40])
    first = os.path.getsize(tract)
    write(2)
    json.dump({"offset": first - 5, "ts": 0, "entries": 1}, open(cursor, "w"))   # 5 bytes before entry 2
    sock = ProtoUniBrainSocket()
    assert _step(sock._read_river_delta()["topology"])["timestep"] == 2


def test_an_entry_with_every_fired_nodes_vector_reaches_the_encoder_whole(conduit):
    # [2026-12-29 14:44] the mind's entry carries each fired node's own vector (an eighth field). Nothing of it is left
    # out on the way in: the entry object itself is handed over, and the wheel's own feature reader still takes it.
    import msgpack
    import ng_tract
    import numpy as np
    write, tract, cursor = conduit
    vecs = [np.full(768, i / 10.0, dtype="<f4").tobytes() for i in range(40)] + [None]
    raw = msgpack.packb({"timestep": 9, "fired_node_ids": ["n%d" % i for i in range(41)], "fired_hyperedge_ids": ["h"],
                         "synapses_pruned": 1, "synapses_sprouted": 2, "predictions_confirmed": 3, "predictions_surprised": 4,
                         "fired_node_embeddings": vecs}, use_bin_type=True)
    ng_tract.deposit_topology(raw, "neurograph", [tract])
    entry = ProtoUniBrainSocket()._read_river_delta()["topology"]
    assert type(entry).__name__ == "PyTopologyEntry" and bytes(entry.raw()) == raw, "the entry is handed over whole"
    assert _step(entry)["fired_node_embeddings"] == vecs and len(_step(entry)["fired_node_ids"]) == 41
    assert len(ng_tract.extract_topology_features(entry, 8)[1]) == 8


def test_a_fully_read_long_conduit_is_emptied_and_the_writer_goes_on(conduit, monkeypatch):
    write, tract, cursor = conduit
    monkeypatch.setattr(pbs, "_CONDUIT_EMPTY_BYTES", 200)
    for t in range(1, 9):
        write(t, fired=["n%d" % t] * 5)
    assert os.path.getsize(tract) > 200
    sock = ProtoUniBrainSocket()
    assert _step(sock._read_river_delta()["topology"])["timestep"] == 8
    assert os.path.getsize(tract) == 0 and json.load(open(cursor))["offset"] == 0
    assert sock._river_emptied == 1
    write(9)                                                 # the mind's writer appends at the new end
    assert _step(sock._read_river_delta()["topology"])["timestep"] == 9
    assert sock._river_entries == 9 and sock._river_passed == 7


def test_a_short_conduit_is_not_emptied(conduit):
    write, tract, cursor = conduit
    write(1)
    sock = ProtoUniBrainSocket()
    assert sock._read_river_delta() is not None
    assert os.path.getsize(tract) > 0 and sock._river_emptied == 0


def test_emptying_is_refused_when_something_was_appended_since_the_read(conduit):
    write, tract, cursor = conduit
    write(1)
    size = os.path.getsize(tract)
    ino = os.stat(tract).st_ino
    write(2)                                                 # lands between the read and the lock
    sock = ProtoUniBrainSocket()
    assert sock._empty_read_conduit(tract, cursor, size, ino) is False
    assert os.path.getsize(tract) > size, "nothing unread is ever cut"
    assert sock._empty_read_conduit(tract, cursor, os.path.getsize(tract), ino + 1) is False   # another file


def test_a_cursor_that_cannot_be_written_takes_nothing_and_says_so(conduit, caplog):
    write, tract, cursor = conduit
    write(1)
    os.makedirs(cursor)                                      # a folder where the cursor file must go
    sock = ProtoUniBrainSocket()
    with caplog.at_level("ERROR", logger="elmer.proto_brain"):
        assert sock._read_river_delta() is None
    assert any("could not be written" in r.getMessage() for r in caplog.records)
    assert sock._river_entries == 0, "not counted as taken: it is read again once the cursor can be written"


def test_river_read_failure_is_soft_and_loud(conduit, monkeypatch, caplog):
    write, tract, cursor = conduit
    write(1)
    bad = types.ModuleType("ng_tract")                       # a wheel without the reader
    monkeypatch.setitem(sys.modules, "ng_tract", bad)
    with caplog.at_level("ERROR", logger="elmer.proto_brain"):
        assert ProtoUniBrainSocket()._read_river_delta() is None
    assert any("River read failed" in r.getMessage() for r in caplog.records)


def test_the_intake_has_no_commons_bucket_and_no_embedder():
    src = open(pbs.__file__).read()
    code = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("#"))
    body = code[code.index("    def _read_river_delta(self):"):code.index("    def health(self)")]
    for word in ("bucket_recent", "get_commons", "ng_embed", "embed("):
        assert word not in body, word
    assert not hasattr(ProtoUniBrainSocket, "_river_row_vector") and not hasattr(pbs, "_RIVER_BUCKET_LIMIT")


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
