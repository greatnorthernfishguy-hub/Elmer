"""
Tests for protoUniBrain's River feed (the Commons bucket), its ET_TRACTS_DIR-scoped deposits, and the
ELMER_WORKSPACE_DIR-scoped instance files (#1075 / #1079).

# ---- Changelog ----
# [2027-01-01 22:04] DudeMan CC (Claude Opus 5.6, laptop; rework0101 wiring) -- the conduit file's reader is deleted, and its tests with it. What the body hears is in
#   tests/test_body_hears.py. What stays here: the body's own deposits and the instance paths.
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

import os
import sys
import types

import numpy as np
import pytest

from core import instance_paths
from core.proto_brain_socket import ProtoUniBrainSocket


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
