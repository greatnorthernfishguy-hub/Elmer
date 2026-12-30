"""
Tests for E1 (2026-10-12): protoUniBrain's idle cycles are silence for Flow-Lenia F1.

# ---- Changelog ----
# [2026-12-29 22:12] DudeMan CC (laptop; brief conduit1229 addendum 15) -- the entry reaches the socket from the intake (offer_entry), the
#   file being read by core/mind_conduit.py; what is asserted is unchanged.
# [2026-12-29 13:28] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 PART B) -- the River here is the mind's conduit
#   What: the fixture writes a real step entry on tracts/neurograph/proto_unibrain.tract (was: a fake Commons row).
#   Why:  the proto reads its own mind's conduit, not the Commons. A cycle with a new entry is traffic, one without
#         is silence, as before.
# [2026-10-12] Claude Code (Opus 5.5, lane f1-idle-silence; Josh 2026-10-12 "E1 for now") — created
#   What: process() opens the engine's capture_context(traffic=...) with traffic=False when the River delivered
#         nothing this cycle (the encoder's idle filler) and traffic=True when it delivered entries; an engine
#         whose capture_context() has no traffic keyword still gets its old call (every own forward counts).
#   Why:  design 2026-10-11-proto-flow-lenia-design.md §4.4 ("With no traffic, rho relaxes toward 1 ... wake
#         silence"); drift analysis 2026-10-12 C8 / E1.
#   How:  fake `commons` / `ng_embed` modules (as test_river_feed.py), a fake brain and a recording fake engine;
#         torch only for the hidden-state tensors process() summarises. No model load.
# -------------------
"""

import contextlib
import os
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import core.proto_brain_socket as pbs  # noqa: E402
from core.base_socket import GraphSnapshot  # noqa: E402
from core.mind_conduit import MindConduitReader  # noqa: E402


@pytest.fixture
def medium(monkeypatch, tmp_path):
    """[2026-12-29] the River the proto reads is the mind's own conduit: returns add(timestep), which writes one
    step entry with the real wheel under a made-up ET_TRACTS_DIR."""
    import msgpack
    import ng_tract
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    tract = str(tmp_path / "tracts" / "neurograph" / "proto_unibrain.tract")
    os.makedirs(os.path.dirname(tract))
    monkeypatch.setattr(pbs, "_torch", torch)

    def add(timestep, sock):
        raw = msgpack.packb({"timestep": timestep, "fired_node_ids": ["n"], "fired_hyperedge_ids": [],
                             "synapses_pruned": 0, "synapses_sprouted": 0, "predictions_confirmed": 0,
                             "predictions_surprised": 0}, use_bin_type=True)
        ng_tract.deposit_topology(raw, "neurograph", [tract])
        reader = MindConduitReader()                       # what the intake does: read, acknowledge, offer the newest
        assert reader.begin()
        for frame in reader.frames():
            reader.ack(frame)
            sock.offer_entry(frame.entry)
        reader.close()

    return types.SimpleNamespace(add=add)


class _Brain:
    def __init__(self):
        self.seen = []

        def encoder(topology_delta=None, outcome_embeddings=None, autonomic_state=None):
            self.seen.append(0 if topology_delta is None else 1)
            return torch.zeros(1, 3, 8)

        def body(**kw):
            h = torch.linspace(0, 1, 24).reshape(1, 3, 8)
            return types.SimpleNamespace(last_hidden_state=h, hidden_states=(h, h))

        self.encoder = encoder
        self.transformer_body = body


class _Engine:
    flow_f1_active = True

    def __init__(self):
        self.captures = []

    @contextlib.contextmanager
    def capture_context(self, traffic=True):
        self.captures.append(traffic)
        yield

    def step(self, arousal=None):
        return {"total_delta_norm": 0.0, "time_ms": 0.0}

    def drain_flow_events(self):
        return []


class _OldEngine(_Engine):
    @contextlib.contextmanager
    def capture_context(self):              # engine.py before 2026-10-12: no traffic keyword
        self.captures.append("old")
        yield


def _socket(engine):
    s = pbs.ProtoUniBrainSocket()
    s._loaded = True
    s._brain = _Brain()
    s._lenia = engine
    s._splat_adapter = None
    s._check_adapter_pressure = lambda h: None
    s._deposit_to_river = lambda h: None
    s.save_evolved_weights = lambda: None
    s.log_weight_stats = lambda: None
    return s


def test_idle_cycle_is_captured_as_silence_and_river_cycle_as_traffic(medium):
    eng = _Engine()
    s = _socket(eng)
    snap = GraphSnapshot.empty()
    s.process(snap, {})                                   # empty River: the encoder's idle filler
    medium.add(7, s)
    s.process(snap, {})                                   # one step of the mind on the conduit
    s.process(snap, {})                                   # nothing new again
    assert s._brain.seen == [0, 1, 0]
    assert eng.captures == [False, True, False]
    assert s._error_count == 0


def test_engine_without_traffic_keyword_keeps_the_old_call(medium):
    eng = _OldEngine()
    s = _socket(eng)
    s.process(GraphSnapshot.empty(), {})
    assert eng.captures == ["old"]
    assert s._error_count == 0
