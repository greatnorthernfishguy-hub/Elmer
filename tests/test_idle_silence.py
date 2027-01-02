"""
Tests for E1 (2026-10-12): protoUniBrain's idle cycles are silence for Flow-Lenia F1.

# ---- Changelog ----
# [2027-01-02 03:55] DudeMan CC (Claude Opus 5.6, laptop; outside review 8, high 2) -- two readers of Elmer's rows
# [2027-01-02 02:52] DudeMan CC (Claude Opus 5.6, laptop) -- each array lent to Elmer's core owns its data (the final wheel takes no view)
# [2027-01-02] DudeMan CC (Claude Opus 5.6, laptop; order "the bucket on the mind") -- Elmer's own nodes are traffic too, once after each dip that taught it
#   something; with what the Commons brought they go in ONE forward. What was asserted is unchanged.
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
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import core.proto_brain_socket as pbs  # noqa: E402
from core.base_socket import GraphSnapshot  # noqa: E402
from tests.test_river_feed import _FakeCommons  # noqa: E402


@pytest.fixture
def medium(monkeypatch):
    m = _FakeCommons()
    commons_mod = types.ModuleType("commons")
    commons_mod.get_commons = lambda config=None: m
    monkeypatch.setitem(sys.modules, "commons", commons_mod)
    embed_mod = types.ModuleType("ng_embed")
    embed_mod.embed = lambda text: np.ones(768, dtype=np.float32)
    monkeypatch.setitem(sys.modules, "ng_embed", embed_mod)
    monkeypatch.setattr(pbs, "_torch", torch)
    return m


class _Brain:
    def __init__(self):
        self.seen = []

        self.rows = []

        def encoder(outcome_embeddings=None, autonomic_state=None, own_rows=None, n_own_rows=0):
            self.seen.append(0 if outcome_embeddings is None else len(outcome_embeddings))
            self.rows.append(None if own_rows is None else (own_rows[1:1 + n_own_rows, 4].tolist()))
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
    medium.add("cc:experience:a", 100.0, {"text": "a real turn"}, None)
    s.process(snap, {})                                   # one River entry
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


def _learned(sock, *often):
    """What the hook does after a dip that taught something: the core writes its nodes into the socket's own array."""
    a = sock.rows_to_fill()
    a[:] = 0
    a[1:1 + len(often), 4] = often
    sock.rows_filled(len(often))


def test_elmers_own_nodes_are_traffic_once_and_go_in_one_forward_with_the_commons(medium):
    eng = _Engine()
    s = _socket(eng)
    snap = GraphSnapshot.empty()
    s.process(snap, {})                                   # neither
    _learned(s, 0.5, 0.25)
    s.process(snap, {})                                   # only what Elmer learned
    s.process(snap, {})                                   # nothing learned since: silence
    _learned(s, 0.5)
    _learned(s, 0.75, 0.5)                                # two dips before the next cycle: the later one stands
    medium.add("cc:experience:tool", 100.0, {"text": "a tool result"}, None)
    s.process(snap, {})                                   # both, in one forward
    assert s._brain.seen == [0, 0, 0, 1] and s._brain.rows == [None, [0.5, 0.25], None, [0.75, 0.5]]
    assert eng.captures == [False, True, False, True] and s._error_count == 0


def test_two_readers_never_share_an_array_with_each_other_or_with_the_writer(medium):
    """Review 8, high 2: a text turn and the drain both read. In the order that broke it: A takes, a dip, B takes, two more dips; A still reads."""
    s = _socket(_Engine())
    _learned(s, 0.5)
    a, n = s._take_own_rows()
    assert s._take_own_rows() is None, "one of them gets it, the other the idle cycle"
    _learned(s, 0.25)
    b, _ = s._take_own_rows()
    _learned(s, 0.75), _learned(s, 0.9)
    assert n == 1 and a[1, 4] == 0.5 and b[1, 4] == 0.25
    for x in (a, b):
        assert not any(np.shares_memory(x, y) for y in (s._rows_fill, s._rows_ready)) and x.flags.owndata
    assert not np.shares_memory(a, b)


def test_a_reader_waits_for_the_lock_of_an_exchange(medium):
    import threading
    s, got = _socket(_Engine()), []
    _learned(s, 0.5)
    reader = threading.Thread(target=lambda: got.append(s._take_own_rows()), daemon=True)
    with s._rows_lock:                                    # an exchange is going on
        reader.start()
        reader.join(0.2)
        assert got == [], "nothing is copied meanwhile"
    reader.join(10)
    assert got[0][1] == 1


def test_two_reader_threads_keep_what_they_took_through_the_order_that_broke_it(medium):
    """Coordinated, not hoped for: in every round A takes, the writer writes, B takes, the writer writes twice and begins a third; then both look at what they hold."""
    import threading
    s, rounds, bad, seen = _socket(_Engine()), 200, [], []
    at = threading.Barrier(3, timeout=30)

    def write(value, rows=slice(1, None)):
        s.rows_to_fill()[rows, 4] = value
        if rows == slice(1, None):
            s.rows_filled(64)

    def reader(me):
        for r in range(rounds):
            held = None
            for turn in ("A", "B"):
                at.wait()                                 # the writer has written
                if me == turn:
                    held = s._take_own_rows()[0]
                at.wait()                                 # this one has taken
            at.wait()                                     # two more writes, and half of a third
            want = r * 10 + (1 if me == "A" else 2)
            (seen if (held[1:, 4] == want).all() else bad).append((me, r, held[1, 4], held[64, 4]))
            at.wait()

    def guarded(me):
        try:
            reader(me)
        except BaseException as exc:  # noqa: BLE001 -- a reader that dies must not leave the others waiting
            bad.append((me, repr(exc)))
            at.abort()
    threads = [threading.Thread(target=guarded, args=(me,), daemon=True) for me in "AB"]
    for t in threads:
        t.start()
    try:
        for r in range(rounds):
            for k in (1, 2):
                write(r * 10 + k)
                at.wait(), at.wait()
            write(r * 10 + 3), write(r * 10 + 4)
            write(r * 10 + 5, slice(1, 33))
            at.wait(), at.wait()
    except threading.BrokenBarrierError:
        pass
    for t in threads:
        t.join(30)
    assert bad == [] and len(seen) == 2 * rounds


def test_every_array_lent_to_the_core_owns_its_data_and_is_what_encoder_rows_takes(medium):
    """The wheel refuses a view, a read-only array, another type or order with a ValueError: both are lent in turn."""
    import ng_tract
    core = ng_tract._NGLiteCore("body", {"receptor_layer_enabled": False})
    s, seen = _socket(_Engine()), set()
    for _ in range(4):
        a = s.rows_to_fill()
        assert a.flags.owndata and a.flags.c_contiguous and a.flags.writeable and a.dtype == np.float32 and a.base is None
        s.rows_filled(core.encoder_rows(a))
        s._take_own_rows()
        seen.add(id(a))
    assert len(seen) == 2
    with pytest.raises(ValueError):
        core.encoder_rows(s.rows_to_fill()[:])
