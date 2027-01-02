"""
Tests for E1 (2026-10-12): protoUniBrain's idle cycles are silence for Flow-Lenia F1.

# ---- Changelog ----
# [2027-01-02 11:00] DudeMan CC (Claude Opus 5.6, laptop; the architect: an organ has one bucket) -- the body reads no Commons: a Commons or an embedder that is touched
#   fails the test; traffic is what Elmer's own substrate gave, and nothing else.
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


@pytest.fixture(autouse=True)
def touched(monkeypatch):
    """The names asked of a Commons or an embedder while a test runs: the body asks none."""
    asked = []

    class Forbidden(types.ModuleType):
        def __getattr__(self, name):
            if not name.startswith("__"):
                asked.append("%s.%s" % (self.__name__, name))
            raise AttributeError(name)
    for name in ("commons", "ng_embed"):
        monkeypatch.setitem(sys.modules, name, Forbidden(name))
    monkeypatch.setattr(pbs, "_torch", torch)
    yield asked
    assert asked == [], "the body has one intake"


class _Brain:
    def __init__(self):
        self.rows = []

        def encoder(autonomic_state=None, own_rows=None, n_own_rows=0):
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


def test_idle_cycle_is_captured_as_silence_and_what_elmer_learned_as_traffic():
    eng = _Engine()
    s = _socket(eng)
    snap = GraphSnapshot.empty()
    s.process(snap, {})                                   # nothing learned: the encoder's idle filler
    _learned(s, 0.5)
    s.process(snap, {})
    s.process(snap, {})                                   # nothing new again
    assert s._brain.rows == [None, [0.5], None]
    assert eng.captures == [False, True, False]
    assert s._error_count == 0


def test_a_commons_with_new_rows_is_not_the_bodys_to_read(monkeypatch):
    """The architect's ruling of 2027-01-02: one bucket. Tool results and the harness's prompts lie in the Commons; the body's cycle stays idle."""
    asked = []

    def bucket_recent(**k):
        asked.append(k)
        return [("cc:experience:tool", 0.5, "recency@100.000", {"text": "a tool result"}, np.ones(768, dtype=np.float32))]
    monkeypatch.setitem(sys.modules, "commons", types.SimpleNamespace(get_commons=lambda config=None: types.SimpleNamespace(bucket_recent=bucket_recent)))
    monkeypatch.setitem(sys.modules, "ng_embed", types.SimpleNamespace(embed=lambda text: np.ones(768, dtype=np.float32)))
    eng = _Engine()
    s = _socket(eng)
    s.process(GraphSnapshot.empty(), {})
    assert asked == [] and eng.captures == [False] and s._brain.rows == [None] and s._error_count == 0


def test_nothing_of_the_second_intake_is_left():
    import ast
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(pbs.__file__)))
    for rel in ("core/proto_brain_socket.py", "scripts/proto_flow_f0_restore.py"):
        names = set()
        for n in ast.walk(ast.parse(open(os.path.join(root, rel)).read())):
            names |= {getattr(n, k, None) for k in ("id", "attr", "name", "module", "arg")}
        assert not names & {"commons", "get_commons", "bucket_recent", "Commons", "_read_river_delta", "_river_row_vector", "_river_since", "_RIVER_BUCKET_LIMIT",
                            "ng_embed", "read_commons_outcomes"}, rel


def test_engine_without_traffic_keyword_keeps_the_old_call():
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


def test_of_two_dips_before_a_cycle_the_later_stands():
    eng = _Engine()
    s = _socket(eng)
    _learned(s, 0.5)
    _learned(s, 0.75, 0.5)
    s.process(GraphSnapshot.empty(), {})
    s.process(GraphSnapshot.empty(), {})
    assert s._brain.rows == [[0.75, 0.5], None] and eng.captures == [True, False] and s._error_count == 0


def test_two_readers_never_share_an_array_with_each_other_or_with_the_writer():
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


def test_a_reader_waits_for_the_lock_of_an_exchange():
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


def test_two_reader_threads_keep_what_they_took_through_the_order_that_broke_it():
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


def test_every_array_lent_to_the_core_owns_its_data_and_is_what_encoder_rows_takes():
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
