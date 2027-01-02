"""
Tests: Elmer's own substrate: what its River intake takes in, its one guarded save, and a stop that tears nothing down under a live worker.

# ---- Changelog ----
# [2027-01-02] DudeMan CC (Claude Opus 5.6, laptop; order "the bucket on the mind") -- cherry-picked from the wiring branch; what Elmer takes from the mind is in
#   tests/test_mind_bucket.py. The names of the functions are this branch's; what is asserted of the save, the load and the stop is unchanged.
# [2027-01-01 22:06] DudeMan CC (Claude Opus 5.6, laptop; rework0101 wiring) -- was tests/test_conduit_substrate.py
#   What: the tests of the conduit's FILE are gone with its reader; what is taken from the mind is in tests/test_mind_bucket.py. The save reads nothing back out of its
#         file (W7): a file that somebody else wrote is not written over; a refused load and one that left something out are said (W8).
# [2026-12-29 to 2027-01-01] DudeMan CC (laptop; brief conduit1229) -- created, and its rounds: git has them
#   How:  the real ng_tract wheel, the real vendored NGEcosystem / NG-Lite and the real rim file; a made-up HOME. The start-up updater is off
#         (ELMER_AUTO_UPDATE, tests/conftest.py). The hook object is made without __init__ (no model, no threads).
# -------------------
"""

import ast
import json
import logging
import os
import sys
import threading
import time
import types

import numpy as np
import pytest

import elmer_hook                                              # noqa: E402
from elmer_hook import ElmerHook                               # noqa: E402
from core.proto_brain_socket import ProtoUniBrainSocket        # noqa: E402
from ng_ecosystem import NGEcosystem                           # noqa: E402
from runtime.engine import ElmerEngine                         # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIM = 768


class _Forbidden(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError("the conduit's deposit path touched %s.%s" % (self.__name__, name))


def _far(seed):
    """A unit vector far from every rim entry (random direction in 768 dimensions)."""
    v = np.random.default_rng(seed).standard_normal(DIM).astype(np.float32)
    return v / np.linalg.norm(v)


def _make_instance(tmp_path, rim=None):
    """Elmer's substrate instance, constructed the way runtime/engine.py does it (module id 'elmer', the rim file)."""
    rim = ElmerEngine._load_constitutional_embeddings() if rim is None else rim
    return NGEcosystem.get_instance(
        module_id="elmer", state_path=str(tmp_path / "elmer_ng_state.json"),
        config={"peer_bridge": {"enabled": False}, "tier3_upgrade": {"enabled": False},
                "ng_lite": {"constitutional_embeddings": rim}})


class _Sockets:
    def __init__(self, sock):
        self._sock = sock

    def get_socket(self, socket_id):
        return self._sock if socket_id == "elmer:proto_unibrain" else None


def _make_hook(eco, sock):
    """An ElmerHook with its own intake state and its own pulse, without __init__ (no model load)."""
    hook = ElmerHook.__new__(ElmerHook)
    hook._shutdown_event = threading.Event()
    hook._in_conversation = False
    hook._resting_interval, hook._conversation_interval = 30.0, 10.0
    hook._tract_bridge = None
    hook._init_intake_state()
    hook._other = []
    hook._deposit_health_to_commons = lambda: hook._other.append("health")
    hook._engine = types.SimpleNamespace(_ecosystem=eco, _socket_manager=_Sockets(sock), stop=lambda save=True: None,
                                         _load_constitutional_embeddings=ElmerEngine._load_constitutional_embeddings)
    hook._look_at_the_load()                                    # as __init__ and start() do, once the engine is up
    hook._started = True
    return hook


@pytest.fixture
def rig(monkeypatch, tmp_path):
    """(socket, substrate instance on the Rust core, hook). A touched Commons fails the test."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    monkeypatch.setenv("NG_LITE_RUST_CORE", "1")
    import ng_tract                                             # it exposes the core by that switch as it stood at its first import
    monkeypatch.setattr(ng_tract, "NGLiteCore", ng_tract._NGLiteCore, raising=False)
    monkeypatch.setitem(sys.modules, "commons", _Forbidden("commons"))
    os.makedirs(tmp_path / "home")
    NGEcosystem.reset_instance("elmer")
    eco = _make_instance(tmp_path)
    sock = ProtoUniBrainSocket()
    assert type(eco._ng._core).__name__ == "NGLiteCore", "the Rust core, as on the laptop"
    yield sock, eco, _make_hook(eco, sock)
    NGEcosystem.reset_instance("elmer")


def _rim():
    return ElmerEngine._load_constitutional_embeddings()


def _rim_vec(i=0):
    return np.asarray(_rim()[i]["embedding"], dtype=np.float32)


def _synapses(eco):
    return sorted((s.source_id, s.target_id, round(float(s.weight), 9), s.activation_count) for s in eco._ng.list_synapses())


def test_a_target_the_event_carries_is_kept(rig):
    _sock, eco, hook = rig
    assert hook._on_river_events([{"embedding": _far(1), "target_id": "x:y", "success": False}, {"embedding": _far(2)}]) == []
    assert sorted(x.target_id for x in eco._ng.list_synapses()) == ["river:event", "x:y"]


def test_an_empty_answer_of_the_ecosystem_is_no_deposit(rig, monkeypatch, caplog):
    """{} is what record_outcome() answers when it holds no NG-Lite: the event was not taken in."""
    _sock, eco, hook = rig
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: {})
    event = {"embedding": _far(1)}
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook._on_river_events([event]) == [event]
    st = hook._mind_status()
    assert st["embeddings_deposited"] == 0 and st["events_not_taken_in"] == 1 and "the ecosystem holds no substrate" in caplog.text


# ---------------------------------------------------------------- Elmer's own save

def _learn(eco, n, at=0):
    for i in range(at, at + n):
        eco.record_outcome(embedding=_far(i), target_id="a text turn", success=True)


def _on_disk(tmp_path):
    """How many outcomes and nodes the state file on disk holds, read by a fresh NG-Lite."""
    from ng_lite import NGLite
    ng = NGLite(module_id="elmer", config={"constitutional_embeddings": _rim()})
    assert ng.load(str(tmp_path / "elmer_ng_state.json"))
    st = ng.get_stats()
    return st["total_outcomes"], st["node_count"]


def test_after_a_pulse_the_state_file_holds_what_was_learned_from_any_source(rig, tmp_path):
    _sock, eco, hook = rig
    hook._pulse_cycle()
    assert not (tmp_path / "elmer_ng_state.msgpack").exists(), "nothing learned, no save"
    _learn(eco, 6)
    hook._pulse_cycle()
    assert _on_disk(tmp_path) == (6, 28)
    st = hook._mind_status()
    assert (st["substrate_saves"], st["substrate_save_failures"], st["outcomes_since_the_last_save"]) == (1, 0, 0)
    assert 0 <= st["last_verified_save_s_ago"] < 60 and st["substrate_save_ms_max"] > 0
    _learn(eco, 1, at=90)
    assert hook._mind_status()["outcomes_since_the_last_save"] == 1
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 7


def test_nothing_new_no_save_and_the_saved_file_is_never_opened(rig, monkeypatch):
    import builtins
    _sock, eco, hook = rig
    saves, real, opened, real_open = [], eco._ng.save, [], builtins.open
    monkeypatch.setattr(eco._ng, "save", lambda p: (saves.append(1), real(p)))
    monkeypatch.setattr(builtins, "open", lambda f, *a, **k: (opened.append(str(f)), real_open(f, *a, **k))[1])
    _learn(eco, 1)
    for _ in range(5):
        hook._pulse_cycle()
    eco.record_outcome(embedding=_rim_vec(0), target_id="t", success=True)        # a rim hit teaches nothing
    hook._pulse_cycle()
    assert len(saves) == 1 and not [f for f in opened if "elmer_ng_state" in f]


def test_a_failed_save_is_said_and_made_again(rig, monkeypatch, tmp_path, caplog):
    _sock, eco, hook = rig
    _learn(eco, 1)
    hook._pulse_cycle()
    real = eco._ng.save

    def fails(_p):
        raise OSError("disk full")                              # the vendored NGEcosystem.save() swallows it
    monkeypatch.setattr(eco._ng, "save", fails)
    _learn(eco, 2, at=5)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    st = hook._mind_status()
    assert (st["substrate_saves"], st["substrate_save_failures"], st["outcomes_since_the_last_save"]) == (1, 2, 2)
    assert "was NOT saved to %s (OSError: disk full)" % (tmp_path / "elmer_ng_state.msgpack") in caplog.text
    monkeypatch.setattr(eco._ng, "save", real)
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 3 and hook._mind_status()["outcomes_since_the_last_save"] == 0


@pytest.mark.parametrize("by", ["the pulse", "the stop"])
def test_a_file_that_somebody_else_wrote_is_not_written_over(rig, tmp_path, caplog, by):
    _sock, eco, hook = rig
    path = tmp_path / "elmer_ng_state.msgpack"
    _learn(eco, 2)
    hook._pulse_cycle()
    path.write_bytes(b"another mind's")
    _learn(eco, 1, at=7)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        if by == "the pulse":
            assert hook._save_own_substrate() is False
        else:
            hook._engine = _engine(eco)
            assert hook.stop() is False and hook._engine.did == ["switcher", "unload"]
    assert path.read_bytes() == b"another mind's" and "not the one this process loaded or wrote last: not written over" in caplog.text


def test_a_saved_state_that_is_refused_is_said_with_its_file_and_never_written_over(rig, tmp_path, caplog):
    """The vendored load() raises; its ecosystem then holds no substrate at all: nothing is learned, nothing saved."""
    path = tmp_path / "elmer_ng_state.msgpack"
    path.write_bytes(b"\xc1 not a state")
    NGEcosystem.reset_instance("elmer")
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        eco = _make_instance(tmp_path)
        hook = _make_hook(eco, None)
        said = [r.getMessage() for r in caplog.records if str(path) in r.getMessage() and "learns NOTHING in this run" in r.getMessage()]
        hook._pulse_cycle(), hook._pulse_cycle()
        hook._engine = _engine(eco)
        hook.stop()
    assert len(said) == 1 and eco._ng is None and path.read_bytes() == b"\xc1 not a state"
    assert sorted(x.name for x in tmp_path.glob("elmer_ng_state*")) == [path.name]


def test_a_load_that_left_something_out_is_said_and_the_file_is_kept_before_the_first_save(rig, tmp_path, caplog):
    import msgpack
    _sock, eco, hook = rig
    path = tmp_path / "elmer_ng_state.msgpack"
    _learn(eco, 3)
    hook._pulse_cycle()
    state = msgpack.unpackb(path.read_bytes(), raw=False, strict_map_key=False)          # one damaged ordinary node
    key = next(k for k, n in state["nodes"].items() if not n.get("constitutional"))
    vec = state["nodes"][key]["embedding"]
    state["nodes"][key]["embedding"] = [float("nan")] * len(vec) if isinstance(vec, list) else np.full(DIM, np.nan, np.float32).tobytes()
    path.write_bytes(msgpack.packb(state, use_bin_type=True))
    damaged = path.read_bytes()
    NGEcosystem.reset_instance("elmer")
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        eco = _make_instance(tmp_path)
        hook = _make_hook(eco, None)
        assert eco._ng is not None, caplog.text
        hook._pulse_cycle()
        assert path.read_bytes() == damaged, "nothing learned, nothing written"
        _learn(eco, 1, at=40)
        hook._pulse_cycle(), _learn(eco, 1, at=41), hook._pulse_cycle()
    said = [r.getMessage() for r in caplog.records if "not as it was saved" in r.getMessage()]
    assert len(said) == 1 and "nodes_left_out 1" in said[0] and "links_left_out 1" in said[0]
    kept = list(tmp_path.glob("elmer_ng_state.msgpack.as-loaded-*"))
    assert len(kept) == 1 and kept[0].read_bytes() == damaged and path.read_bytes() != damaged


def test_a_clean_load_says_nothing(rig, tmp_path, caplog):
    _sock, eco, hook = rig
    _learn(eco, 3)
    hook._pulse_cycle()
    NGEcosystem.reset_instance("elmer")
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        again = _make_hook(_make_instance(tmp_path), None)
        again._pulse_cycle()
    assert caplog.text == "" and again._load_left_out == {} and again._mind_status()["substrate_saves"] == 0


def test_what_a_text_turn_taught_before_the_first_pulse_is_saved_by_it(rig, tmp_path):
    """Review 2 V1: the first pulse took the count it found for the count that was loaded."""
    _sock, eco, hook = rig
    eco.record_outcome(embedding=_far(1), target_id="a text turn", success=True)
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 1


# ---------------------------------------------------------------- the stop: nothing is torn down under a live worker

def _engine(eco, drain=None, monitor_ends=True):
    """Elmer's real engine's stop(), on made-up workers and sockets."""
    e = ElmerEngine.__new__(ElmerEngine)
    e._started, e._starting, e._ecosystem = True, False, eco
    e.did = []
    e._brain_drain_running, e._brain_drain_thread, e._brain_drain_wake = drain is not None, drain, threading.Event()
    e._brain_switcher = types.SimpleNamespace(stop=lambda: (e.did.append("switcher"), monitor_ends)[1])
    e._socket_manager = types.SimpleNamespace(unload_all=lambda: e.did.append("unload"), get_socket=lambda _i: None)
    e._load_constitutional_embeddings = ElmerEngine._load_constitutional_embeddings
    return e


def test_a_stop_with_every_worker_ended_saves_unloads_and_says_true(rig, tmp_path):
    _sock, eco, hook = rig
    _learn(eco, 2)
    hook._engine = _engine(eco)
    assert hook.stop() is True and hook._engine.did == ["switcher", "unload"] and _on_disk(tmp_path)[0] == 2


def test_the_stop_says_what_a_quiet_minute_held_back(rig, monkeypatch, caplog):
    _sock, eco, hook = rig
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: 1 / 0)
    hook._on_river_events([{"embedding": _far(1)}, {"embedding": _far(2)}])
    hook._engine = _engine(eco)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook.stop()
    assert '"absorb"; 1 more of this kind since the last line' in caplog.text


def test_a_pulse_that_will_not_end_nothing_is_saved_and_nothing_torn_down(rig, monkeypatch, caplog, tmp_path):
    _sock, eco, hook = rig
    monkeypatch.setattr(elmer_hook, "_STOP_WAIT_S", 0.3)
    go = threading.Event()
    hook._pulse_thread = threading.Thread(target=lambda: go.wait(30), name="elmer-pulse", daemon=True)
    hook._pulse_thread.start()
    eco.record_outcome(embedding=_far(1), target_id="t", success=True)
    hook._engine = _engine(eco)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook.stop() is False
    go.set()
    assert hook._engine.did == [] and not (tmp_path / "elmer_ng_state.msgpack").exists() and hook._engine._started
    assert "nothing is saved and nothing torn down" in caplog.text and "the last good save of its substrate: none in this process" in caplog.text


@pytest.mark.parametrize("who", ["the brain load", "the body's drain", "the switcher's monitor"])
def test_a_worker_of_the_body_that_will_not_end_the_substrate_is_saved_and_the_body_left(rig, monkeypatch, caplog, tmp_path, who):
    _sock, eco, hook = rig
    monkeypatch.setattr(elmer_hook, "_STOP_WAIT_S", 0.3)
    go = threading.Event()
    stuck = threading.Thread(target=lambda: go.wait(60), name="stuck", daemon=True)
    stuck.start()
    if who == "the brain load":
        hook._brains_thread = stuck
    hook._engine = _engine(eco, drain=stuck if who == "the body's drain" else None, monitor_ends=who != "the switcher's monitor")
    eco.record_outcome(embedding=_far(1), target_id="t", success=True)
    with caplog.at_level(logging.ERROR):
        assert hook.stop() is False
    go.set()
    assert "unload" not in hook._engine.did and _on_disk(tmp_path)[0] == 1, "saving is not tearing down"
    assert "not unloaded under it" in caplog.text or "no unload, no weights written" in caplog.text


def test_while_the_tonic_uses_the_body_the_stop_saves_and_leaves_it(rig, tmp_path, caplog):
    _sock, eco, hook = rig
    eco.record_outcome(embedding=_far(1), target_id="t", success=True)
    hook._engine = _engine(eco)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook.stop(tear_down=False) is False
    assert hook._engine.did == [] and _on_disk(tmp_path)[0] == 1 and "its host does not know the Tonic to be done with the body" in caplog.text


def test_stopped_is_said_only_when_the_engine_said_so(rig, monkeypatch, caplog):
    _sock, eco, hook = rig
    hook._engine = _engine(eco, monitor_ends=False)
    with caplog.at_level(logging.INFO, logger=elmer_hook.logger.name):
        assert hook.stop() is False
    assert "ElmerHook stopped" not in caplog.text and "ElmerHook: NOT stopped" in caplog.text


def test_the_bodys_drain_ends_at_once_from_its_pause(monkeypatch):
    import runtime.engine as re_
    e = ElmerEngine.__new__(ElmerEngine)
    e._brain_drain_running, e._brain_drain_thread, e._brain_buffer_lock = False, None, threading.Lock()
    e._brain_latest_snapshot = e._brain_latest_context = None
    ran = threading.Event()
    e._process_brain_sockets_kissed = lambda *a: ran.set()
    monkeypatch.setattr(re_, "_commons_arousal", lambda: {})
    e._start_brain_drain()
    assert ran.wait(5)
    time.sleep(0.05)
    t0 = time.monotonic()
    assert e._stop_brain_drain() is True and time.monotonic() - t0 < 1.0, "it was asleep for a minute"


def test_the_switchers_monitor_ends_at_once_and_a_live_one_is_not_unloaded_under():
    from core.brain_switcher import BrainSwitcher
    b = BrainSwitcher.__new__(BrainSwitcher)
    b._stopping, b._running, b._thresholds, done = threading.Event(), True, types.SimpleNamespace(check_interval=60.0), []
    b._evaluate_and_switch, b._deactivate_current = lambda: None, lambda: done.append(1)
    b._monitor_thread = threading.Thread(target=b._monitor_loop, daemon=True)
    b._monitor_thread.start()
    time.sleep(0.05)
    t0 = time.monotonic()
    assert b.stop() is True and time.monotonic() - t0 < 1.0 and done == [1]
    b._monitor_thread = types.SimpleNamespace(join=lambda timeout: None, is_alive=lambda: True)
    assert b.stop() is False and done == [1]


def test_the_delayed_brain_load_looks_at_the_stop_after_its_wait():
    src = open(os.path.join(ROOT, "elmer_hook.py")).read()
    body = src[src.index("def _delayed_brain_load():"):src.index("self._engine.load_brains()")]
    assert "if self._shutdown_event.wait(60):" in body and "time.sleep(60)" not in src


def test_a_pulse_that_raises_is_an_error_with_a_count(rig, caplog):
    _sock, eco, hook = rig

    def boom():
        hook._shutdown_event.set()
        raise RuntimeError("no")
    hook._pulse_cycle = boom
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_loop()
    assert hook._pulse_errors == 1 and "a pulse cycle failed (RuntimeError: no)" in caplog.text


# ---------------------------------------------------------------- one call site, one instance, Elmer's own clock

def _tree(rel):
    with open(os.path.join(ROOT, rel)) as f:
        return ast.parse(f.read())


def _calls_of(tree, attr):
    """(enclosing function name, call node) for every call of `.attr(...)` or `attr(...)`."""
    out = []
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None)
                    if name == attr:
                        out.append((fn.name, node))
    return out


def _own_sources():
    skip = {"tests", ".git", "__pycache__", "surgery", "scripts"}
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in skip]
        for f in files:
            if f.endswith(".py"):
                yield os.path.relpath(os.path.join(base, f), ROOT)


def test_the_save_is_a_task_of_its_own():
    tree = _tree("elmer_hook.py")
    assert sorted(fn for fn, _ in _calls_of(tree, "_save_own_substrate")) == ["_pulse_cycle", "_stop", "_stop"]


def test_nothing_under_a_text_turn_dips_into_the_mind():
    for rel, names in (("elmer_hook.py", ("_module_on_message", "_process_message", "on_message", "_enrich_context")),
                       ("runtime/engine.py", ("process_text",))):
        for fn in ast.walk(_tree(rel)):
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                text = ast.dump(fn)
                for word in ("_dip_into_the_mind", "_on_river_events", "dip", "_pulse_cycle"):
                    assert word not in text, "%s reaches %s" % (fn.name, word)


def test_the_socket_deposits_nothing_and_makes_no_instance():
    tree = _tree("core/proto_brain_socket.py")
    for word in ("record_outcome", "dual_record_outcome", "get_instance", "NGLite", "NGEcosystem"):
        assert not _calls_of(tree, word), "core/proto_brain_socket.py calls %s" % word
    hook_tree = _tree("elmer_hook.py")
    assert not _calls_of(hook_tree, "NGLite") and not _calls_of(hook_tree, "NGEcosystem")
    made = []
    for rel in _own_sources():
        if rel in ("ng_ecosystem.py", "ng_lite.py", "openclaw_adapter.py", "ng_tract_bridge.py", "ng_autonomic.py",
                   "ng_embed.py", "ng_updater.py", "ng_salience_gate.py"):
            continue                                                       # vendored: not Elmer's own code
        for fn, call in _calls_of(_tree(rel), "get_instance"):
            f = call.func
            if isinstance(f, ast.Attribute) and getattr(f.value, "id", None) == "NGEcosystem":
                made.append((rel, fn))
    assert made == [("runtime/engine.py", "_start")], "ONE substrate instance is made: %r" % (made,)


def test_no_violation_deposit_on_the_river_intake():
    for fn in ast.walk(_tree("elmer_hook.py")):
        if isinstance(fn, ast.FunctionDef) and fn.name in ("_on_river_events", "_dip_into_the_mind", "_rows_for_the_body"):
            called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                      for n in ast.walk(fn) if isinstance(n, ast.Call)}
            bad = [c for c in called if c.startswith(("deposit", "write_state", "_deposit", "get_commons"))]
            assert not bad, "%s calls %r" % (fn.name, bad)

