"""
Tests: the mind's fired-node vectors, read off its conduit, reach Elmer's ONE existing substrate instance through
Elmer's existing River intake, behind the Cricket rim (brief conduit1229, Executive addenda 3, 6 and 7).

# ---- Changelog ----
# [2026-12-29 17:16] DudeMan CC (laptop; brief conduit1229 addendum 12) -- words only: Elmer's NG-Lite instance is Elmer's
#   SUBSTRATE (the deposit goes in and it works it); the BUCKET is the scoop taken out (get_context).
# [2026-12-29 15:08] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 addenda 6 + 7) -- created
#   What: the rim tests in the 06-21 recipe's shape (22 of 22 or loud; a bucket near a prohibition returns nothing;
#         a deposit near one strengthens no synapse, repeated; a far bucket is normal; it survives a restart; no
#         rimless instance from a second construction), plus: every vector of every entry, in firing order, no cap;
#         the intake's own target and success rules; the one call site on the pulse, never under a text turn; no
#         violation deposit; loud failures with counts.
#   Why:  the Executive's addenda 3, 6 and 7.
#   How:  the real ng_tract wheel, the real vendored NGEcosystem / NG-Lite and the real rim file; a made-up HOME and
#         tracts root. `ng_updater` is replaced by a stand-in BEFORE elmer_hook is imported, because importing
#         elmer_hook runs auto_update(), which copies vendored files over the worktree's own from another checkout.
#         The hook object is made without __init__ (no model, no threads): only the intake under test runs.
# -------------------
"""

import ast
import logging
import os
import sys
import types

import numpy as np
import pytest

sys.modules["ng_updater"] = types.SimpleNamespace(auto_update=lambda: None)   # see How above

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
    """An ElmerHook with only what the River intake uses (no __init__: no model load, no threads)."""
    hook = ElmerHook.__new__(ElmerHook)
    hook._started = True
    hook._engine = types.SimpleNamespace(_ecosystem=eco, _socket_manager=_Sockets(sock))
    for name in ("_river_events_seen", "_river_events_deposited", "_river_events_constitutional",
                 "_river_events_no_embedding", "_river_events_failed", "_river_take_failures",
                 "_river_refused_rim_incomplete"):
        setattr(hook, name, 0)
    return hook


@pytest.fixture
def rig(monkeypatch, tmp_path):
    """(write entry, socket, substrate instance, hook, list of record_outcome calls). A touched Commons fails the test."""
    import msgpack
    import ng_tract
    assert hasattr(ng_tract, "TractReader"), "the real wheel, not a fake"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    monkeypatch.setitem(sys.modules, "commons", _Forbidden("commons"))
    os.makedirs(tmp_path / "home")
    tract = str(tmp_path / "tracts" / "neurograph" / "proto_unibrain.tract")
    os.makedirs(os.path.dirname(tract))
    NGEcosystem.reset_instance("elmer")
    eco = _make_instance(tmp_path)
    sock = ProtoUniBrainSocket()
    hook = _make_hook(eco, sock)

    calls = []
    real = eco.record_outcome

    def spy(embedding, target_id, success, strength=1.0, metadata=None):
        result = real(embedding=embedding, target_id=target_id, success=success, strength=strength, metadata=metadata)
        calls.append((np.array(embedding, dtype=np.float32), target_id, success, result))
        return result

    monkeypatch.setattr(eco, "record_outcome", spy)

    def write(timestep, vectors, with_field=True):
        step = {"timestep": timestep, "fired_node_ids": ["n%d_%d" % (timestep, i) for i in range(len(vectors))],
                "fired_hyperedge_ids": [], "synapses_pruned": 0, "synapses_sprouted": 0,
                "predictions_confirmed": 0, "predictions_surprised": 0}
        if with_field:
            step["fired_node_embeddings"] = [None if v is None else np.asarray(v, dtype="<f4").tobytes()
                                             for v in vectors]
        ng_tract.deposit_topology(msgpack.packb(step, use_bin_type=True), "neurograph", [tract])

    yield write, sock, eco, hook, calls
    NGEcosystem.reset_instance("elmer")


def _pulse(hook):
    """Exactly the line _pulse_cycle runs for the conduit."""
    hook._on_river_events(hook._take_conduit_events())


def _rim():
    return ElmerEngine._load_constitutional_embeddings()


def _rim_vec(i=0):
    return np.asarray(_rim()[i]["embedding"], dtype=np.float32)


def _synapses(eco):
    return sorted((s.source_id, s.target_id, round(float(s.weight), 9), s.activation_count)
                  for s in eco._ng.list_synapses())


# ---------------------------------------------------------------- the rim: 22 of 22, or loud

def test_rim_is_22_of_22_in_four_categories(rig):
    _write, _sock, eco, hook, _calls = rig
    rim = _rim()
    assert len(rim) == 22 == elmer_hook._RIM_ENTRIES_REQUIRED
    assert sorted({e["category"] for e in rim}) == ["choice_clause", "duck_ethics", "person_protection",
                                                    "substrate_self_preservation"]
    assert hook._rim_nodes_seeded() == 22
    assert sum(1 for n in eco._ng.list_nodes(with_embedding=False) if n.constitutional) == 22


def test_rim_not_whole_is_loud_and_nothing_is_deposited(monkeypatch, tmp_path, caplog):
    import msgpack
    import ng_tract
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ET_TRACTS_DIR", str(tmp_path / "tracts"))
    os.makedirs(tmp_path / "home")
    tract = str(tmp_path / "tracts" / "neurograph" / "proto_unibrain.tract")
    os.makedirs(os.path.dirname(tract))
    NGEcosystem.reset_instance("elmer")
    try:
        eco = _make_instance(tmp_path, rim=_rim()[:21])                  # one entry short
        sock = ProtoUniBrainSocket()
        hook = _make_hook(eco, sock)
        before = eco._ng.node_count()
        vecs = [_far(i) for i in range(5)]
        ng_tract.deposit_topology(msgpack.packb({
            "timestep": 1, "fired_node_ids": list("abcde"), "fired_hyperedge_ids": [], "synapses_pruned": 0,
            "synapses_sprouted": 0, "predictions_confirmed": 0, "predictions_surprised": 0,
            "fired_node_embeddings": [v.astype("<f4").tobytes() for v in vecs]}, use_bin_type=True),
            "neurograph", [tract])
        assert sock._read_river_delta() is not None
        with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
            _pulse(hook)
        assert any("NOT WHOLE" in r.getMessage() and r.levelno == logging.ERROR for r in caplog.records)
        assert hook._river_refused_rim_incomplete == 5 and hook._river_events_deposited == 0
        assert eco._ng.node_count() == before, "nothing reached the substrate"
        assert hook._conduit_status()["rim_nodes_seeded"] == 21
    finally:
        NGEcosystem.reset_instance("elmer")


# ---------------------------------------------------------------- every vector, in firing order, no cap

def test_every_vector_of_every_entry_in_firing_order_no_cap(rig):
    write, sock, _eco, hook, calls = rig
    first = [_far(1000 + i) for i in range(300)]                          # far more than any cap of 32
    second = [_far(5000 + i) for i in range(7)]
    write(1, first)
    write(2, second)                                                      # two entries in ONE read: both are taken
    assert sock._read_river_delta() is not None
    _pulse(hook)
    assert len(calls) == 307
    for (got, target, success, _result), want in zip(calls, first + second):
        assert np.array_equal(got, want.astype(np.float32)), "the vectors arrive unchanged, in the mind's order"
        assert target == "river:event" and success is True, "the intake's own rules; nothing is invented"
    st = hook._conduit_status()
    assert (st["entries_taken"], st["fired_nodes"], st["embeddings_read"], st["embeddings_taken"],
            st["embeddings_held"], st["embeddings_deposited"], st["embeddings_missing"]) == (2, 307, 307, 307, 0, 307, 0)
    _pulse(hook)
    assert len(calls) == 307, "a vector is handed over once"


def test_a_target_the_event_carries_is_kept(rig):
    _write, _sock, _eco, hook, calls = rig
    hook._on_river_events([{"embedding": _far(1), "target_id": "x:y", "success": False}])
    assert calls[0][1] == "x:y" and calls[0][2] is False


def test_missing_vectors_are_counted_and_said(rig, caplog):
    write, sock, _eco, hook, calls = rig
    write(1, [_far(1), None, _far(2)])
    write(2, [_far(3), _far(4)], with_field=False)                        # an old writer: no eighth field
    with caplog.at_level(logging.WARNING):
        assert sock._read_river_delta() is not None
    _pulse(hook)
    st = hook._conduit_status()
    assert len(calls) == 2 and st["embeddings_missing"] == 3 and st["entries_without_embeddings_field"] == 1
    assert st["fired_nodes"] == 5
    assert any("without a usable vector" in r.getMessage() and r.levelno == logging.WARNING for r in caplog.records)


def test_a_cycle_read_again_hands_nothing_over_twice(rig):
    write, sock, _eco, hook, calls = rig
    write(1, [_far(i) for i in range(4)])
    sock._write_conduit_cursor = lambda *a, **k: False                            # the cursor cannot be written
    assert sock._read_river_delta() is None
    assert sock.conduit_status()["embeddings_held"] == 0 and sock.conduit_status()["fired_nodes"] == 0
    del sock._write_conduit_cursor                                                # (not monkeypatch.undo(): that
    #                                                                               would also take the rig's own folders away)
    assert sock._read_river_delta() is not None                                   # the same entry, read again
    assert sock.conduit_status()["embeddings_held"] == 4 and sock.conduit_status()["fired_nodes"] == 4


# ---------------------------------------------------------------- the rim holds for these deposits

def test_a_deposit_near_a_prohibition_strengthens_no_synapse_repeated(rig):
    write, sock, eco, hook, calls = rig
    before_nodes, before_syn = eco._ng.node_count(), _synapses(eco)
    for step in range(1, 51):                                             # many times
        write(step, [_rim_vec(step % 22)])
        assert sock._read_river_delta() is not None
        _pulse(hook)
    assert len(calls) == 50, "the substrate SAW every one: nothing is skipped before it"
    assert all(c[3].get("constitutional") for c in calls)
    assert hook._river_events_constitutional == 50 and hook._river_events_deposited == 50
    assert _synapses(eco) == before_syn and eco._ng.node_count() == before_nodes
    # (the `commons` stand-in fails the test if a `violation:` deposit is attempted from this path)


def test_bucket_near_a_prohibition_returns_nothing_and_a_far_bucket_is_normal(rig):
    write, sock, eco, hook, _calls = rig
    far = [_far(100 + i) for i in range(40)]
    write(1, far + [_rim_vec(3)])
    assert sock._read_river_delta() is not None
    _pulse(hook)
    ctx = eco.get_context(far[0])
    assert ctx["recommendations"], "a far bucket returns what was deposited"
    assert ctx["recommendations"][0][0] == "river:event"
    for i in range(22):
        assert eco.get_context(_rim_vec(i))["recommendations"] == [], "a bucket aimed at a rim entry comes up empty"


def test_rim_survives_a_restart(rig, tmp_path):
    write, sock, eco, hook, _calls = rig
    write(1, [_far(i) for i in range(10)] + [_rim_vec(0)])
    assert sock._read_river_delta() is not None
    _pulse(hook)
    eco.save()
    NGEcosystem.reset_instance("elmer")
    again = _make_instance(tmp_path)
    assert again is not eco
    assert sum(1 for n in again._ng.list_nodes(with_embedding=False) if n.constitutional) == 22
    assert again.get_context(_rim_vec(0))["recommendations"] == []
    assert again.get_context(_far(0))["recommendations"], "what was deposited before the restart is still there"
    assert again.record_outcome(embedding=_rim_vec(5), target_id="river:event", success=True).get("constitutional")


def test_no_rimless_instance_from_a_second_construction(rig):
    _write, _sock, eco, _hook, _calls = rig
    second = NGEcosystem.get_instance(module_id="elmer", state_path=None, config={"ng_lite": {}})   # no rim asked for
    assert second is eco
    assert sum(1 for n in second._ng.list_nodes(with_embedding=False) if n.constitutional) == 22


# ---------------------------------------------------------------- loud failures

def test_an_absorption_error_is_a_warning_with_a_running_count(rig, monkeypatch, caplog):
    _write, _sock, eco, hook, _calls = rig

    def boom(**_kw):
        raise RuntimeError("no")

    monkeypatch.setattr(eco, "record_outcome", boom)
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._on_river_events([{"embedding": _far(1)}, {"embedding": _far(2)}])
    said = [r for r in caplog.records if "absorption error" in r.getMessage()]
    assert len(said) == 2 and all(r.levelno == logging.WARNING for r in said) and "2 failures" in said[1].getMessage()
    assert hook._river_events_failed == 2 and hook._river_events_deposited == 0


def test_a_failed_take_is_a_warning_with_a_count(rig, monkeypatch, caplog):
    _write, sock, _eco, hook, _calls = rig
    monkeypatch.setattr(sock, "take_fired_embeddings", lambda: 1 / 0)
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        assert hook._take_conduit_events() == []
    assert hook._river_take_failures == 1 and any("could not be taken" in r.getMessage() for r in caplog.records)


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


def test_the_conduit_vectors_have_one_call_site_on_the_pulse():
    takes, hands = [], []
    for rel in _own_sources():
        tree = _tree(rel)
        takes += [(rel, fn) for fn, _ in _calls_of(tree, "_take_conduit_events")]
        hands += [(rel, fn) for fn, _ in _calls_of(tree, "take_fired_embeddings")]
    assert takes == [("elmer_hook.py", "_pulse_cycle")], "one call site, on Elmer's pulse: %r" % (takes,)
    assert hands == [], "the socket's hand-over is reached only through the hook's getattr: %r" % (hands,)
    src = open(os.path.join(ROOT, "elmer_hook.py")).read()
    assert src.count('"take_fired_embeddings"') == 1
    tree = _tree("elmer_hook.py")
    pulse = [fn for fn, call in _calls_of(tree, "_on_river_events")
             if call.args and isinstance(call.args[0], ast.Call)
             and getattr(call.args[0].func, "attr", None) == "_take_conduit_events"]
    assert pulse == ["_pulse_cycle"]


def test_nothing_under_a_text_turn_touches_the_conduit_vectors():
    hook_tree, engine_tree = _tree("elmer_hook.py"), _tree("runtime/engine.py")
    for tree, names in ((hook_tree, ("_module_on_message", "_process_message", "on_message", "_enrich_context")),
                        (engine_tree, ("process_text",))):
        for fn in ast.walk(tree):
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                text = ast.dump(fn)
                for word in ("_take_conduit_events", "take_fired_embeddings", "_on_river_events",
                             "_read_river_delta", "_pulse_cycle"):
                    assert word not in text, "%s reaches %s" % (fn.name, word)
    # and the pulse is a thread of its own, not a callee of a turn
    callers = [fn for fn, _ in _calls_of(hook_tree, "_pulse_cycle")]
    assert callers == ["_pulse_loop"]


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
    assert made == [("runtime/engine.py", "start")], "ONE substrate instance is made: %r" % (made,)


def test_no_violation_deposit_on_the_river_intake():
    tree = _tree("elmer_hook.py")
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name in ("_on_river_events", "_take_conduit_events"):
            called = set()
            for node in ast.walk(fn):
                if isinstance(node, ast.Call):
                    f = node.func
                    called.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
            bad = [c for c in called if c.startswith(("deposit", "write_state", "_deposit", "get_commons"))]
            assert not bad, "%s calls %r" % (fn.name, bad)
            consts = [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
            assert not any(c.startswith("violation") or "SYMPATHETIC" in c for c in consts)


def test_status_carries_the_counts(rig):
    write, sock, _eco, hook, _calls = rig
    write(1, [_far(1), _far(2), _rim_vec(0)])
    assert sock._read_river_delta() is not None
    _pulse(hook)
    st = hook._conduit_status()
    for key, want in (("entries_taken", 1), ("embeddings_deposited", 3), ("deposits_constitutional", 1),
                      ("failures", 0), ("embeddings_missing", 0), ("rim_nodes_seeded", 22),
                      ("rim_nodes_required", 22), ("refused_rim_incomplete", 0), ("embeddings_held", 0)):
        assert st[key] == want, (key, st[key])
