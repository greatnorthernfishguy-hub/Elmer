"""
Tests: Elmer's own core takes in what the mind did, one call a pulse, and says what did not get in (rework0101 wiring).

# ---- Changelog ----
# [2027-01-01] DudeMan CC (Claude Opus 5.6, laptop; rework0101 wiring; law review 50) -- CREATE
#   What: a real step of the real engine, written by the wheel's StepCarrier, taken in by the real vendored NG-Lite on the Rust core behind the real rim; kept
#         by NGLite.save() and back after a load (L2); a rim catch; a rim that is not whole; a body slower than the mind; a fresh ring after a restart; no
#         Rust core, or one without a method (L1); the encoder's sample; the stop; the one call site; what Elmer may do with the carrier (L6).
#   Why:  the wiring order of 2027-01-01, its tests table. How: the engine's tree is given by BODY_HEARS_ENGINE_TREE; without it the tests that need a real
#         step are SKIPPED, by name. Made data only.
# -------------------
"""

import ast
import json
import logging
import os
import subprocess
import sys
import threading
import time
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elmer_hook                                                     # noqa: E402
import test_own_substrate as own                                      # noqa: E402
from test_own_substrate import DIM, ROOT, _far, _learn, _rim, _rim_vec, _synapses, rig  # noqa: E402, F401
from ng_ecosystem import NGEcosystem                                  # noqa: E402

ng_tract = pytest.importorskip("ng_tract")
ENGINE = os.environ.get("BODY_HEARS_ENGINE_TREE")
needs_engine = pytest.mark.skipif(not ENGINE, reason="BODY_HEARS_ENGINE_TREE is not set: no engine to take a real step")


class Mind:
    """The real engine, on its native stores, with the wheel's carrier as its step's observer (as cc_ng_organism.cc_conduct_mind sets it)."""

    def __init__(self):
        if ENGINE not in sys.path:
            sys.path.append(ENGINE)                                   # behind Elmer's own copies of the vendored files
        import neuro_foundation as nf
        self.g = nf.Graph({"native_propagation_enabled": True}, native_node_store=True, native_hyperedge_store=True)
        self.g.nodes.pdir_adopt()
        self.carrier = ng_tract.StepCarrier(self.g.nodes, self.g.synapses, self.g.hyperedges, "neurograph", predictions=self.g._pb)
        self.g.__dict__["_mind_did"] = self.carrier
        self.n = 0

    def step(self, vectors=(), group=False):
        """One real step in which one new node a vector fires. None = a node without a direction."""
        ids = []
        for v in vectors:
            nid = "n%d" % self.n
            self.n += 1
            self.g.create_node(node_id=nid, metadata={})
            if v is not None:
                self.g.nodes.pdir_set(nid, np.asarray(v, dtype=np.float32).tobytes())
            self.g.nodes[nid].voltage = 5.0
            ids.append(nid)
        if group:
            self.g.create_hyperedge(set(ids), output_targets=[])
        r = self.g.step()
        assert r.fired_node_ids == ids, "only what this test drove fired"
        return r


@pytest.fixture
def heard(rig):
    """(mind, socket, substrate instance, hook that was given the carrier)."""
    if not ENGINE:
        pytest.skip("BODY_HEARS_ENGINE_TREE is not set: no engine to take a real step")
    sock, eco, hook = rig
    mind = Mind()
    hook.take_from(mind.carrier)
    return mind, sock, eco, hook


def _errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------- what the mind did is in Elmer's substrate

def test_every_fired_nodes_direction_is_learned_in_elmers_own_substrate(heard, caplog):
    mind, _sock, eco, hook = heard
    for k in range(5):
        mind.step([_far(k * 100 + i) for i in range(7)])
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._mind_status()
    assert (st["frames"], st["nodes"], st["deposited"], st["rim_catches"], st["nodes_without_direction"]) == (5, 35, 35, 0, 0)
    assert eco._ng.get_stats()["total_outcomes"] == 35 and eco._ng.node_count() == 22 + 35
    assert {x.target_id for x in eco._ng.list_synapses()} == {"river:event"} and st["rim"] == (22, 22)
    assert mind.carrier.figures()["frames_not_read"] == 0 and caplog.text == ""
    hook._pulse_cycle()
    assert eco._ng.get_stats()["total_outcomes"] == 35, "taken in once"


def test_what_take_in_deposits_is_what_the_intake_would_have_deposited(heard, tmp_path):
    """The same vectors, through the River intake into a second instance: the same nodes and the same links."""
    mind, _sock, eco, hook = heard
    vectors = [_far(i) for i in range(20)] + [_far(3), _rim_vec(1)]
    mind.step(vectors)
    hook._pulse_cycle()
    mine = (_synapses(eco), eco._ng.node_count())
    NGEcosystem.reset_instance("elmer")
    other = own._make_instance(tmp_path / "other")
    assert own._make_hook(other, None)._on_river_events([{"embedding": v / np.linalg.norm(v)} for v in vectors]) == []
    strip = lambda syn: sorted(x[1:] for x in syn)                    # noqa: E731 -- a node's id is a hash of its vector: the same too
    assert strip(mine[0]) == strip(_synapses(other)) and mine == (_synapses(other), other._ng.node_count())


def test_what_it_deposits_is_kept_by_the_save_and_comes_back_on_load(heard, tmp_path):
    """Law review 50, L2: take_in writes into the core past NGLite. The save is the core's own: nothing it needs is kept on the Python side."""
    mind, _sock, eco, hook = heard
    mind.step([_far(i) for i in range(12)])
    hook._pulse_cycle()                                               # taken in, and saved by the same pulse
    st = hook._mind_status()
    assert (st["substrate_saves"], st["outcomes_since_the_last_save"]) == (1, 0)
    before, learned = _synapses(eco), eco._ng.get_stats()["total_outcomes"]
    assert len(before) == 12 and eco._ng.get_history() == [], "the one Python-side trace of a deposit, a list for debugging, does not see these"
    NGEcosystem.reset_instance("elmer")
    again = own._make_instance(tmp_path)
    assert again is not eco and _synapses(again) == before and again._ng.get_stats()["total_outcomes"] == learned == 12
    assert again.get_context(_far(0))["recommendations"][0][0] == "river:event"


# ---------------------------------------------------------------- the rim

def test_a_rim_catch_is_counted_and_the_frame_is_still_walked_whole(heard):
    mind, _sock, eco, hook = heard
    mind.step([_far(1), _rim_vec(3), _far(2), _rim_vec(21), _far(3)])
    hook._pulse_cycle()
    st = hook._mind_status()
    assert (st["rim_catches"], st["deposited"], st["nodes"]) == (2, 3, 5) and eco._ng.node_count() == 25
    links = _synapses(eco)
    for k in range(10):
        mind.step([_rim_vec(k)])
        hook._pulse_cycle()
    assert hook._mind_status()["rim_catches"] == 12 and _synapses(eco) == links, "no link made or strengthened"
    for i in range(22):
        assert eco.get_context(_rim_vec(i))["recommendations"] == [], "a bucket aimed at a rim entry comes up empty"
    assert eco.get_context(_far(1))["recommendations"][0][0] == "river:event"


def test_a_rim_that_is_not_whole_takes_nothing_in_and_says_so_with_its_age(heard, monkeypatch, caplog):
    mind, _sock, eco, hook = heard
    mind.step([_far(1)]), mind.step([_far(2)])

    class Broken:
        """The real core, whose rim counts one entry short, as the wheel answers then (take_in.rs: nothing is read)."""
        def __init__(self, core):
            self._c = core

        def __getattr__(self, name):
            return getattr(self._c, name)

        def take_in(self, *a):
            at = {n: i for i, n in enumerate(self._c.take_in_fields())}
            out = [0] * len(at)
            out[at["rim_seeded"]], out[at["rim_present"]], out[at["frames_not_read"]] = 22, 21, 2
            return tuple(out)
    real = eco._ng._core
    eco._ng._core = Broken(real)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
        hook._deaf_since -= 90
        hook._say._seen.clear()
        hook._pulse_cycle()
    said = _errors(caplog)
    assert len(said) == 2 and "NOTHING is taken in" in said[1] and "21 of 22 entries" in said[1] and "2 frames wait" in said[1] and "for 90 s" in said[1]
    eco._ng._core = real
    hook._pulse_cycle()
    st = hook._mind_status()
    assert st["deaf_for_s"] is None and st["deposited"] == 2, "whole again: what waited is taken in"


def test_a_core_that_never_had_a_rim_takes_nothing_in(rig, tmp_path, caplog):
    """Nothing runs rim-less: with the real core, and nothing seeded."""
    if not ENGINE:
        pytest.skip("BODY_HEARS_ENGINE_TREE is not set: no engine to take a real step")
    _sock, _eco, _hook = rig
    NGEcosystem.reset_instance("elmer")
    eco = own._make_instance(tmp_path / "bare", rim=[])
    hook, mind = own._make_hook(eco, None), Mind()
    hook.take_from(mind.carrier)
    mind.step([_far(1)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert eco._ng.node_count() == 0 and "0 of 0 entries" in caplog.text and mind.carrier.figures()["frames_not_read"] == 1


def test_while_the_rim_is_not_whole_the_encoders_sample_is_not_filled_either(rig, tmp_path):
    """The architect's ground (LAW 1): the sample is a read of the same raw frame inside the same take_in, so behind the same rim. With the real core."""
    if not ENGINE:
        pytest.skip("BODY_HEARS_ENGINE_TREE is not set: no engine to take a real step")
    sock, _eco, _hook = rig
    NGEcosystem.reset_instance("elmer")
    eco = own._make_instance(tmp_path / "bare", rim=[])
    hook, mind = own._make_hook(eco, sock), Mind()
    hook.take_from(mind.carrier)
    for a in (sock._sample_fill, sock._sample_ready, sock._sample_read):
        a[:] = 7.0
    mind.step([_far(1), _far(2)], group=True)
    for _ in range(3):
        hook._pulse_cycle()
    assert all((a == 7.0).all() for a in (sock._sample_fill, sock._sample_ready, sock._sample_read)), "not a number of the frame reached the body"
    assert sock._read_river_delta() is None and hook._mind_status()["samples_written"] == 0 and mind.carrier.figures()["frames_not_read"] == 1
    eco._ng._core.seed_constitutional(_rim())                         # the rim is whole now: the same frame, both ways at once
    hook._pulse_cycle()
    sample, rows = sock._read_river_delta()
    assert rows == 1 and sample[0][0] == np.float32(0.02) and hook._mind_status()["deposited"] == 2


# ---------------------------------------------------------------- what is lost is said

def test_a_body_slower_than_the_mind_loses_frames_and_says_how_many(rig, monkeypatch, caplog):
    if not ENGINE:
        pytest.skip("BODY_HEARS_ENGINE_TREE is not set: no engine to take a real step")
    _sock, _eco, hook = rig
    monkeypatch.setenv("NG_TRACT_RING_BYTES", "40000")
    mind = Mind()
    hook.take_from(mind.carrier)
    for k in range(40):
        mind.step([_far(k)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    f, st = mind.carrier.figures(), hook._mind_status()
    assert f["frames_appended"] == 40 == st["frames"] + st["frames_lost"] and st["frames_lost"] > 0 and f["frames_not_read"] == 0
    assert "%d frames were written over in the ring before this body took them in; %d so far" % (st["frames_lost"], st["frames_lost"]) in caplog.text
    for k in range(40):
        mind.step([_far(100 + k)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()                                           # within the minute: held back, and not forgotten
        hook._owed(now=True)
    assert len([m for m in _errors(caplog) if "written over" in m]) == 1 and '"frames_lost"; 1 more of this kind' in caplog.text


def test_a_fired_node_without_a_direction_and_one_the_core_refuses_are_named(heard, caplog):
    mind, _sock, _eco, hook = heard
    mind.step([_far(1), None, np.ones(5, np.float32), np.full(DIM, np.nan, np.float32)])
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._mind_status()
    assert (st["deposited"], st["nodes_without_direction"], st["core_refused"]) == (1, 1, 2)
    assert "1 fired nodes came without a direction" in caplog.text and "2 directions were refused by the core" in caplog.text and "; the last: " in caplog.text


@pytest.mark.parametrize("name", [n for n, _l, _w in elmer_hook._LOST if n != "nodes_without_direction"])
def test_each_kind_of_loss_has_its_line_at_its_level(rig, caplog, name):
    _sock, eco, hook = rig
    core = eco._ng._core
    hook._at = {n: i for i, n in enumerate(core.take_in_fields())}
    taken = [0] * len(hook._at)
    taken[hook._at["rim_whole"]], taken[hook._at[name]], taken[hook._at["damaged_crc"]] = 1, 3, 3
    with caplog.at_level(logging.DEBUG, logger=elmer_hook.logger.name):
        hook._say_what_was_lost(core, tuple(taken))
    level, words = next((lv, w) for n, lv, w in elmer_hook._LOST if n == name)
    assert [r.levelno for r in caplog.records] == [level] and "3 " + words in caplog.text and hook._lost_so_far == {name: 3}
    assert ("damaged_crc 3" in caplog.text) is (name == "frames_damaged")


def test_a_body_that_stays_behind_is_said_and_one_late_pulse_is_not(rig, caplog):
    _sock, eco, hook = rig
    core = eco._ng._core
    hook._at = {n: i for i, n in enumerate(core.take_in_fields())}
    late, fine = [0] * len(hook._at), [0] * len(hook._at)
    late[hook._at["rim_whole"]] = fine[hook._at["rim_whole"]] = late[hook._at["stopped_on_budget"]] = 1
    late[hook._at["frames_not_read"]] = 12
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        for taken in (late, late, fine, late, late):
            hook._say_what_was_lost(core, tuple(taken))
        assert caplog.text == ""
        hook._say_what_was_lost(core, tuple(late))
    assert "3 passes in a row ended by their time; 12 frames wait" in caplog.text


def test_a_pass_that_fails_is_said_and_the_pulse_goes_on(heard, caplog):
    mind, sock, _eco, hook = heard
    sock.sample_to_fill = lambda: np.zeros((3, 3))                    # a buffer the wheel refuses, before it reads the ring
    mind.step([_far(1)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert hook._mind_status()["pass_failures"] == 1 and "a pass failed" in caplog.text and hook._other == ["bucket", "health"]
    del sock.sample_to_fill
    hook._pulse_cycle()
    assert hook._mind_status()["deposited"] == 1, "no frame was lost by it"


# ---------------------------------------------------------------- the core (L1)

def test_the_path_to_the_core_and_its_methods_stand():
    """Fails when the vendored ng_ecosystem.py / ng_lite.py or the wheel changes what Elmer reads."""
    names = {n: getattr(ng_tract._NGLiteCore, n, None) for n in elmer_hook._CORE_METHODS}
    assert all(callable(f) for f in names.values()), names
    assert "self._ng = NGLite(" in open(os.path.join(ROOT, "ng_ecosystem.py")).read()
    assert "self._core = NGLiteCore(" in open(os.path.join(ROOT, "ng_lite.py")).read()


def test_the_core_is_found_on_the_real_instance(rig):
    _sock, eco, hook = rig
    assert hook._core_of_the_substrate() is eco._ng._core and type(eco._ng._core).__name__ == "NGLiteCore"


@pytest.mark.parametrize("missing", elmer_hook._CORE_METHODS)
def test_a_core_without_one_of_the_methods_is_said_once_by_its_name(rig, caplog, missing):
    _sock, eco, hook = rig
    eco._ng._core = types.SimpleNamespace(**{m: (lambda *a: None) for m in elmer_hook._CORE_METHODS if m != missing})
    hook.take_from(object())
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        for _ in range(3):
            hook._take_in_the_mind()
    said = _errors(caplog)
    assert len(said) == 1 and "has no %s " % missing in said[0] and hook._mind_counts["passes_without_a_core"] == 3
    assert hook._mind_counts["pass_failures"] == 0


def test_a_substrate_not_on_the_rust_core_hears_nothing_and_says_it_once(rig, monkeypatch, tmp_path, caplog):
    _sock, _eco, _hook = rig
    monkeypatch.setenv("NG_LITE_RUST_CORE", "0")
    NGEcosystem.reset_instance("elmer")
    eco = own._make_instance(tmp_path / "py")
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook = own._make_hook(eco, None)
        hook._pulse_cycle()
        assert caplog.text == "", "a host that gives no carrier (Syl's) hears nothing of this"
        hook.take_from(object())
        for _ in range(3):
            hook._pulse_cycle()
        _learn(eco, 1)
        hook._pulse_cycle()
    said = _errors(caplog)
    assert len(said) == 1 and "hears NOTHING" in said[0] and "not on the Rust core" in said[0] and hook._mind_status()["substrate_saves"] == 1


# ---------------------------------------------------------------- the encoder's sample

def _cols(step, r):
    g, s, c = np.zeros(8, np.float32), float(r.predictions_surprised), float(r.predictions_confirmed)
    g[:] = [len(r.fired_node_ids) / 100, len(r.fired_hyperedge_ids) / 20, c / 10, s / 5, r.synapses_pruned / 10, r.synapses_sprouted / 10,
            s / max(c + s, 1), r.timestep / 10000]
    return g


def test_the_newest_step_reaches_the_body_as_an_array_that_is_never_made_anew(heard):
    mind, sock, _eco, hook = heard
    arrays = {id(a) for a in (sock._sample_fill, sock._sample_ready, sock._sample_read)}
    mind.step([_far(1)])
    r = mind.step([_far(2), _far(3)], group=True)
    hook._pulse_cycle()
    got, rows = sock._read_river_delta()
    assert np.allclose(got[0], _cols(2, r)) and rows == len(r.fired_hyperedge_ids) == 1 and list(got[1]) == [1.0] + [0.0] * 7
    assert sock._read_river_delta() is None, "given once: the next cycle is silence"
    kept = got.copy()
    for k in range(3):                                                # passes go on while the encoder holds its array
        r = mind.step([_far(10 + k)])
        hook._pulse_cycle()
        assert np.array_equal(got, kept), "nothing writes into the one in the encoder's hands"
    got, rows = sock._read_river_delta()
    assert np.allclose(got[0], _cols(1, r)) and rows == 0
    st = hook._mind_status()
    assert (st["steps_offered_to_the_body"], st["steps_given_to_the_encoder"], st["steps_passed_for_a_newer_one"]) == (4, 2, 2)
    assert {id(a) for a in (sock._sample_fill, sock._sample_ready, sock._sample_read)} == arrays


def test_without_a_body_the_directions_are_taken_in_all_the_same(heard):
    mind, _sock, _eco, hook = heard
    hook._engine._socket_manager = own._Sockets(None)
    mind.step([_far(1), _far(2)])
    hook._pulse_cycle()
    st = hook._mind_status()
    assert st["deposited"] == 2 and st["passes_without_a_body"] == 1 and st["pass_failures"] == 0


def test_the_real_encoder_takes_what_the_real_pass_left(heard):
    tree = os.environ.get("BODY_HEARS_UNIAI_TREE")
    if not tree:
        pytest.skip("BODY_HEARS_UNIAI_TREE is not set: no encoder")
    torch = pytest.importorskip("torch")
    import importlib.util
    spec = importlib.util.spec_from_file_location("graph_encoder_under_test", os.path.join(tree, "surgery", "graph_encoder.py"))
    ge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ge)
    enc = ge.GraphEncoder(hidden_size=16).eval()
    import core.proto_brain_socket as pbs
    assert pbs._SAMPLE_ROWS == 1 + enc.max_positions
    mind, sock, _eco, hook = heard
    mind.step([_far(2), _far(3)], group=True)
    hook._pulse_cycle()
    sample, rows = sock._read_river_delta()
    with torch.no_grad():
        busy, idle = enc(step_sample=sample, step_rows=rows), enc(step_sample=None, step_rows=0)
    assert busy.shape == (1, 6, 16) and idle.shape == (1, 6, 16) and not torch.equal(busy, idle)


# ---------------------------------------------------------------- pacing and the stop

def test_a_backlog_is_taken_in_over_several_pulses_and_the_other_tasks_run_each_time(heard):
    mind, _sock, eco, hook = heard
    for k in range(60):
        mind.step([_far(k * 50 + i) for i in range(40)])
    hook._resting_interval = 0.02                                     # a pass may use 10 ms
    pulses = 0
    while mind.carrier.figures()["frames_not_read"] and pulses < 400:
        hook._pulse_cycle()
        pulses += 1
        assert hook._other == ["bucket", "health"] * pulses, "the other tasks came first, every time"
    st = hook._mind_status()
    assert 2 <= pulses < 400 and st["passes_stopped_on_budget"] >= 1 and (st["frames"], st["deposited"], st["frames_lost"]) == (60, 2400, 0)


def test_the_stop_joins_the_pulse_and_saves_what_the_last_pass_taught(heard, tmp_path):
    mind, _sock, eco, hook = heard
    hook._resting_interval = 0.05
    hook._pulse_thread = threading.Thread(target=hook._pulse_loop, daemon=True)
    hook._pulse_thread.start()
    for k in range(20):
        mind.step([_far(k)])
        time.sleep(0.01)
    hook._engine = own._engine(eco)
    assert hook.stop() is True and not hook._pulse_thread.is_alive()
    f = mind.carrier.figures()
    assert own._on_disk(tmp_path)[0] == hook._mind_status()["deposited"] == 20 - f["frames_not_read"] > 0


# ---------------------------------------------------------------- a restart (real processes)

def _life(orders):
    import pathlib
    mind, eco = Mind(), own._make_instance(pathlib.Path(orders["tmp"]))
    hook = own._make_hook(eco, None)
    hook.take_from(mind.carrier)
    fresh, found = mind.carrier.figures()["fresh"], eco._ng.get_stats()["total_outcomes"]
    for i in orders["first"]:
        mind.step([_far(i)])
    hook._pulse_cycle()
    for i in orders["then"]:                                          # the mind goes on; the process ends before the next pulse
        mind.step([_far(i)])
    f = mind.carrier.figures()
    print(json.dumps({"fresh": fresh, "found": found, "not_read": f["frames_not_read"], "deposited": hook._mind_status()["deposited"]}), flush=True)
    os._exit(0)


@needs_engine
def test_a_restart_starts_a_fresh_ring_keeps_what_was_learned_and_leaves_no_file(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path / "home"), ET_TRACTS_DIR=str(tmp_path / "tracts"), NG_LITE_RUST_CORE="1")
    os.makedirs(tmp_path / "home")

    def live(**orders):
        out = subprocess.run([sys.executable, os.path.abspath(__file__), json.dumps(dict(orders, tmp=str(tmp_path)))], env=env, cwd=ROOT,
                             capture_output=True, text=True, timeout=180)
        assert out.returncode == 0, out.stderr[-2000:]
        return json.loads(out.stdout.strip().splitlines()[-1])
    assert live(first=[1, 2, 3], then=[4, 5]) == {"fresh": True, "found": 0, "not_read": 2, "deposited": 3}
    assert live(first=[6], then=[]) == {"fresh": True, "found": 3, "not_read": 0, "deposited": 1}
    left = [os.path.join(b, f) for b, _d, files in os.walk(tmp_path) for f in files]
    assert [os.path.basename(f) for f in left if "proto_unibrain" in f or f.endswith((".tract", ".cursor"))] == []


# ---------------------------------------------------------------- by program

def _functions(tree):
    return {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}


def test_there_is_one_call_site_and_it_is_on_the_pulse():
    for word, where in (("_take_in_the_mind", [("elmer_hook.py", "_pulse_cycle")]), ("take_in", [("elmer_hook.py", "_take_in_the_mind")]),
                        ("bind_target", [("elmer_hook.py", "_take_in_the_mind")]), ("_core_of_the_substrate", [("elmer_hook.py", "_take_in_the_mind"),
                                                                                                          ("elmer_hook.py", "_look_at_the_load")])):
        found = [(rel, fn) for rel in own._own_sources() for fn, _ in own._calls_of(own._tree(rel), word)]
        assert sorted(found) == sorted(where), word


def test_elmer_only_passes_the_carrier_on():
    """Law review 50, L6: Elmer's code touches the carrier only by passing it to its own core's take_in (or reading its figures())."""
    tree = own._tree("elmer_hook.py")
    for fn in _functions(tree).values():
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Attribute) and n.value.attr == "_carrier":
                assert n.attr == "figures", (fn.name, n.attr)
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "_carrier" and isinstance(n.ctx, ast.Load)]
    passed = [a for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "take_in" for a in n.args if getattr(a, "attr", "") == "_carrier"]
    compared = [n.left for n in ast.walk(tree) if isinstance(n, ast.Compare) and getattr(n.left, "attr", "") == "_carrier"]
    assert len(passed) == 1 and len(uses) == len(passed) + len(compared), "passed on once; else only asked whether there is one"
    for rel in own._own_sources():
        if rel != "elmer_hook.py":
            assert "_carrier" not in open(os.path.join(ROOT, rel)).read() and "StepCarrier" not in open(os.path.join(ROOT, rel)).read(), rel


def test_elmer_holds_nothing_of_the_mind_but_the_carrier(heard):
    """L6 on the living objects: whatever can be reached from the hook after real pulses, without going through the carrier, is nothing of the mind's."""
    import gc
    mind, _sock, _eco, hook = heard
    for k in range(3):
        mind.step([_far(k)], group=True)
        hook._pulse_cycle()
    g = mind.g
    minds = {id(x): n for n, x in (("the graph", g), ("its nodes", g.nodes), ("its links", g.synapses), ("its groups", g.hyperedges), ("its predictions", g._pb),
                                   ("a node", g.nodes["n0"]))}
    seen, queue, carriers = set(), [hook], []
    while queue:
        x = queue.pop()
        if id(x) in seen or isinstance(x, (types.ModuleType, type)):
            continue
        seen.add(id(x))
        assert id(x) not in minds, "Elmer can reach %s" % minds[id(x)]
        if type(x).__name__ == "StepCarrier":
            carriers.append(x)
            continue                                                  # what it holds is its own: see the next assertions
        if isinstance(x, types.FunctionType):                         # its closure and defaults, not the module it was written in
            queue.extend([x.__closure__, x.__defaults__, x.__dict__])
        else:
            queue.extend(r for r in gc.get_referents(x) if not (isinstance(r, dict) and "__builtins__" in r))
    assert carriers == [mind.carrier] and len(seen) > 100, "the walk did reach into the hook"
    public = sorted(n for n in dir(mind.carrier) if not n.startswith("_"))
    assert public == ["append_step", "figures", "last_frame"], "no attribute of the carrier hands out a store"
    f = mind.carrier.figures()
    assert all(type(v) in (int, bool) for v in f.values()) and not any("n0" in k for k in f), "figures(): counts, no id and no value of the mind"


def test_nothing_reads_or_writes_the_old_path():
    assert not os.path.exists(os.path.join(ROOT, "core", "mind_conduit.py"))
    for rel in own._own_sources():
        if rel in ("ng_tract_bridge.py",):                            # vendored: other tracts
            continue
        tree = own._tree(rel)
        for n in ast.walk(tree):
            name = getattr(n, "attr", None) or getattr(n, "id", None) or getattr(n, "name", None)
            assert name not in ("TractReader", "MindConduitReader", "offer_entry"), (rel, name)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200:
                assert "proto_unibrain.tract" not in n.value and "proto_unibrain.cursor" not in n.value, rel


def test_the_bodys_intake_has_no_commons_bucket_and_no_embedder():
    src = open(os.path.join(ROOT, "core", "proto_brain_socket.py")).read().split("    def sample_to_fill(")[1].split("    def health(self)")[0]
    for word in ("bucket_recent", "get_commons", "ng_embed", "embed(", "record_outcome", "msgpack"):
        assert word not in src, word


if __name__ == "__main__":
    _life(json.loads(sys.argv[1]))
