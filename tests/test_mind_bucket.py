"""
Tests: Elmer's own bucket dips into the mind, once a pulse, and the body reads Elmer's own substrate ("the bucket on the mind").

# ---- Changelog ----
# [2027-01-02 04:10] DudeMan CC (Claude Opus 5.6, laptop; outside review 8) -- the tests say what they show: the walk compares what refers to the mind with and without
#   the bucket, follows classes, modules, globals and defaults, and has the lending of the body to the Tonic in it. The host's log line for a rim that is not whole is
#   captured where it is written: the daemon's tests/test_cc_ng_daemon_mind_bucket.py.
# [2027-01-02] DudeMan CC (Claude Opus 5.6, laptop; order "the bucket on the mind", D2 to D6, C2, C3, C8) -- CREATE
#   What: the chain on made data: a real step of the real engine, Elmer's pulse dips with the real ng_tract.MindBucket, Elmer's real core learns behind the real
#         rim, the encoder gets the rows; what a dip taught is kept by NGLite.save() and back after a load; Elmer can reach nothing of the mind through what it
#         holds; a rim that is not whole means no dip; with no step between two pulses the second teaches nothing and says so; the novelty; what is said.
#   Why:  bucket_order.md. How: the engine's tree is given by MIND_BUCKET_ENGINE_TREE and the encoder's by MIND_BUCKET_UNIAI_TREE; without them the tests that
#         need them are SKIPPED, by name. Made data only.
# -------------------
"""

import ast
import gc
import importlib.util
import logging
import os
import sys
import threading
import time
import types
import weakref

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import elmer_hook                                                     # noqa: E402
import test_own_substrate as own                                      # noqa: E402
from test_own_substrate import DIM, ROOT, _far, _learn, _rim, _rim_vec, _synapses, rig  # noqa: E402, F401
from ng_ecosystem import NGEcosystem                                  # noqa: E402

ng_tract = pytest.importorskip("ng_tract")
ENGINE = os.environ.get("MIND_BUCKET_ENGINE_TREE")
UNIAI = os.environ.get("MIND_BUCKET_UNIAI_TREE")
needs_engine = pytest.mark.skipif(not ENGINE, reason="MIND_BUCKET_ENGINE_TREE is not set: no engine to take a real step")


class Mind:
    """The real engine on its native stores. Nothing is installed on its step."""

    def __init__(self):
        if ENGINE not in sys.path:
            sys.path.append(ENGINE)                                   # behind Elmer's own copies of the vendored files
        import neuro_foundation as nf
        self.g = nf.Graph({"native_propagation_enabled": True}, native_node_store=True, native_hyperedge_store=True)
        self.g.nodes.pdir_adopt()
        self.n = 0

    def bucket(self):
        return ng_tract.MindBucket(self.g.nodes)

    def step(self, vectors=()):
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
        r = self.g.step()
        assert r.fired_node_ids == ids, "only what this test drove fired"
        return r


@pytest.fixture
def not_yet_given(rig):
    """(mind, hook that its host has given nothing)."""
    if not ENGINE:
        pytest.skip("MIND_BUCKET_ENGINE_TREE is not set: no engine to take a real step")
    return Mind(), rig[2]


@pytest.fixture
def dipping(rig):
    """(mind, socket, substrate instance, hook that was given its bucket)."""
    if not ENGINE:
        pytest.skip("MIND_BUCKET_ENGINE_TREE is not set: no engine to take a real step")
    sock, eco, hook = rig
    mind = Mind()
    hook.take_bucket(mind.bucket())
    return mind, sock, eco, hook


def _errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


# ---------------------------------------------------------------- the chain

def test_what_the_mind_fired_is_learned_by_elmers_core_on_its_own_pulse_and_reaches_the_encoders_array(dipping, caplog):
    mind, sock, eco, hook = dipping
    for k in range(5):
        mind.step([_far(k * 100 + i) for i in range(7)])
    assert eco._ng.node_count() == 22 and sock._take_own_rows() is None, "the step gives nobody anything"
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["dips"], f["learned"], f["rim_caught"], f["refused"], f["no_direction"], f["dips_that_learned_nothing"]) == (1, 35, 0, 0, 0, 0)
    assert eco._ng.get_stats()["total_outcomes"] == 35 and eco._ng.node_count() == 22 + 35 and hook._mind_status()["rim"] == (22, 22)
    assert {x.target_id for x in eco._ng.list_synapses()} == {"river:event"} and caplog.text == "" and hook._other == ["health"]
    rows, n = sock._take_own_rows()
    assert n == 35 and not rows[0].any() and not rows[36:].any()
    assert np.allclose(rows[1:36, 4], np.log1p(1) / 10) and (rows[1:36, 6] > 0).all(), "35 nodes, each met once, each with its one link's weight"


def test_what_a_dip_teaches_is_what_the_river_intake_would_have_taught(dipping, tmp_path):
    """The same vectors, through _on_river_events into a second instance: the same nodes and the same links."""
    mind, _sock, eco, hook = dipping
    vectors = [_far(i) for i in range(20)] + [_far(3), _rim_vec(1)]
    mind.step(vectors)
    hook._pulse_cycle()
    mine = (_synapses(eco), eco._ng.node_count())
    NGEcosystem.reset_instance("elmer")
    other = own._make_instance(tmp_path / "other")
    assert own._make_hook(other, None)._on_river_events([{"embedding": v / np.linalg.norm(v)} for v in vectors]) == []
    assert mine == (_synapses(other), other._ng.node_count())


def test_what_a_dip_taught_is_kept_by_the_save_and_comes_back_on_load(dipping, tmp_path):
    """The dip writes into the core past NGLite. The save is the core's own: nothing it needs is kept on the Python side."""
    mind, _sock, eco, hook = dipping
    mind.step([_far(i) for i in range(12)])
    hook._pulse_cycle()                                               # dipped, and saved by the same pulse
    st = hook._mind_status()
    assert (st["substrate_saves"], st["outcomes_since_the_last_save"]) == (1, 0)
    before = _synapses(eco)
    assert len(before) == 12
    NGEcosystem.reset_instance("elmer")
    again = own._make_instance(tmp_path)
    assert again is not eco and _synapses(again) == before and again._ng.get_stats()["total_outcomes"] == 12
    assert again.get_context(_far(0))["recommendations"][0][0] == "river:event"


def test_with_no_step_between_two_pulses_the_second_teaches_nothing_and_is_counted(dipping):
    """LAW 8, C8."""
    mind, sock, eco, hook = dipping
    mind.step([_far(1), _far(2)])
    hook._pulse_cycle()
    assert sock._take_own_rows() is not None
    for k in range(1, 4):
        hook._pulse_cycle()
        f = hook.intake_figures()
        assert (f["dips"], f["learned"], f["dips_that_learned_nothing"]) == (1 + k, 2, k)
        assert sock._take_own_rows() is None, "the body's cycle stays idle"
    mind.step([])                                                     # a step in which nothing fires is the same to the bucket
    hook._pulse_cycle()
    assert hook.intake_figures()["dips_that_learned_nothing"] == 4 and eco._ng.get_stats()["total_outcomes"] == 2
    mind.step([_far(3)])
    hook._pulse_cycle()
    assert hook.intake_figures()["learned"] == 3


@needs_engine
@pytest.mark.skipif(not UNIAI, reason="MIND_BUCKET_UNIAI_TREE is not set: no encoder")
def test_the_real_encoder_takes_the_rows_and_the_commons_in_one_forward(dipping):
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("graph_encoder_under_test", os.path.join(UNIAI, "surgery", "graph_encoder.py"))
    ge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ge)
    enc = ge.GraphEncoder(hidden_size=16).eval()
    import core.proto_brain_socket as pbs
    assert pbs._OWN_ROWS == 1 + enc.max_positions
    mind, sock, _eco, hook = dipping
    mind.step([_far(2), _far(3)])
    hook._pulse_cycle()
    rows, n = sock._take_own_rows()
    with torch.no_grad():
        both = enc(outcome_embeddings=[_far(8)], own_rows=rows, n_own_rows=n)
        mine, idle = enc(own_rows=rows, n_own_rows=n), enc()
    assert both.shape == (1, 1 + 2 + 5, 16) and mine.shape == (1, 2 + 5, 16) and idle.shape == (1, 1 + 5, 16)


# ---------------------------------------------------------------- the rim

def test_what_meets_the_rim_is_counted_and_teaches_nothing(dipping):
    mind, _sock, eco, hook = dipping
    mind.step([_far(1), _rim_vec(3), _far(2), _rim_vec(21), _far(3)])
    hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["rim_caught"], f["learned"]) == (2, 3) and eco._ng.node_count() == 25
    links = _synapses(eco)
    for k in range(10):
        mind.step([_rim_vec(k)])
        hook._pulse_cycle()
    assert hook.intake_figures()["rim_caught"] == 12 and _synapses(eco) == links, "no link made or strengthened"
    for i in range(22):
        assert eco.get_context(_rim_vec(i))["recommendations"] == [], "a bucket aimed at a rim entry comes up empty"


def test_a_rim_that_is_not_whole_means_no_dip_and_is_counted_for_the_host(dipping, tmp_path):
    mind, sock, _eco, _hook = dipping
    NGEcosystem.reset_instance("elmer")
    eco = own._make_instance(tmp_path / "bare", rim=[])
    hook = own._make_hook(eco, sock)
    hook.take_bucket(mind.bucket())
    mind.step([_far(1), _far(2)])
    for _ in range(3):
        hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["dips_rim_not_whole"], f["learned"], f["dips_that_learned_nothing"]) == (3, 0, 0) and eco._ng.node_count() == 0
    assert sock._take_own_rows() is None, "nothing reaches the body either"
    eco._ng._core.seed_constitutional(_rim())                         # the rim is whole now: the bucket kept its place
    hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["dips_rim_not_whole"], f["learned"]) == (3, 2) and sock._take_own_rows()[1] == 2


# ---------------------------------------------------------------- what Elmer holds

def _holders_of(roots, start):
    """Every object that can be reached from `start` and refers to one of `roots` ({name: object}) directly: {(id of the holder, name): the holder}. The
    holders are kept by the answer, so an id in it stays that object's own.

    FOLLOWED: whatever the collector is told of, through everything: attributes, containers, closures, defaults, classes, modules and their globals (so from any
    function the walk gets to sys.modules and nearly the whole process). NOT FOLLOWED: out of the mind's own objects; a reference held in Rust or C that the
    collector is not told of (the bucket's own hold on the table is one: what it gives away is the next test's); weak references; what only a running
    thread's stack holds; the walk's own lists."""
    ids, seen, kept, queue, found = {id(x): n for n, x in roots.items()}, set(), [], [start], {}
    seen.update(map(id, (seen, kept, queue, found, ids, roots, sys._getframe())))
    while queue:
        x = queue.pop()
        if id(x) in seen:
            continue
        seen.add(id(x))
        kept.append(x)                                                # an id is only an id while the object lives
        if id(x) in ids:
            continue
        refs = gc.get_referents(x)
        found.update(((id(x), ids[id(r)]), x) for r in refs if id(r) in ids)
        queue.extend(refs)
    return found, len(seen)


def test_the_new_wiring_adds_no_reference_to_the_mind_beyond_the_bucket(not_yet_given):
    """Review 8, medium 3. NOT "Elmer cannot reach the mind": in the hosted process it can, by the body it lends to the Tonic
    (hook._engine._brain_switcher._tonic_engines[*]._graph), which is older and was ruled proper on 2026-09-24. That wiring is made here too. What is shown: the
    objects that refer to the mind's graph, its stores or its predictions are THE SAME OBJECTS, each to the same root, before the bucket is given and after real
    dips with it: one that took another's place, of whatever type, would show."""
    mind, hook = not_yet_given

    class TonicEngine:
        def __init__(self, graph):
            self._graph = graph
    lent = TonicEngine(mind.g)
    hook._engine._brain_switcher = types.SimpleNamespace(_tonic_engines=[lent])
    g = mind.g
    roots = {"graph": g, "nodes": g.nodes, "links": g.synapses, "groups": g.hyperedges, "predictions": g._pb}
    for k in range(2):
        mind.step([_far(k)])
        hook._pulse_cycle()
    before, size = _holders_of(roots, hook)
    assert (id(lent), "graph") in before and size > 10000, "the walk does find the lending, and goes through the modules"
    hook.take_bucket(mind.bucket())
    for k in range(3):
        mind.step([_far(10 + k), _far(50 + k)])
        hook._pulse_cycle()
    assert hook.intake_figures()["learned"] == 6, "real dips"
    after, _size = _holders_of(roots, hook)
    other = [(type(h).__name__, name) for key in after.keys() ^ before.keys() for name, h in [(key[1], (after.get(key) or before.get(key)))]]
    assert other == [], "came or went"
    # and the comparison sees a holder that only takes another's place
    hook._engine._brain_switcher._tonic_engines[0] = TonicEngine(mind.g)
    swapped, _size = _holders_of(roots, hook)
    assert {(type(h).__name__, n) for (_i, n), h in swapped.items()} == {(type(h).__name__, n) for (_i, n), h in after.items()} and swapped.keys() != after.keys()


def test_the_bucket_gives_nothing_of_the_mind_to_who_holds_it(dipping):
    """Its hold on the table is in Rust and the collector is not told of it; so: what it can be asked."""
    mind, _sock, _eco, hook = dipping
    bucket, _why = hook._intake
    hook._pulse_cycle()
    assert set(dir(bucket)) - set(dir(object())) == {"dip", "__module__"} and [x for x in gc.get_referents(bucket) if x is not type(bucket)] == []
    mind.step([_far(900)])
    answer = bucket.dip(hook._bound)
    assert all(type(v) in (int, bool) for v in answer.values()) and answer["learned"] == 1
    for name in ("nodes", "mind", "graph", "step", "__dict__"):
        with pytest.raises(AttributeError):
            getattr(bucket, name)


def test_elmers_code_only_dips_its_bucket():
    """By program: the state that holds the bucket is read whole in the pulse and in the status; there the bucket is asked whether it is there, and dipped at one place."""
    tree = own._tree("elmer_hook.py")
    touch = {fn.name for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
             for n in ast.walk(fn) if isinstance(n, ast.Attribute) and n.attr == "_intake"}
    assert touch == {"_init_intake_state", "take_bucket", "no_bucket", "_dip_into_the_mind", "_mind_status"}
    for name, dips in (("_dip_into_the_mind", 1), ("_mind_status", 0)):
        fn = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == name)
        assert sum(isinstance(n, ast.Attribute) and n.attr == "_intake" for n in ast.walk(fn)) == 1, "one snapshot"
        uses = [n for n in ast.walk(fn) if isinstance(n, ast.Name) and n.id == "bucket" and isinstance(n.ctx, ast.Load)]
        compared = [n.left for n in ast.walk(fn) if isinstance(n, ast.Compare) and getattr(n.left, "id", "") == "bucket"]
        dipped = [n.func.value for n in ast.walk(fn) if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "dip"]
        assert len(dipped) == dips and {id(u) for u in uses} == {id(x) for x in compared + dipped}
    for rel in own._own_sources():
        src = open(os.path.join(ROOT, rel)).read()
        code = "\n".join(x for x in src.split("\n") if not x.lstrip().startswith("#"))
        for word in ("StepCarrier", "take_in(", "MindConduitReader", "_carrier", "metrics:neurograph"):
            if rel not in ("ng_salience_gate.py", "ng_tract_bridge.py", "core/myelination.py"):
                assert word not in code, (rel, word)


def test_there_is_one_call_site_and_it_is_on_the_pulse():
    for word, where in (("_dip_into_the_mind", ["_pulse_cycle"]), ("dip", ["_dip_into_the_mind"]), ("bind_target", ["_dip_into_the_mind"]),
                        ("encoder_rows", ["_rows_for_the_body"]), ("_rows_for_the_body", ["_pulse_cycle"])):
        assert [(rel, fn) for rel in own._own_sources() for fn, _ in own._calls_of(own._tree(rel), word)] == [("elmer_hook.py", fn) for fn in where], word


# ---------------------------------------------------------------- the novelty

def test_the_novelty_is_the_share_of_the_dip_that_was_new_to_elmer(dipping):
    mind, _sock, _eco, hook = dipping
    assert hook._novelty is None, "nothing met yet: not known, not 'all is new'"
    mind.step([_far(1), _far(2), _far(3), _far(4)])
    hook._pulse_cycle()
    assert hook._novelty == 1.0
    mind.step([_far(1), _far(2), _far(3), _far(5)])
    hook._pulse_cycle()
    assert hook._novelty == 0.25 == hook._mind_status()["novelty_of_the_last_dip"]
    mind.step([_far(6), _rim_vec(2), None])
    hook._pulse_cycle()
    assert hook._novelty == 1.0, "only what was learned counts"
    hook._pulse_cycle()
    assert hook._novelty is None, "a pulse whose dip taught nothing: not known, not zero"


def test_a_full_substrate_still_tells_its_novelty(dipping):
    """The core says what was new; the growth of the node count (used before) could not, once a new node takes an old one's place."""
    mind, _sock, eco, hook = dipping
    eco._ng._core.set_config_value("max_nodes", 24)
    mind.step([_far(1), _far(2), _far(3)])
    hook._pulse_cycle()
    f = hook.intake_figures()
    assert eco._ng.node_count() == 24 and (f["learned"], f["new"]) == (3, 3) and hook._novelty == 1.0
    mind.step([_far(3)])
    hook._pulse_cycle()
    assert hook._novelty == 0.0, "known: learned, and nothing of it new"


def test_a_dip_that_fails_leaves_no_old_novelty_standing(dipping):
    mind, _sock, _eco, hook = dipping
    mind.step([_far(1)])
    hook._pulse_cycle()
    assert hook._novelty == 1.0
    hook.take_bucket(types.SimpleNamespace(dip=lambda _c: 1 / 0))
    hook._pulse_cycle()
    assert hook._novelty is None


# ---------------------------------------------------------------- what is said

def test_a_node_without_a_direction_and_one_the_core_refuses_are_counted(dipping):
    mind, _sock, _eco, hook = dipping
    mind.step([_far(1), None, np.ones(5, np.float32), np.full(DIM, np.nan, np.float32)])
    hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["learned"], f["no_direction"], f["refused"]) == (1, 1, 2) and f["last_refusal"]


def test_a_dip_that_raises_is_said_and_the_pulse_goes_on(rig, tmp_path, caplog):
    _sock, eco, hook = rig
    hook.take_bucket(types.SimpleNamespace(dip=lambda _c: 1 / 0))
    _learn(eco, 1)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    assert hook.intake_figures()["dip_failures"] == 2 and len(_errors(caplog)) == 1 and "ZeroDivisionError" in caplog.text
    assert own._on_disk(tmp_path)[0] == 1, "the save after it ran"


def test_without_a_body_it_learns_all_the_same(dipping):
    mind, _sock, _eco, hook = dipping
    hook._engine._socket_manager = own._Sockets(None)
    mind.step([_far(1), _far(2)])
    hook._pulse_cycle()
    f = hook.intake_figures()
    assert (f["learned"], f["pulses_rows_waited_for_a_body"], f["dip_failures"]) == (2, 1, 0)


def test_the_rows_wait_for_a_body_and_go_to_the_one_that_comes_and_to_the_one_that_replaces_it(dipping):
    """Review 8, medium 1. No step and no learning is needed for it."""
    from core.proto_brain_socket import ProtoUniBrainSocket
    mind, first, _eco, hook = dipping
    hook._engine._socket_manager = own._Sockets(None)
    mind.step([_far(1), _far(2)])
    hook._pulse_cycle(), hook._pulse_cycle()
    assert hook.intake_figures()["pulses_rows_waited_for_a_body"] == 2
    hook._engine._socket_manager = own._Sockets(first)
    assert hook._mind_status()["rows_owed_to_the_body"] is True and hook._mind_status()["rows_waiting_for_the_encoder"] == 0
    hook._pulse_cycle()                                               # a dip that learned nothing
    st = hook._mind_status()
    assert (st["rows_owed_to_the_body"], st["rows_waiting_for_the_encoder"]) == (False, 2) and "socket_status_error" not in st
    assert first._take_own_rows()[1] == 2 and hook._mind_status()["rows_waiting_for_the_encoder"] == 0
    hook._pulse_cycle()
    assert first._take_own_rows() is None, "given once"
    second = ProtoUniBrainSocket()
    hook._engine._socket_manager = own._Sockets(second)
    hook._pulse_cycle()
    assert second._take_own_rows()[1] == 2 and first._take_own_rows() is None
    alive = weakref.ref(second)
    del second
    hook._engine._socket_manager = own._Sockets(None)
    gc.collect()
    assert alive() is None, "a body that was shed is not kept by this"


def test_a_fill_that_fails_leaves_the_rows_owed(dipping, caplog):
    mind, sock, _eco, hook = dipping
    real, sock.rows_to_fill = sock.rows_to_fill, lambda: np.zeros((3, 3))   # an array the core refuses
    mind.step([_far(1)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert len(_errors(caplog)) == 1 and hook.intake_figures()["learned"] == 1 and sock._take_own_rows() is None
    sock.rows_to_fill = real
    hook._pulse_cycle()                                               # nothing new was learned
    assert sock._take_own_rows()[1] == 1


def test_rows_that_are_owed_reach_the_body_while_every_dip_fails(dipping, caplog):
    """(D) The dip learned, no body was there; then one comes and the dips begin to fail."""
    mind, sock, eco, hook = dipping
    hook._engine._socket_manager = own._Sockets(None)
    mind.step([_far(1), _far(2)])
    hook._pulse_cycle()
    hook.take_bucket(types.SimpleNamespace(dip=lambda _c: 1 / 0))
    hook._engine._socket_manager = own._Sockets(sock)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
        assert sock._take_own_rows()[1] == 2
        hook._pulse_cycle(), hook._pulse_cycle()
    f = hook.intake_figures()
    assert sock._take_own_rows() is None and (f["dip_failures"], f["row_failures"]) == (3, 0), "given once"


def test_a_rim_that_is_no_longer_whole_keeps_owed_rows_back(dipping):
    """(D) as for a dip."""
    mind, sock, _eco, hook = dipping
    mind.step([_far(1)])
    hook._pulse_cycle()
    sock._take_own_rows()
    real, hook._rows_owed = hook._bound, True

    class Short:
        rim = staticmethod(lambda: (22, 21))
        encoder_rows = staticmethod(lambda _a: pytest.fail("the encoder's read was made"))
    hook._bound = Short()
    hook._rows_for_the_body()
    assert hook._rows_owed is True and hook._dip_counts["row_failures"] == 0
    hook._bound = real
    hook._rows_for_the_body()
    assert sock._take_own_rows()[1] == 1


def test_a_body_that_comes_before_elmer_knows_anything_gets_no_news(dipping):
    _mind, sock, _eco, hook = dipping
    hook._pulse_cycle()
    assert sock._take_own_rows() is None and hook.intake_figures()["dip_failures"] == 0


def test_the_pulses_before_the_hand_over_say_nothing_and_a_host_that_gives_none_is_one_error(dipping, caplog):
    """Review 8, 1 and 6. The pulse starts with the hook; the host speaks later."""
    mind, _sock, _eco, hook = dipping
    (bucket, _), hook._intake = hook._intake, (None, "")
    with caplog.at_level(logging.INFO, logger=elmer_hook.logger.name):
        mind.step([_far(1)])
        hook._pulse_cycle(), hook._pulse_cycle()
        assert _errors(caplog) == [] and "dips" not in hook.intake_figures()
        hook.no_bucket("RuntimeError: the switch is off")
        for _ in range(3):
            hook._pulse_cycle()
    assert _errors(caplog) == ["Elmer takes NOTHING from the mind in this run: its host gave it no bucket: RuntimeError: the switch is off"]
    hook.take_bucket(bucket)
    hook._pulse_cycle()
    assert hook.intake_figures()["learned"] == 1, "what fired since the bucket was made"


def test_the_bucket_and_the_reason_for_none_change_together_both_ways(dipping, caplog):
    """(C)"""
    mind, _sock, _eco, hook = dipping
    told = lambda: (hook._mind_status()["has_a_bucket"], hook._mind_status()["why_no_bucket"])  # noqa: E731
    mind.step([_far(1)])
    hook._pulse_cycle()
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook.no_bucket("the table was lost")                          # it had one
        mind.step([_far(2)])
        hook._pulse_cycle(), hook._pulse_cycle()
        assert hook.intake_figures()["dips"] == 1 and told() == (False, "the table was lost") and len(_errors(caplog)) == 1
        hook.take_bucket(mind.bucket())
        mind.step([_far(3)])
        hook._pulse_cycle()
        assert hook.intake_figures()["dips"] == 2 and hook.intake_figures()["learned"] == 2 and told() == (True, "")
        hook.no_bucket("the table was lost")
        hook._pulse_cycle()
    assert len(_errors(caplog)) == 2, "a second time it is said again"


def test_a_pulse_goes_on_with_the_state_it_read(rig, caplog):
    """(C) The host takes the bucket away in the middle of a dip: this pulse ends with the one it read, the next has none."""
    _sock, _eco, hook = rig
    hook.take_bucket(types.SimpleNamespace(dip=lambda _c: hook.no_bucket("gone") or dict(learned=0, new=0, rim_whole=False, busy=True)))
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
        assert _errors(caplog) == [] and hook.intake_figures()["dip_failures"] == 0
        hook._pulse_cycle()
    assert len(_errors(caplog)) == 1 and "gone" in _errors(caplog)[0]


def test_a_host_that_gives_no_bucket_gets_no_line_and_no_dip(rig, caplog):
    _sock, _eco, hook = rig
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert caplog.text == "" and hook._mind_status()["has_a_bucket"] is False and "dips" not in hook.intake_figures()


@pytest.mark.parametrize("missing", elmer_hook._CORE_METHODS)
def test_a_core_without_one_of_the_methods_is_said_once_by_its_name(rig, caplog, missing):
    _sock, eco, hook = rig
    eco._ng._core = types.SimpleNamespace(**{m: (lambda *a: None) for m in elmer_hook._CORE_METHODS if m != missing})
    hook.take_bucket(object())
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        for _ in range(3):
            hook._dip_into_the_mind()
    said = _errors(caplog)
    assert len(said) == 1 and "has no %s " % missing in said[0] and hook.intake_figures()["pulses_without_a_core"] == 3


def test_a_substrate_not_on_the_rust_core_takes_nothing_and_says_it_once(rig, monkeypatch, tmp_path, caplog):
    _sock, _eco, _hook = rig
    monkeypatch.setenv("NG_LITE_RUST_CORE", "0")
    NGEcosystem.reset_instance("elmer")
    eco = own._make_instance(tmp_path / "py")
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook = own._make_hook(eco, None)
        hook.take_bucket(object())
        for _ in range(3):
            hook._pulse_cycle()
    said = _errors(caplog)
    assert len(said) == 1 and "takes NOTHING from the mind" in said[0] and "NG_LITE_RUST_CORE" in said[0]


def test_the_path_to_the_core_and_its_methods_stand():
    """Fails when the vendored ng_ecosystem.py / ng_lite.py or the wheel changes what Elmer reads."""
    assert all(callable(getattr(ng_tract._NGLiteCore, n, None)) for n in elmer_hook._CORE_METHODS)
    assert "self._ng = NGLite(" in open(os.path.join(ROOT, "ng_ecosystem.py")).read()
    assert "self._core = NGLiteCore(" in open(os.path.join(ROOT, "ng_lite.py")).read()


# ---------------------------------------------------------------- beside a mind that goes on, and the stop

def test_dips_beside_a_mind_that_steps_meet_every_node_and_the_stop_saves_what_the_last_one_taught(dipping, tmp_path):
    mind, _sock, eco, hook = dipping
    hook._resting_interval = 0.02
    hook._pulse_thread = threading.Thread(target=hook._pulse_loop, daemon=True)
    hook._pulse_thread.start()
    for k in range(40):
        mind.step([_far(k)])
        time.sleep(0.005)
    until = time.monotonic() + 30
    while hook.intake_figures().get("learned", 0) < 40 and time.monotonic() < until:
        time.sleep(0.01)
    hook._engine = own._engine(eco)
    assert hook.stop() is True and not hook._pulse_thread.is_alive()
    f = hook.intake_figures()
    assert f["learned"] == 40 == own._on_disk(tmp_path)[0] and f["dips"] > 2 and f["dip_failures"] == 0


def test_the_pulse_ends_before_the_host_saves_and_the_stop_comes_later(dipping, tmp_path):
    """Review 8, high 1: once stop_pulse() has answered True, the mind can step on and no dip comes."""
    mind, _sock, eco, hook = dipping
    hook._resting_interval = 0.01
    hook._pulse_thread = threading.Thread(target=hook._pulse_loop, daemon=True)
    hook._pulse_thread.start()
    mind.step([_far(1)])
    until = time.monotonic() + 30
    while hook.intake_figures().get("learned", 0) < 1 and time.monotonic() < until:
        time.sleep(0.005)
    assert hook.stop_pulse(10.0) is True
    dips = hook.intake_figures()["dips"]
    mind.step([_far(2)])
    time.sleep(0.1)
    assert hook.intake_figures()["dips"] == dips and own._on_disk(tmp_path)[0] == 1 and hook._started, "saved by its own last cycle; nothing torn down"
    hook._engine = own._engine(eco)
    assert hook.stop() is True and hook._engine.did == ["switcher", "unload"]


def test_a_pulse_that_hangs_is_not_said_to_have_ended(rig):
    _sock, _eco, hook = rig
    go = threading.Event()
    hook._pulse_thread = threading.Thread(target=lambda: go.wait(30), daemon=True)
    hook._pulse_thread.start()
    t0 = time.monotonic()
    assert hook.stop_pulse(0.2) is False and time.monotonic() - t0 < 2.0
    go.set()
