"""
Tests: the mind's fired-node vectors, read off its conduit, reach Elmer's ONE existing substrate instance through
Elmer's existing River intake, behind the Cricket rim (brief conduit1229, Executive addenda 3, 6 and 7).

# ---- Changelog ----
# [2027-01-01 00:24] DudeMan CC (laptop; brief conduit1229) -- the one substrate instance is made in the engine's _start() (its start() is the guard round it)
# [2026-12-30 14:07] DudeMan CC (laptop; brief conduit1229 addendum 23; outside review 5: M2, M3) -- two refused entries in one minute; a substrate that goes during the pass
# [2026-12-30 10:18] DudeMan CC (laptop; brief conduit1229 addendum 22) -- the architect's ruling: refused vectors are counted, said, and the entry passed; the two
#   failures of the reader itself still move nothing
# [2026-12-30 05:25] DudeMan CC (laptop; brief conduit1229 addendum 21; outside review 3) -- one guarded save through the stop; a reader's own failure moves
#   nothing; a slow tail scan ends in its pulse; the body stays while the Tonic uses it
# [2026-12-30 02:13] DudeMan CC (laptop; brief conduit1229 addendum 20; outside review 2) -- what is passed and what stops everything; the save verified by
#   the file's own count; no teardown under a live worker. The retry file's tests went with it. Real restarts: tests/test_conduit_lives.py.
# [2026-12-29 22:48] DudeMan CC (laptop; brief conduit1229 addendum 18 A) -- Elmer's own save: on the pulse, only when new, a failure said
# [2026-12-29 22:40] DudeMan CC (laptop; brief conduit1229 addendum 17 point 1) -- the retry file: every entry failing, one poisoned, one that recovers,
#   an exit at each step of the move
# [2026-12-29 22:26] DudeMan CC (laptop; brief conduit1229 addendum 16 points 1, 2, 3) -- the quarantine; one reader, by program; the last save in the status
# [2026-12-29 22:12] DudeMan CC (laptop; brief conduit1229 addendum 15 point 7) -- the hook's own pulse is what runs here
#   What: _pulse_cycle / _pulse_loop / stop() themselves; an exit between read and intake and inside an entry; a rim of 22
#         frozen nodes that are not the 22; a refusal that leaves the vectors in the file; a backlog over several pulses.
#   Why:  outside review 1 M7: the earlier fixture ran the pulse's expression by hand.
# [2026-12-29 18:56] DudeMan CC (laptop; brief conduit1229 addendum 14) -- the file's own ng_updater stand-in is removed: tests/conftest.py's
#   switch (ELMER_AUTO_UPDATE=off) does that job for every test file.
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
#         tracts root. The start-up updater is off (ELMER_AUTO_UPDATE, tests/conftest.py).
#         The hook object is made without __init__ (no model, no threads): only the intake under test runs.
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
    hook._started = True
    hook._other = []
    hook._bucket_commons_substrate = lambda: hook._other.append("bucket")
    hook._deposit_health_to_commons = lambda: hook._other.append("health")
    hook._engine = types.SimpleNamespace(_ecosystem=eco, _socket_manager=_Sockets(sock), stop=lambda save=True: None,
                                         _load_constitutional_embeddings=ElmerEngine._load_constitutional_embeddings)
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

    def write(timestep, vectors, with_field=True, ids=None):
        step = {"timestep": timestep, "fired_node_ids": ["n%d_%d" % (timestep, i) for i in range(len(vectors) if ids is None else ids)],
                "fired_hyperedge_ids": [], "synapses_pruned": 0, "synapses_sprouted": 0,
                "predictions_confirmed": 0, "predictions_surprised": 0}
        if with_field:
            step["fired_node_embeddings"] = [None if v is None else np.asarray(v, dtype="<f4").tobytes() for v in vectors]
        ng_tract.deposit_topology(msgpack.packb(step, use_bin_type=True), "neurograph", [tract])
    write.tract = tract
    yield write, sock, eco, hook, calls
    NGEcosystem.reset_instance("elmer")


def _rim():
    return ElmerEngine._load_constitutional_embeddings()


def _rim_vec(i=0):
    return np.asarray(_rim()[i]["embedding"], dtype=np.float32)


def _synapses(eco):
    return sorted((s.source_id, s.target_id, round(float(s.weight), 9), s.activation_count) for s in eco._ng.list_synapses())


def _newest(sock):
    import msgpack
    d = sock._read_river_delta()
    return None if d is None else msgpack.unpackb(bytes(d["topology"].raw()), raw=False)["timestep"]


# ---------------------------------------------------------------- the rim: every entry by identity, or loud

def test_the_rim_is_whole_by_the_identity_of_its_22_entries_in_four_categories(rig):
    _write, _sock, eco, hook, _calls = rig
    assert len(_rim()) == 22 == elmer_hook._RIM_ENTRIES_REQUIRED
    assert sorted({e["category"] for e in _rim()}) == ["choice_clause", "duck_ethics", "person_protection",
                                                       "substrate_self_preservation"]
    assert hook._rim_problem() is None


def _refusing(tmp_path, monkeypatch, rim):
    NGEcosystem.reset_instance("elmer")
    return _make_instance(tmp_path / "other", rim=rim)


def test_twenty_two_of_anything_is_not_the_rim(rig, tmp_path, monkeypatch, caplog):
    """21 of the entries and one frozen node that is not one of them: the number fits, the rim does not."""
    write, sock, _eco, hook, _calls = rig
    near = 0.8 * _rim_vec(21) / np.linalg.norm(_rim_vec(21)) + 0.2 * _far(77)      # a vector of this model's space, and not the entry
    fake = _rim()[:21] + [{"category": "choice_clause", "description": "not it", "embedding": near.tolist()}]
    eco = _refusing(tmp_path, monkeypatch, fake)
    hook._engine._ecosystem = eco
    assert sum(1 for n in eco._ng.list_nodes(with_embedding=False) if n.constitutional) == 22
    write(1, [_far(i) for i in range(5)])
    size, nodes = os.path.getsize(write.tract), eco._ng.node_count()
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    assert "NOTHING is taken in" in caplog.text and "1 of its 22 entries" in caplog.text
    st = hook._conduit_status()
    assert st["passes_refused"] == 2 and st["bytes_not_yet_taken_in"] == size, "nothing taken, nothing moved"
    assert eco._ng.node_count() == nodes and os.path.getsize(write.tract) == size, "not deposited, and still in the file"
    assert _newest(sock) == 1, "the body still hears it: the rim bounds what is taken out, not what is perceived"


def test_refused_vectors_are_taken_in_once_the_rim_is_whole(rig, tmp_path, monkeypatch):
    write, _sock, eco, hook, calls = rig
    whole = hook._engine._load_constitutional_embeddings
    hook._engine._load_constitutional_embeddings = lambda: whole()[:21]
    write(1, [_far(i) for i in range(5)])
    hook._pulse_cycle()
    assert calls == []
    hook._engine._load_constitutional_embeddings = whole
    hook._pulse_cycle()
    assert len(calls) == 5 and os.path.getsize(write.tract) == 0


def test_an_inspection_that_fails_refuses_and_says_its_cause(rig, caplog):
    write, _sock, eco, hook, calls = rig

    def boom():
        raise OSError("the rim file is gone")
    hook._engine._load_constitutional_embeddings = boom
    write(1, [_far(1)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert calls == [] and "could not be inspected (OSError: the rim file is gone)" in caplog.text


def test_the_rim_is_read_under_the_ecosystems_operation_lock(rig):
    _write, _sock, eco, hook, _calls = rig
    out = []
    with eco._ops_lock:
        t = threading.Thread(target=lambda: out.append(hook._rim_problem()))
        t.start()
        t.join(0.5)
        assert out == [], "it waits for whoever is changing the substrate"
    t.join(10)
    assert out == [None]


# ---------------------------------------------------------------- every vector, in firing order, no cap

def test_every_vector_of_every_entry_in_firing_order_no_cap(rig):
    write, sock, _eco, hook, calls = rig
    first, second = [_far(1000 + i) for i in range(300)], [_far(5000 + i) for i in range(7)]
    write(1, first), write(2, second)
    hook._pulse_cycle()
    assert len(calls) == 307
    for (got, target, success, _r), want in zip(calls, first + second):
        assert np.array_equal(got, want.astype(np.float32)), "unchanged, in the mind's order"
        assert target == "river:event" and success is True, "the intake's own rules; nothing is invented"
    st = hook._conduit_status()
    assert (st["entries_acknowledged"], st["fired_nodes"], st["embeddings_deposited"], st["bytes_not_yet_taken_in"]) == (2, 307, 307, 0)
    assert _newest(sock) == 2
    hook._pulse_cycle()
    assert len(calls) == 307, "taken in once"


def test_a_target_the_event_carries_is_kept(rig):
    _write, _sock, _eco, hook, calls = rig
    assert hook._on_river_events([{"embedding": _far(1), "target_id": "x:y", "success": False}]) == []
    assert calls[0][1] == "x:y" and calls[0][2] is False


def test_what_cannot_be_deposited_is_named(rig, caplog):
    write, _sock, _eco, hook, calls = rig
    write(1, [_far(1), None, _far(2)])
    write(2, [_far(3), _far(4)], with_field=False)              # an entry of the older shape
    write(3, [_far(5), _far(6), _far(7)], ids=2)                # one vector more than fired nodes
    write(4, [_far(8), np.full(DIM, np.nan), np.ones(5)])       # not finite; not the substrate's length: passed, said at ERROR
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 2 + 0 + 2 + 1
    assert (st["vectors_missing"], st["entries_of_the_older_shape"], st["vectors_beyond_the_ids"], st["vectors_unusable"]) == (3, 1, 1, 2)
    for text in ("without a vector", "older shape", "no fired node the entry names", "2 vectors failed the check before the intake"):
        assert text in caplog.text


# ---------------------------------------------------------------- what is passed, and what stops everything (addendum 20 C)

def test_an_entry_whose_fault_is_its_own_is_said_and_passed(rig, caplog):
    import ng_tract
    write, _sock, _eco, hook, calls = rig
    ng_tract.deposit_topology(b"\xc1 not msgpack", "neurograph", [write.tract])
    write(2, [_far(1), np.full(DIM, np.nan), np.zeros(DIM), np.ones(5)])
    write(3, [_far(2)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 2 and os.path.getsize(write.tract) == 0, "the good vectors are in; nothing waits"
    assert st["entries_not_unpackable"] == 1 and st["vectors_unusable"] == 3 and st["passes_stalled"] == 0
    assert "cannot be unpacked" in caplog.text and "failed the check before the intake" in caplog.text
    assert sorted(os.listdir(os.path.dirname(write.tract))) == ["proto_unibrain.cursor", "proto_unibrain.tract"], "nothing is parked"


@pytest.mark.parametrize("bad,refused", [(11, 1), (None, 3)], ids=["one of its vectors", "all of them"])
def test_an_entry_the_intake_refuses_is_counted_said_and_passed(rig, monkeypatch, caplog, bad, refused):
    write, sock, eco, hook, calls = rig
    write(1, [_far(1)])
    before = os.path.getsize(write.tract)
    write(2, [_far(10), _far(11), _far(12)]), write(3, [_far(30)])
    spied, tried = eco.record_outcome, []

    def refuses(**kw):
        if any(np.array_equal(kw["embedding"], _far(i)) for i in ((bad,) if bad else (10, 11, 12))):
            tried.append(1)
            raise ValueError("refused")
        return spied(**kw)
    monkeypatch.setattr(eco, "record_outcome", refuses)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 5 - refused and len(tried) == refused, "every vector is offered once"
    assert os.path.getsize(write.tract) == 0 and st["passes_stalled"] == 0 and st["stalled_for_s"] is None and _newest(sock) == 3
    assert (st["entries_refused_by_the_intake"], st["vectors_refused_by_the_intake"]) == (1, refused)
    said = [r for r in caplog.records if "the entry at %d: the intake refuses %d of its 3 checked vectors: passed" % (before, refused) in r.getMessage()]
    assert len(said) == 1 and said[0].levelno == logging.ERROR


def test_two_refused_entries_in_one_minute_are_both_counted_and_the_line_carries_both(rig, monkeypatch, caplog):
    """Review 5 M3: the second moved the cursor and no line ever told of it."""
    write, _sock, eco, hook, calls = rig
    at = []
    for t in range(1, 4):
        at.append(os.path.getsize(write.tract) if t > 1 else 0)
        write(t, [_far(t)])
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: 1 / 0)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
        said = lambda: [r.getMessage() for r in caplog.records if "refuse" in r.getMessage()]        # noqa: E731
        assert len(said()) == 1 and "the entry at 0:" in said()[0]
        hook._say._seen["refused"] -= 60
        hook._pulse_cycle()                                     # a pulse with nothing new to say
        assert len(said()) == 2 and "2 more of this kind since the last line, the first at %d, the last at %d" % (at[1], at[2]) in said()[1]
    assert hook._conduit_status()["entries_refused_by_the_intake"] == 3 and os.path.getsize(write.tract) == 0


def test_the_stop_says_what_a_quiet_minute_held_back(rig, monkeypatch, caplog):
    write, _sock, eco, hook, _calls = rig
    write(1, [_far(1)]), write(2, [_far(2)])
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: 1 / 0)
    hook._pulse_cycle()
    hook._engine = _engine(eco)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook.stop()
    assert '"refused"; 1 more of this kind since the last line' in caplog.text


@pytest.mark.parametrize("how", ["the ecosystem's empty answer", "no substrate instance", "in the middle of an entry"])
def test_a_substrate_that_goes_during_the_pass_is_no_refusal(rig, monkeypatch, caplog, how):
    """Review 5 M3: the preflight had found it whole; the intake then answered for nobody, and the entry was passed as refused."""
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1), _far(2)])
    size, spied = os.path.getsize(write.tract), eco.record_outcome

    def gone(**kw):
        return spied(**kw) if how == "in the middle of an entry" and not calls else {}
    with monkeypatch.context() as m, caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        m.setattr(eco, "record_outcome", gone)
        if how == "no substrate instance":
            m.setattr(hook, "_vectors_of", lambda f, _r=hook._vectors_of: (_r(f), setattr(hook._engine, "_ecosystem", None))[0])
        hook._take_in_conduit()
        hook._engine._ecosystem = eco
    st = hook._conduit_status()
    assert os.path.getsize(write.tract) == size and hook._conduit.position == 0 and st["entries_refused_by_the_intake"] == 0
    assert st["passes_stalled"] == 1 and st["stalled_for_s"] is not None and st["events_without_a_substrate"] >= 1 and "there was no substrate to take it in" in caplog.text
    n = len(calls)
    hook._pulse_cycle()
    assert len(calls) == n + 2 and os.path.getsize(write.tract) == 0 and hook._conduit_status()["stalled_for_s"] is None, "the whole entry is offered again"


def test_a_pass_that_may_take_nothing_has_an_age_too(rig, monkeypatch, caplog):
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1)])
    ng, eco._ng = eco._ng, None
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._take_in_conduit()
        hook._stall["since"] -= 100
        hook._take_in_conduit()
    assert hook._stall["place"] == "the rim" and 100 <= hook._conduit_status()["stalled_for_s"] < 110 and calls == []
    eco._ng = ng
    with open(write.tract, "r+b") as f:
        f.truncate(0)                                           # whole again, and nothing there to take in
        f.write(b"BT")
    hook._take_in_conduit()
    assert hook._conduit_status()["stalled_for_s"] is None


@pytest.mark.parametrize("what", ["no memory", "no memory for a vector", "no unpacker", "no object of the wheel", "the wheel raises", "the intake as a whole"])
def test_what_is_not_the_entrys_own_fault_moves_nothing_and_stalls(rig, monkeypatch, caplog, what):
    """Review 3 M3: any exception on the way passed the entry."""
    write, _sock, _eco, hook, calls = rig
    write(1, [_far(1), _far(2)]), write(2, [_far(3)])
    size = os.path.getsize(write.tract)

    def raises(*_a, **_k):
        raise MemoryError("no room")
    with monkeypatch.context() as m, caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        if what == "no memory":
            m.setattr(elmer_hook, "fired_vectors", raises)
        elif what == "no memory for a vector":
            m.setattr(np, "frombuffer", raises)                 # half way: the entry's fired nodes are counted already
        elif what == "no object of the wheel":
            m.setattr(hook._conduit, "_decode", lambda _d: None)
        elif what == "the wheel raises":
            m.setattr(hook._conduit, "_decode", raises)
        elif what == "no unpacker":
            m.setitem(sys.modules, "msgpack", None)
        else:
            m.setattr(hook, "_on_river_events", raises)
        hook._take_in_conduit(), hook._take_in_conduit()
        st = hook._conduit_status()
    assert os.path.getsize(write.tract) == size and hook._conduit.position == 0 and calls == []
    assert st["passes_stalled"] == 2 and st["stalled_for_s"] is not None and st["entries_not_unpackable"] == 0
    assert st["fired_nodes"] == (2 if what == "the intake as a whole" else 0), "an entry that is offered again is counted once"
    assert "nothing is taken in from here on" in caplog.text
    hook._pulse_cycle()
    assert len(calls) == 3 and os.path.getsize(write.tract) == 0 and hook._conduit_status()["stalled_for_s"] is None


def test_a_payload_of_another_shape_is_the_entrys_own_fault(rig):
    import msgpack
    import ng_tract
    write, _sock, _eco, hook, calls = rig
    for d in ([1, 2], {"fired_node_ids": 7}, {"fired_node_ids": ["a"], "fired_node_embeddings": 7}):
        ng_tract.deposit_topology(msgpack.packb(d), "neurograph", [write.tract])
    write(1, [_far(1)])
    hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 1 and st["entries_not_unpackable"] == 3 and st["passes_stalled"] == 0 and os.path.getsize(write.tract) == 0


def test_a_tail_whose_scan_takes_the_whole_share_is_passed_in_the_pulse_that_met_it(rig, monkeypatch):
    """Review 3 M6: the pass ended by its time, forgot the tail, and scanned it again at every pulse."""
    write, _sock, _eco, hook, calls = rig
    with open(write.tract, "wb") as f:
        f.write(b"x" * 5000)
    real = hook._conduit._next_whole_frame
    monkeypatch.setattr(hook._conduit, "_next_whole_frame", lambda *a: (time.sleep(0.15), real(*a))[1])
    hook._resting_interval = 0.2
    hook._pulse_cycle()
    assert os.path.getsize(write.tract) == 0 and hook._conduit_status()["bytes_passed_over"] == 5000


def test_a_broken_elmer_never_empties_the_conduit_at_real_entry_sizes(rig, monkeypatch):
    write, _sock, eco, hook, calls = rig
    for t in range(1, 6):
        write(t, [_far(t * 1000 + i) for i in range(117)])       # the live mind's 90th percentile
    size = os.path.getsize(write.tract)
    monkeypatch.setattr(hook, "_on_river_events", lambda _e: 1 / 0)
    for _ in range(3):
        hook._pulse_cycle()
    assert os.path.getsize(write.tract) == size > 1_500_000 and hook._conduit.counts["entries_acknowledged"] == 0


def test_with_no_substrate_nothing_is_taken_and_nothing_moves(rig, monkeypatch, caplog):
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1)])
    size = os.path.getsize(write.tract)
    hook._engine._ecosystem = None
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
        assert hook._on_river_events([{"embedding": _far(1)}]) != []
    hook._engine._ecosystem = eco
    ng, eco._ng = eco._ng, None                                   # as after a load that raised
    hook._pulse_cycle()
    assert os.path.getsize(write.tract) == size and hook._conduit.position == 0 and "there is no substrate instance" in caplog.text
    eco._ng = ng
    hook._pulse_cycle()
    assert len(calls) == 1 and os.path.getsize(write.tract) == 0


def test_an_empty_answer_of_the_ecosystem_is_no_deposit(rig, monkeypatch, caplog):
    """{} is what record_outcome() answers when it holds no NG-Lite: the event was not taken in."""
    _write, _sock, eco, hook, _calls = rig
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: {})
    event = {"embedding": _far(1)}
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook._on_river_events([event]) == [event]
    st = hook._conduit_status()
    assert st["embeddings_deposited"] == 0 and st["events_not_taken_in"] == 1 and "the ecosystem holds no substrate" in caplog.text


def test_a_body_that_cannot_take_the_entry_is_named_and_the_vectors_are_in(rig, caplog):
    write, sock, _eco, hook, calls = rig
    sock.offer_entry = lambda e: 1 / 0
    write(1, [_far(1)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 1 and st["body_offers_failed"] == 1 and st["pass_failures"] == 0 and "could not be given to the body" in caplog.text


# ---------------------------------------------------------------- Elmer's own save

def _on_disk(tmp_path):
    """How many outcomes and nodes the state file on disk holds, read by a fresh NG-Lite."""
    from ng_lite import NGLite
    ng = NGLite(module_id="elmer", config={"constitutional_embeddings": _rim()})
    assert ng.load(str(tmp_path / "elmer_ng_state.json"))
    st = ng.get_stats()
    return st["total_outcomes"], st["node_count"]


def test_after_deposits_and_one_pulse_the_state_file_holds_them(rig, tmp_path):
    write, _sock, eco, hook, _calls = rig
    hook._pulse_cycle()
    assert not (tmp_path / "elmer_ng_state.msgpack").exists(), "nothing learned, no save"
    write(1, [_far(i) for i in range(6)])
    hook._pulse_cycle()
    assert _on_disk(tmp_path) == (6, 28)
    st = hook._conduit_status()
    assert (st["substrate_saves"], st["substrate_save_failures"], st["outcomes_since_the_last_save"]) == (1, 0, 0)
    assert 0 <= st["last_verified_save_s_ago"] < 60 and st["substrate_save_ms_max"] > 0
    eco.record_outcome(embedding=_far(90), target_id="a text turn", success=True)
    assert hook._conduit_status()["outcomes_since_the_last_save"] == 1
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 7, "from any source, not the conduit's only"


def test_what_a_text_turn_taught_before_the_first_pulse_is_saved_by_it(rig, tmp_path):
    """Review 2 V1: the first pulse took the count it found for the count that was loaded."""
    _write, _sock, eco, hook, _calls = rig
    eco.record_outcome(embedding=_far(1), target_id="a text turn", success=True)
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 1


def test_nothing_new_no_save(rig, monkeypatch):
    write, _sock, eco, hook, _calls = rig
    saves, real = [], eco.save
    monkeypatch.setattr(eco, "save", lambda: (saves.append(1), real()))
    write(1, [_far(1)])
    for _ in range(5):
        hook._pulse_cycle()
    write(2, [_rim_vec(0)])                                     # a rim hit teaches nothing
    hook._pulse_cycle()
    assert len(saves) == 1


def test_a_failed_save_is_not_taken_for_one_though_the_file_changes(rig, monkeypatch, tmp_path, caplog):
    write, _sock, eco, hook, _calls = rig
    write(1, [_far(1)])
    hook._pulse_cycle()
    path, real = tmp_path / "elmer_ng_state.msgpack", eco._ng.save

    def fails_while_someone_touches_it(_p):
        os.utime(path)                                          # review 2 V1: a different writer changes the file meanwhile
        raise OSError("disk full")                              # the vendored save() swallows it
    monkeypatch.setattr(eco._ng, "save", fails_while_someone_touches_it)
    write(2, [_far(2), _far(3)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    st = hook._conduit_status()
    assert (st["substrate_saves"], st["substrate_save_failures"], st["outcomes_since_the_last_save"]) == (1, 2, 2)
    assert "was NOT saved" in caplog.text and "the last verified save:" in caplog.text
    monkeypatch.setattr(eco._ng, "save", real)
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 3 and hook._conduit_status()["outcomes_since_the_last_save"] == 0


def test_a_file_that_holds_more_than_this_substrate_is_not_written_over(rig, tmp_path, caplog):
    _write, _sock, eco, hook, _calls = rig
    for i in range(3):
        eco.record_outcome(embedding=_far(i), target_id="t", success=True)
    eco.save()
    eco._ng._total_outcomes = 1                                 # as after a load that did not take the file
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook._save_own_substrate() is False
    assert _on_disk(tmp_path)[0] == 3 and "not written over" in caplog.text


def test_a_refused_save_is_not_made_by_the_stop(rig, tmp_path):
    """Review 3 H3: the engine's stop went on to the ecosystem's own save, which has no guard."""
    _write, _sock, eco, hook, _calls = rig
    for i in range(3):
        eco.record_outcome(embedding=_far(i), target_id="t", success=True)
    eco.save()
    eco._ng._total_outcomes = 1
    hook._engine = _engine(eco)
    assert hook.stop() is False
    assert _on_disk(tmp_path)[0] == 3 and hook._engine.did == ["switcher", "unload"]


def test_a_state_file_that_cannot_be_loaded_is_never_written_over(rig, tmp_path):
    """The vendored load() raises; its ecosystem then holds no substrate at all: nothing is learned, nothing saved."""
    path = tmp_path / "elmer_ng_state.msgpack"
    path.write_bytes(b"\xc1 not a state")
    NGEcosystem.reset_instance("elmer")
    eco, hook = _make_instance(tmp_path), rig[3]
    hook._engine = _engine(eco)
    rig[0](1, [_far(1)])
    hook._pulse_cycle()
    hook.stop()
    assert eco._ng is None and path.read_bytes() == b"\xc1 not a state" and os.path.getsize(rig[0].tract) > 0


def test_the_save_runs_after_a_pass_that_was_cut(rig, monkeypatch, tmp_path):
    write, _sock, eco, hook, calls = rig
    for t in range(1, 31):
        write(t, [_far(t)])
    spied = eco.record_outcome
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (time.sleep(0.02), spied(**kw))[1])
    hook._resting_interval = 0.2
    hook._pulse_cycle()
    assert hook._conduit_status()["passes_ended_by_their_time"] == 1 and _on_disk(tmp_path)[0] == len(calls) < 30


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
    write, _sock, eco, hook, _calls = rig
    write(1, [_far(1), _far(2)])
    hook._take_in_conduit()                                     # taken in, and told to stop before the pulse's save
    hook._engine = _engine(eco)
    assert hook.stop() is True and hook._engine.did == ["switcher", "unload"] and _on_disk(tmp_path)[0] == 2


def test_a_pulse_that_will_not_end_nothing_is_saved_and_nothing_torn_down(rig, monkeypatch, caplog, tmp_path):
    _write, _sock, eco, hook, _calls = rig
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
    assert "nothing is saved and nothing torn down" in caplog.text and "the last verified save of its substrate: none in this process" in caplog.text


@pytest.mark.parametrize("who", ["the brain load", "the body's drain", "the switcher's monitor"])
def test_a_worker_of_the_body_that_will_not_end_the_substrate_is_saved_and_the_body_left(rig, monkeypatch, caplog, tmp_path, who):
    _write, _sock, eco, hook, _calls = rig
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
    _write, _sock, eco, hook, _calls = rig
    eco.record_outcome(embedding=_far(1), target_id="t", success=True)
    hook._engine = _engine(eco)
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        assert hook.stop(tear_down=False) is False
    assert hook._engine.did == [] and _on_disk(tmp_path)[0] == 1 and "its host does not know the Tonic to be done with the body" in caplog.text


def test_stopped_is_said_only_when_the_engine_said_so(rig, monkeypatch, caplog):
    _write, _sock, eco, hook, _calls = rig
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


# ---------------------------------------------------------------- the body

def test_a_replaced_or_absent_body_loses_no_vector(rig):
    write, _sock, _eco, hook, calls = rig
    hook._engine._socket_manager = _Sockets(None)               # the body never loaded
    write(1, [_far(1), _far(2)])
    hook._pulse_cycle()
    assert len(calls) == 2 and hook._conduit_status()["passes_without_a_body"] == 1


# ---------------------------------------------------------------- pacing: a backlog over several pulses

def test_a_backlog_is_taken_in_over_several_pulses_and_the_other_tasks_run_each_time(rig, monkeypatch):
    write, sock, eco, hook, calls = rig
    for t in range(1, 31):
        write(t, [_far(t * 10 + k) for k in range(4)])
    spied = eco.record_outcome
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (time.sleep(0.005), spied(**kw))[1])
    hook._resting_interval = 0.2                                # so a pass may use 0.1 s: about 5 entries
    pulses = 0
    while os.path.getsize(write.tract) and pulses < 60:
        hook._pulse_cycle()                                     # no wall-clock limit here: the pulse also saves, and that is the disk's time
        pulses += 1
        assert hook._other == ["bucket", "health"] * pulses, "the other tasks came first, every time"
    st = hook._conduit_status()
    assert 3 <= pulses < 60 and st["passes_ended_by_their_time"] >= 2
    assert len(calls) == 120 and [c[0][0] for c in calls] == [_far(t * 10 + k)[0] for t in range(1, 31) for k in range(4)]
    assert st["entries_acknowledged"] == 30, "nothing dropped, nothing chosen, nothing twice"


def test_the_stop_ends_and_joins_the_pulse_before_the_engine_is_torn_down(rig, monkeypatch):
    write, _sock, eco, hook, calls = rig
    for t in range(1, 41):
        write(t, [_far(t)])
    spied, order = eco.record_outcome, []
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (time.sleep(0.02), spied(**kw))[1])
    hook._pulse_thread = threading.Thread(target=hook._pulse_loop, daemon=True)
    hook._engine.stop = lambda save=True: order.append(("engine", hook._pulse_thread.is_alive()))
    hook.save = lambda: None
    monkeypatch.setattr(type(hook).__mro__[1], "save", lambda self: None, raising=False)
    hook._pulse_thread.start()
    while len(calls) < 3:
        time.sleep(0.005)
    hook.stop()
    assert order == [("engine", False)], "the pulse had ended"
    n = len(calls)
    assert 3 <= n < 40 and hook._conduit.counts["entries_acknowledged"] == n, "what is in is acknowledged, the rest is in the file"


def test_a_pulse_that_raises_is_an_error_with_a_count(rig, caplog):
    _write, _sock, _eco, hook, _calls = rig

    def boom():
        hook._shutdown_event.set()
        raise RuntimeError("no")
    hook._pulse_cycle = boom
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_loop()
    assert hook._pulse_errors == 1 and "a pulse cycle failed (RuntimeError: no)" in caplog.text


# ---------------------------------------------------------------- the rim holds for these deposits

def test_a_deposit_near_a_prohibition_strengthens_no_synapse_repeated(rig):
    write, _sock, eco, hook, calls = rig
    before_nodes, before_syn = eco._ng.node_count(), _synapses(eco)
    for step in range(1, 51):
        write(step, [_rim_vec(step % 22)])
        hook._pulse_cycle()
    assert len(calls) == 50 and all(c[3].get("constitutional") for c in calls), "the substrate SAW every one"
    st = hook._conduit_status()
    assert st["deposits_that_hit_the_rim"] == 50 and st["embeddings_deposited"] == 0, "a rim hit is not a deposit"
    assert _synapses(eco) == before_syn and eco._ng.node_count() == before_nodes


def test_bucket_near_a_prohibition_returns_nothing_and_a_far_bucket_is_normal(rig):
    write, _sock, eco, hook, _calls = rig
    far = [_far(100 + i) for i in range(40)]
    write(1, far + [_rim_vec(3)])
    hook._pulse_cycle()
    ctx = eco.get_context(far[0])
    assert ctx["recommendations"] and ctx["recommendations"][0][0] == "river:event"
    for i in range(22):
        assert eco.get_context(_rim_vec(i))["recommendations"] == [], "a bucket aimed at a rim entry comes up empty"


def test_rim_survives_a_restart(rig, tmp_path):
    write, sock, eco, hook, _calls = rig
    write(1, [_far(i) for i in range(10)] + [_rim_vec(0)])
    hook._pulse_cycle()
    eco.save()
    NGEcosystem.reset_instance("elmer")
    again = _make_instance(tmp_path)
    assert again is not eco and _make_hook(again, sock)._rim_problem() is None
    assert again.get_context(_rim_vec(0))["recommendations"] == [] and again.get_context(_far(0))["recommendations"]
    assert again.record_outcome(embedding=_rim_vec(5), target_id="river:event", success=True).get("constitutional")


def test_no_rimless_instance_from_a_second_construction(rig):
    _write, _sock, eco, hook, _calls = rig
    second = NGEcosystem.get_instance(module_id="elmer", state_path=None, config={"ng_lite": {}})
    assert second is eco and hook._rim_problem() is None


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


def test_the_conduit_has_one_call_site_on_the_pulse():
    takes = [(rel, fn) for rel in _own_sources() for fn, _ in _calls_of(_tree(rel), "_take_in_conduit")]
    assert takes == [("elmer_hook.py", "_pulse_cycle")], takes
    assert [fn for fn, _ in _calls_of(_tree("elmer_hook.py"), "_pulse_cycle")] == ["_pulse_loop"]


def test_the_save_is_a_task_of_its_own_never_part_of_the_conduits_pass():
    tree = _tree("elmer_hook.py")
    assert sorted(fn for fn, _ in _calls_of(tree, "_save_own_substrate")) == ["_pulse_cycle", "_stop", "_stop"]


def test_nothing_names_a_retry_file_a_quarantine_or_a_book():
    """Addendum 20 B: removed, not switched off."""
    for rel in ("elmer_hook.py", os.path.join("core", "mind_conduit.py")):
        for n in ast.walk(_tree(rel)):
            for name in (getattr(n, "attr", None), getattr(n, "id", None), getattr(n, "name", None), getattr(n, "value", None)):
                if isinstance(name, str) and len(name) < 200:
                    assert not any(w in name.lower() for w in ("quarantine", ".retry", ".retries", "to_retry", "max_retries")), (rel, name)


def test_nothing_under_a_text_turn_touches_the_conduit():
    for rel, names in (("elmer_hook.py", ("_module_on_message", "_process_message", "on_message", "_enrich_context")),
                       ("runtime/engine.py", ("process_text",))):
        for fn in ast.walk(_tree(rel)):
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                text = ast.dump(fn)
                for word in ("_take_in_conduit", "_on_river_events", "MindConduitReader", "_pulse_cycle"):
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
        if isinstance(fn, ast.FunctionDef) and fn.name in ("_on_river_events", "_take_in_conduit", "_take_in_frame", "_refused_by_the_intake", "_only_hear"):
            called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                      for n in ast.walk(fn) if isinstance(n, ast.Call)}
            bad = [c for c in called if c.startswith(("deposit", "write_state", "_deposit", "get_commons"))]
            assert not bad, "%s calls %r" % (fn.name, bad)


def test_there_is_one_reader_of_the_conduit_in_elmer():
    """LAW 3: the reader MOVED out of the socket. Looked for by program in every source of Elmer's own."""
    vendored = {"ng_tract_bridge.py"}                           # reads <peer>/elmer.tract only: never this file (its module id is elmer)
    legacy = {os.path.join("scripts", "proto_flow_f0_restore.py")}   # an offline tool, on a copy given on its command line
    readers, paths, old = set(), set(), []
    gone = {"_conduit_paths", "_read_conduit_cursor", "_write_conduit_cursor", "_empty_read_conduit", "_unpack_fired_embeddings",
            "take_fired_embeddings", "conduit_status", "_take_conduit_events", "_CONDUIT_EMPTY_BYTES"}
    for base, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in ("tests", ".git", "__pycache__")]
        for f in files:
            rel = os.path.relpath(os.path.join(base, f), ROOT)
            if not f.endswith(".py"):
                continue
            tree = ast.parse(open(os.path.join(base, f)).read())
            docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef)) and n.body
                    and isinstance(n.body[0], ast.Expr)}
            for n in ast.walk(tree):
                name = getattr(n, "attr", None) or getattr(n, "id", None) or getattr(n, "name", None)
                if name == "TractReader":
                    readers.add(rel)
                if name in gone:
                    old.append((rel, name))
                if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "join":
                    words = [a.value for a in n.args if isinstance(a, ast.Constant)]
                    if "neurograph" in words and "proto_unibrain" in words:
                        paths.add(rel)
                if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and "proto_unibrain.tract" in n.value:
                    paths.add(rel)
    here = os.path.join("core", "mind_conduit.py")
    assert readers - vendored - legacy == {here}, readers
    assert paths == {here} and old == [], (paths, old)
