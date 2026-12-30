"""
Tests: the mind's fired-node vectors, read off its conduit, reach Elmer's ONE existing substrate instance through
Elmer's existing River intake, behind the Cricket rim (brief conduit1229, Executive addenda 3, 6 and 7).

# ---- Changelog ----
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

import core.mind_conduit as elmer_mind_conduit                 # noqa: E402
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
    hook._engine = types.SimpleNamespace(_ecosystem=eco, _socket_manager=_Sockets(sock), stop=lambda: None,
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
    assert "NOT WHOLE" in caplog.text and "1 of its 22 entries" in caplog.text
    st = hook._conduit_status()
    assert st["vectors_refused"] == 5, "counted once, however many pulses it waits"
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
    write(4, [_far(8), np.full(DIM, np.nan), np.ones(5)])       # not finite; not the substrate's length: it waits for its tries
    with caplog.at_level(logging.WARNING, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 2 + 0 + 2 + 1
    assert (st["vectors_missing"], st["entries_of_the_older_shape"], st["vectors_beyond_the_ids"], st["vectors_unusable"]) == (3, 1, 1, 2)
    for text in ("without a vector", "older shape", "no fired node the entry names", "not finite numbers"):
        assert text in caplog.text


# ---------------------------------------------------------------- nothing acknowledged is lost

def test_an_exit_between_the_read_and_the_intake_loses_nothing(rig):
    write, sock, eco, hook, calls = rig
    write(1, [_far(i) for i in range(4)])
    for _ in hook._conduit.frames(hook._conduit.begin()):       # read, and the process ends before the intake
        pass
    again = _make_hook(eco, sock)
    again._pulse_cycle()
    assert len(calls) == 4 and again._conduit_status()["entries_reread_after_an_exit"] == 0


def test_an_exit_inside_an_entry_repeats_that_entry_only_and_counts_it(rig, monkeypatch, caplog):
    write, sock, eco, hook, calls = rig
    write(1, [_far(i) for i in range(3)]), write(2, [_far(10 + i) for i in range(4)]), write(3, [_far(20)])
    spied = eco.record_outcome

    def dies_at_the_sixth(**kw):
        if len(calls) == 5:
            raise SystemExit                                    # the process ends: two of entry 2's four are in
        return spied(**kw)
    monkeypatch.setattr(eco, "record_outcome", dies_at_the_sixth)
    with pytest.raises(SystemExit):
        hook._pulse_cycle()
    monkeypatch.setattr(eco, "record_outcome", spied)
    again = _make_hook(eco, sock)
    with caplog.at_level(logging.WARNING):
        again._pulse_cycle()
    assert len(calls) == 5 + 4 + 1, "entry 1 not again, entry 2 whole again, entry 3 once"
    assert again._conduit_status()["entries_reread_after_an_exit"] == 1 and "may reinforce twice" in caplog.text


def _poison(eco, monkeypatch, bad, calls):
    spied, tried = eco.record_outcome, []

    def raises(**kw):
        if np.array_equal(kw["embedding"], bad):
            tried.append(1)
            raise ValueError("poison")
        return spied(**kw)
    monkeypatch.setattr(eco, "record_outcome", raises)
    return spied, tried


def _quarantined(tract):
    import msgpack
    import ng_tract
    p = tract + ".quarantine"
    return [msgpack.unpackb(bytes(e.raw()), raw=False)["timestep"] for e in ng_tract.TractReader(open(p, "rb").read())] if os.path.exists(p) else []


def _book(tract):
    p = tract + ".retries"
    return json.load(open(p)) if os.path.exists(p) else {}


def test_one_poisoned_entry_waits_for_nobody_and_is_quarantined_whole(rig, monkeypatch, caplog):
    write, sock, eco, hook, calls = rig
    monkeypatch.delenv("CC_NG_DRAIN_MAX_RETRIES", raising=False)
    write(1, [_far(1), _far(2)])
    before = os.path.getsize(write.tract)
    write(2, [_far(10), _far(11), _far(12)])
    poisoned = open(write.tract, "rb").read()[before:]
    for t in (3, 4):
        write(t, [_far(t * 100 + i) for i in range(4)])
    _spied, tried = _poison(eco, monkeypatch, _far(11), calls)
    with caplog.at_level(logging.ERROR):
        hook._pulse_cycle()
        assert len(calls) == 2 + 2 + 8 and _newest(sock) == 4, "every good entry is in at once, and the poisoned one's two good vectors"
        assert os.path.getsize(write.tract) == 0 and open(write.tract + ".retry", "rb").read() == poisoned, "WHOLE, in the retry file"
        for n in range(2, 6):
            hook._pulse_cycle()
            assert len(tried) == n and _quarantined(write.tract) == []
        hook._pulse_cycle()                                     # the gateway drain's limit: 5 retries after the first try
    assert len(tried) == 6 and len(calls) == 12, "one try a pulse; what is in is never deposited again"
    assert open(write.tract + ".quarantine", "rb").read() == poisoned and not os.path.exists(write.tract + ".retry") and _book(write.tract) == {}
    st = hook._conduit_status()
    assert (st["entries_acknowledged"], st["entries_moved_to_retry"], st["retries_failed"], st["entries_quarantined"]) == (3, 1, 5, 1)
    assert "failed 6 times" in caplog.text and "ValueError: poison" in caplog.text and "the entry at %d " % before in caplog.text


def test_every_entry_failing_the_reader_keeps_pace_and_the_conduit_does_not_fill(rig, monkeypatch):
    write, _sock, eco, hook, _calls = rig
    monkeypatch.delenv("CC_NG_DRAIN_MAX_RETRIES", raising=False)
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (_ for _ in ()).throw(ValueError("all of them")))
    t, waiting = 0, []
    for _pulse in range(12):
        for _ in range(13):                                     # the live mind's steps in one resting pulse
            t += 1
            write(t, [_far(t), _far(t + 1000)])
        hook._pulse_cycle()
        assert os.path.getsize(write.tract) == 0, "the conduit is read to its end and emptied at every pulse"
        waiting.append(hook._conduit_status()["entries_waiting_in_the_retry_file"])
    assert waiting[4:] == [65] * 8, "five pulses' worth waits; it does not grow"
    st = hook._conduit_status()
    assert st["entries_quarantined"] == t - 65 and sorted(_quarantined(write.tract)) == list(range(1, t - 65 + 1)), "nothing thrown away"


def test_a_retried_entry_that_succeeds_later_is_deposited_once_also_across_an_exit(rig, monkeypatch):
    write, sock, eco, hook, calls = rig
    write(1, [_far(i) for i in range(5)]), write(2, [_far(50)])
    spied, tried = _poison(eco, monkeypatch, _far(2), calls)
    hook._pulse_cycle(), hook._pulse_cycle()
    assert len(calls) == 5 and len(tried) == 2, "the four and entry 2; only the owed one is offered again"
    again = _make_hook(eco, sock)                               # the process ended: the book is on disk
    monkeypatch.setattr(eco, "record_outcome", spied)
    again._pulse_cycle(), again._pulse_cycle()
    got = sorted(float(c[0][0]) for c in calls)
    assert got == sorted(float(_far(i)[0]) for i in (0, 1, 2, 3, 4, 50)), "each vector exactly once"
    st = again._conduit_status()
    assert st["entries_taken_in_on_a_retry"] == 1 and st["retry_bytes"] == 0 and _book(write.tract) == {} and _quarantined(write.tract) == []


@pytest.mark.parametrize("where", ["_append", "ack", "settle_retries"])
def test_an_exit_at_any_step_of_the_move_neither_loses_nor_repeats(rig, monkeypatch, where):
    write, sock, eco, hook, calls = rig
    write(1, [_far(1), _far(2)])
    spied, _tried = _poison(eco, monkeypatch, _far(2), calls)
    if where == "settle_retries":
        hook._pulse_cycle()
        monkeypatch.setattr(eco, "record_outcome", spied)
    real = getattr(hook._conduit, where)

    def ends(*a, **k):
        if where == "_append":
            real(*a, **k)                                       # the frame is in the retry file; the book does not say so yet
        raise SystemExit
    monkeypatch.setattr(hook._conduit, where, ends)
    with pytest.raises(SystemExit):
        hook._pulse_cycle()
    monkeypatch.setattr(eco, "record_outcome", spied)
    again = _make_hook(eco, sock)
    for _ in range(3):
        again._pulse_cycle()
    assert sorted(float(c[0][0]) for c in calls) == sorted(float(_far(i)[0]) for i in (1, 2))
    assert os.path.getsize(write.tract) == 0 and not os.path.exists(write.tract + ".retry") and _book(write.tract) == {}


def test_the_tries_are_counted_across_a_restart_and_by_the_gateways_own_key(rig, monkeypatch):
    write, sock, eco, hook, calls = rig
    monkeypatch.setenv("CC_NG_DRAIN_MAX_RETRIES", "2")
    write(1, [_far(11)]), write(2, [_far(5)])
    _poison(eco, monkeypatch, _far(11), calls)
    hook._pulse_cycle(), hook._pulse_cycle()
    assert _quarantined(write.tract) == []
    _make_hook(eco, sock)._pulse_cycle()
    assert _quarantined(write.tract) == [1] and len(calls) == 1
    for raw, n in (("0", 5), ("-1", 5), ("many", 5), ("", 5), ("7", 7)):
        monkeypatch.setenv("CC_NG_DRAIN_MAX_RETRIES", raw)
        assert elmer_mind_conduit.max_retries() == n


def test_with_no_substrate_nothing_is_taken_and_nothing_is_counted_against_an_entry(rig, monkeypatch, caplog):
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1), _far(11)])
    spied, _tried = _poison(eco, monkeypatch, _far(11), calls)
    hook._pulse_cycle()                                         # one entry waits in the retry file, one try counted
    write(2, [_far(2)])
    size = os.path.getsize(write.tract)
    for gone in ("the ecosystem", "its NG-Lite"):
        if gone == "the ecosystem":
            hook._engine._ecosystem = None
        else:
            hook._engine._ecosystem = eco
            monkeypatch.setattr(eco, "record_outcome", lambda **kw: {})
        with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
            for _ in range(9):
                hook._pulse_cycle()
        assert os.path.getsize(write.tract) == size and [v["tries"] for v in _book(write.tract).values()] == [1], gone
    monkeypatch.setattr(eco, "record_outcome", spied)
    hook._pulse_cycle()
    assert len(calls) == 3 and os.path.getsize(write.tract) == 0 and _quarantined(write.tract) == []


def test_a_retry_file_that_cannot_be_written_throws_nothing_away(rig, monkeypatch, caplog):
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1), _far(11)])
    os.makedirs(write.tract + ".retry")
    _poison(eco, monkeypatch, _far(11), calls)
    size = os.path.getsize(write.tract)
    with caplog.at_level(logging.ERROR):
        for _ in range(3):
            hook._pulse_cycle()
    assert os.path.getsize(write.tract) == size and len(calls) == 1 and "it stays where it is" in caplog.text
    assert hook._conduit.counts["retry_file_failures"] >= 3


def test_the_retries_take_only_the_time_the_pulse_has_left_and_rotate(rig, monkeypatch):
    write, _sock, eco, hook, _calls = rig
    seen = []
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (seen.append(float(kw["embedding"][0])), time.sleep(0.03), 1 / 0))
    for t in range(1, 9):
        write(t, [_far(t)])
    hook._resting_interval = 30.0
    hook._pulse_cycle()
    first, seen[:] = list(seen), []
    hook._resting_interval = 0.2                                # 0.1 s a pulse: about three or four offers
    hook._pulse_cycle()
    one = list(seen)
    hook._pulse_cycle()
    assert 1 <= len(one) < 8 and seen == (first + one)[:len(seen)] and seen[len(one)] == first[len(one)], "those not reached come first"


def test_an_entry_that_cannot_be_unpacked_or_deposited_is_quarantined_not_dropped(rig, monkeypatch):
    import ng_tract
    write, _sock, _eco, hook, calls = rig
    monkeypatch.setenv("CC_NG_DRAIN_MAX_RETRIES", "1")
    ng_tract.deposit_topology(b"\xc1 not msgpack", "neurograph", [write.tract])
    write(2, [_far(1), np.full(DIM, np.nan)])
    write(3, [_far(2)])
    hook._pulse_cycle()
    assert len(calls) == 2, "the good vectors are in at the first pulse"
    hook._pulse_cycle(), hook._pulse_cycle()
    st = hook._conduit_status()
    assert len(calls) == 2 and st["entries_quarantined"] == 2 and st["entries_acknowledged"] == 1 and st["vectors_unusable"] == 1


def _on_disk(tmp_path):
    """How many outcomes and nodes the state file on disk holds, read by a fresh NG-Lite."""
    from ng_lite import NGLite
    ng = NGLite(module_id="elmer", config={"constitutional_embeddings": _rim()})
    assert ng.load(str(tmp_path / "elmer_ng_state.json"))
    st = ng.get_stats()
    return st["total_outcomes"], st["node_count"]


def test_after_deposits_and_one_pulse_the_state_file_holds_them(rig, tmp_path):
    write, _sock, eco, hook, _calls = rig
    assert hook._conduit_status()["substrate_last_saved_s_ago"] is None, "never"
    hook._pulse_cycle()
    assert not (tmp_path / "elmer_ng_state.msgpack").exists(), "nothing new, no save"
    write(1, [_far(i) for i in range(6)])
    hook._pulse_cycle()
    assert _on_disk(tmp_path) == (6, 28)
    st = hook._conduit_status()
    assert (st["substrate_saves"], st["substrate_save_failures"], st["deposits_since_the_last_save"]) == (1, 0, 0)
    assert 0 <= st["substrate_last_saved_s_ago"] < 60 and st["substrate_save_ms_max"] > 0 and "since its last save" in st["a_crash_loses"]
    eco.record_outcome(embedding=_far(90), target_id="a text turn", success=True)
    assert hook._conduit_status()["deposits_since_the_last_save"] == 1
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 7, "from any source, not the conduit's only"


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


def test_a_save_that_fails_is_said_and_counted_and_the_next_pulse_tries_again(rig, monkeypatch, tmp_path, caplog):
    write, _sock, eco, hook, _calls = rig
    real = eco._ng.save
    monkeypatch.setattr(eco._ng, "save", lambda _p: (_ for _ in ()).throw(OSError("disk full")))   # the vendored save() swallows it
    write(1, [_far(1), _far(2)])
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle(), hook._pulse_cycle()
    st = hook._conduit_status()
    assert st["substrate_save_failures"] == 2 and st["substrate_saves"] == 0 and st["deposits_since_the_last_save"] == 2
    assert "was NOT saved" in caplog.text and st["substrate_last_saved_s_ago"] is None
    monkeypatch.setattr(eco._ng, "save", real)
    hook._pulse_cycle()
    assert _on_disk(tmp_path)[0] == 2 and hook._conduit_status()["deposits_since_the_last_save"] == 0


def test_the_save_is_not_in_the_conduits_share_and_runs_after_a_cut_pass(rig, monkeypatch, tmp_path):
    write, _sock, eco, hook, calls = rig
    for t in range(1, 31):
        write(t, [_far(t)])
    spied = eco.record_outcome
    monkeypatch.setattr(eco, "record_outcome", lambda **kw: (time.sleep(0.02), spied(**kw))[1])
    hook._resting_interval = 0.2
    hook._pulse_cycle()
    assert hook._conduit_status()["passes_ended_by_their_time"] == 1 and _on_disk(tmp_path)[0] == len(calls) < 30


def test_the_stop_saves_the_last_stretch_before_the_engine_is_torn_down(rig, tmp_path):
    write, _sock, _eco, hook, calls = rig
    write(1, [_far(1), _far(2), _far(3)])
    hook._take_in_conduit()                                     # taken in, and the process is told to stop before the pulse's save
    held = []
    hook._engine.stop = lambda: held.append(_on_disk(tmp_path)[0])
    hook.stop()
    assert held == [3], "on disk before the engine's own, long, stop begins"


def test_a_replaced_or_absent_body_loses_no_vector(rig):
    write, _sock, _eco, hook, calls = rig
    hook._engine._socket_manager = _Sockets(None)               # the body never loaded
    write(1, [_far(1), _far(2)])
    hook._pulse_cycle()
    assert len(calls) == 2 and hook._conduit_status()["passes_without_a_body"] == 1


def test_a_stopped_or_empty_engine_takes_nothing_in_and_the_file_keeps_it(rig, caplog):
    write, _sock, eco, hook, calls = rig
    write(1, [_far(1)])
    hook._started = False
    hook._pulse_cycle()
    hook._started, hook._engine._ecosystem = True, None
    with caplog.at_level(logging.ERROR, logger=elmer_hook.logger.name):
        hook._pulse_cycle()
    assert calls == [] and os.path.getsize(write.tract) > 0 and "NOT WHOLE" in caplog.text
    assert hook._on_river_events([{"embedding": _far(1)}]) != [] and "there is no substrate instance" in caplog.text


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
        t0 = time.monotonic()
        hook._pulse_cycle()
        pulses += 1
        assert time.monotonic() - t0 < 1.0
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
    hook._engine.stop = lambda: order.append(("engine", hook._pulse_thread.is_alive()))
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
    assert sorted(fn for fn, _ in _calls_of(tree, "_save_own_substrate")) == ["_pulse_cycle", "stop"]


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
    assert made == [("runtime/engine.py", "start")], "ONE substrate instance is made: %r" % (made,)


def test_no_violation_deposit_on_the_river_intake():
    for fn in ast.walk(_tree("elmer_hook.py")):
        if isinstance(fn, ast.FunctionDef) and fn.name in ("_on_river_events", "_take_in_conduit", "_take_in_frame", "_refuse_conduit", "_deposit_entry"):
            called = {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "")
                      for n in ast.walk(fn) if isinstance(n, ast.Call)}
            bad = [c for c in called if c.startswith(("deposit", "write_state", "_deposit", "get_commons")) and c != "_deposit_entry"]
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
