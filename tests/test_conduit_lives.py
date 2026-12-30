"""Real restarts of the body's side of the mind's conduit: each life is a process of its own that ends by os._exit where the test says.

# ---- Changelog ----
# [2026-12-30 05:25] DudeMan CC (laptop; addendum 21, outside review 3 H2) -- an exit round the cut of a damaged tail has said the tail
# [2026-12-30 02:13] DudeMan CC (laptop; brief conduit1229 addendum 20 point 9; outside review 2 T1) -- created
#   What: an exit inside an entry, between the cursor and the cut, after the cut, and before the emptying of a torn tail that the next
#         writer repairs; and what a second life finds saved.
#   Why:  the earlier "restarts" kept the same ecosystem object in the same process.
#   How:  this file is also the program of a life (argv[1] = its orders). Every vector that is taken in leaves a line in taken.txt.
# -------------------
"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _vec(i):
    v = np.random.default_rng(i).standard_normal(768).astype("<f4")
    return v / np.linalg.norm(v)


def _life(orders):
    """One life. orders: tmp, write ([[step, [vector numbers]], ...]), pulses, end (where it ends by os._exit), after (vectors)."""
    sys.path[:0] = [ROOT, os.path.join(ROOT, "tests")]
    os.environ["ELMER_AUTO_UPDATE"] = "off"
    import pathlib
    import msgpack
    import ng_tract
    tmp = pathlib.Path(orders["tmp"])
    tract = tmp / "tracts" / "neurograph" / "proto_unibrain.tract"
    tract.parent.mkdir(parents=True, exist_ok=True)
    names = {round(float(_vec(i)[0]), 6): i for i in range(200)}
    for step, vecs in orders.get("write", []):
        ng_tract.deposit_topology(msgpack.packb({
            "timestep": step, "fired_node_ids": ["n%d" % i for i in vecs], "fired_hyperedge_ids": [], "synapses_pruned": 0, "synapses_sprouted": 0,
            "predictions_confirmed": 0, "predictions_surprised": 0, "fired_node_embeddings": [_vec(i).tobytes() for i in vecs]},
            use_bin_type=True), "neurograph", [str(tract)])
    if not orders.get("pulses"):
        return
    import test_conduit_substrate as t
    eco = t._make_instance(tmp)
    hook = t._make_hook(eco, None)
    end, real, n = orders.get("end"), eco.record_outcome, [0]

    def record(**kw):
        if end == "in an entry" and n[0] == orders["after"]:
            os._exit(9)
        out = real(**kw)
        n[0] += 1
        with open(tmp / "taken.txt", "a") as f:
            f.write("%d\n" % names[round(float(kw["embedding"][0]), 6)])
        return out
    eco.record_outcome = record
    cut = os.ftruncate
    if end == "before the cut":
        os.ftruncate = lambda *a: os._exit(9)
    elif end == "after the cut":
        os.ftruncate = lambda *a: (cut(*a), os._exit(9))
    elif end == "before the emptying":
        hook._conduit.finish = lambda: os._exit(9)
    for _ in range(orders["pulses"]):
        hook._pulse_cycle()
    print(json.dumps(hook._conduit_status()))


@pytest.fixture
def lives(tmp_path):
    env = dict(os.environ, HOME=str(tmp_path / "home"), ET_TRACTS_DIR=str(tmp_path / "tracts"))
    os.makedirs(tmp_path / "home")

    def live(**orders):
        orders["tmp"] = str(tmp_path)
        out = subprocess.run([sys.executable, os.path.abspath(__file__), json.dumps(orders)], env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert out.returncode == (9 if orders.get("end") else 0), out.stderr[-2000:]
        live.said = out.stderr
        return json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() and orders.get("pulses") else None

    def taken():
        p = tmp_path / "taken.txt"
        got = [int(x) for x in p.read_text().split()] if p.exists() else []
        p.unlink(missing_ok=True)
        return got
    live.taken, live.tract = taken, tmp_path / "tracts" / "neurograph" / "proto_unibrain.tract"
    return live


def test_an_exit_inside_an_entry_repeats_that_entry_only_and_counts_it(lives):
    lives(write=[[1, [1, 2, 3]], [2, [4, 5, 6, 7]], [3, [8]]])
    lives(pulses=1, end="in an entry", after=5)
    assert lives.taken() == [1, 2, 3, 4, 5]
    st = lives(pulses=1)
    assert lives.taken() == [4, 5, 6, 7, 8] and st["entries_reread_after_an_exit"] == 1 and st["started_over"] == 0


def test_an_exit_between_the_cursor_and_the_cut_reads_again_and_never_skips(lives):
    lives(write=[[1, [1, 2]], [2, [3]]])
    lives(pulses=1, end="before the cut")
    assert lives.taken() == [1, 2, 3] and lives.tract.stat().st_size > 0
    lives(write=[[3, [4]]])
    st = lives(pulses=1)
    assert lives.taken() == [1, 2, 3, 4] and st["entries_reread_after_an_exit"] == 1 and lives.tract.stat().st_size == 0


def test_an_exit_right_after_the_cut_skips_nothing_that_is_written_then(lives):
    lives(write=[[1, [1, 2]]])
    lives(pulses=1, end="after the cut")
    assert lives.taken() == [1, 2] and lives.tract.stat().st_size == 0
    lives(write=[[2, [3, 4, 5]], [3, [6]]])
    st = lives(pulses=1)
    assert lives.taken() == [3, 4, 5, 6] and st["started_over"] == 0


def test_a_torn_tail_that_the_next_writer_repairs_hides_no_entry(lives):
    lives(write=[[1, [1]], [2, [2]]])
    size = lives.tract.stat().st_size
    with open(lives.tract, "r+b") as f:
        f.truncate(size - 50)                                    # a crash tore the last entry
    lives(pulses=1, end="before the emptying")                   # the reader met the tail; its process ended before it was passed
    assert lives.taken() == [1]
    lives(write=[[3, [3]], [4, [4]]])                            # a new writer: its first append cuts the tail off
    lives(pulses=1)
    assert lives.taken() == [3, 4]


@pytest.mark.parametrize("end", ["before the cut", "after the cut"])
def test_an_exit_round_the_cut_of_a_damaged_tail_has_said_the_tail(lives, end):
    lives(write=[[1, [1]], [2, [2]]])
    with open(lives.tract, "r+b") as f:
        f.truncate(lives.tract.stat().st_size - 50)
    lives(pulses=1, end=end)
    assert "this tail is being cut" in lives.said and lives.taken() == [1]
    st = lives(pulses=1)
    assert lives.tract.stat().st_size == 0 and st["frames_cut_short"] == (1 if end == "before the cut" else 0), "read again, or gone and said"


def test_the_next_life_has_what_was_learned_and_saves_nothing_new(lives):
    lives(write=[[1, [1, 2, 3]]])
    first = lives(pulses=1)
    second = lives(pulses=2)
    assert first["substrate_saves"] == 1 and first["outcomes_since_the_last_save"] == 0
    assert second["substrate_saves"] == 0 and second["outcomes_since_the_last_save"] == 0, "its count at the start is the file's"


if __name__ == "__main__":
    _life(json.loads(sys.argv[1]))
