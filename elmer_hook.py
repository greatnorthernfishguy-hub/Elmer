"""
Elmer OpenClaw Hook — Substrate Processing Skill Adapter  (PRD §7, §9)

Subclasses OpenClawAdapter to integrate Elmer's cognitive substrate
into the OpenClaw AI assistant framework.  This is the entry point
that OpenClaw discovers and calls.

on_message():
    Raw text → SensoryPipeline → ComprehensionSocket → InferencePipeline
    → Memory store → NG ecosystem learning → enriched context response.
    Autonomic state (§7) modulates processing priority and pruning.

get_context():
    Query text → NG ecosystem context → memory recall → identity
    → cross-module recommendations.

stats() / health():
    Full telemetry from engine, sockets, pipelines, ecosystem,
    and autonomic state.

# ---- Changelog ----
# [2026-12-31 23:30] DudeMan CC (laptop; brief conduit1229; the executive's word of 2026-12-31) -- start() marks the hook started only when the engine is
#   What: a start() that meets the background start still running answers already_started and leaves the mark to that start. Why: it set the
#         mark at once, while the engine had no substrate yet. How: one look at the engine's own two flags. Standalone Elmer only: the host
#         starts the engine itself, before anything can call this.
# [2026-12-31 23:30] DudeMan CC (laptop; brief conduit1229; the executive's word of 2026-12-31) -- a failed engine start is an ERROR and promises nothing
#   What: both lines (hosted, standalone) say that Elmer stays off and that nothing tries again. Why: one was a WARNING, the other a WARNING that
#         promised a retry "on first message", which _module_on_message never made. How: two log lines; no retry is built.
# [2026-12-30 14:05] DudeMan CC (laptop; brief conduit1229 addendum 23; outside review 5: M2, M3) -- an absent substrate is never a refusal; no count outlives its line
#   What: (1) When the intake finds no substrate (none at all, or the ecosystem's empty answer) after the pass had begun, that is Elmer's own failure: the entry
#             stalls whole, nothing is acknowledged. It was passed as "the intake refuses these vectors".
#         (2) A pass that takes nothing because the rim is not whole or there is no substrate has an age like every other stall (stalled_for_s).
#         (3) What a quiet minute holds back is said at the end of a later pulse, or at the stop, with its count and its first and last place.
#   How:  a count the intake keeps, compared before and after; the one place that keeps the age; Say.owed().
# [2026-12-30 10:16] DudeMan CC (laptop; brief conduit1229 addendum 22; the architect's ruling G; outside review 4: M2, M5) -- an entry the intake refuses is passed
#   What: (1) Josh, 2026-12-30: when the intake refuses checked vectors of an entry, the entry and those vectors are counted under their own names, said at
#             ERROR with the place, and the entry is PASSED. No second offer, no record of which were taken. (It stalled everything.)
#         (2) What is this reader's own failure still takes nothing and moves nothing, with its age: it cannot read the entry (now also: the wheel gives no
#             object, or raises), or the intake failed as a whole. Then the WHOLE entry is offered again; what was taken of it repeats, raw, counted.
#         (3) What the stop says of the Tonic is what its host knows.
#   DECLARED: the vendored loader (ng_lite.py) prefers a newer ng_lite_state.json beside the .msgpack and writes it over that, and takes a file it may not
#         look at for an absent one. No file of that name is in the hosted Elmer's folder (names seen 2026-12-30 08:32). The loader's own, to its source.
# [2026-12-30 05:23] DudeMan CC (laptop; brief conduit1229 addendum 21; outside review 3: H3, M3, M5, M6, M7) -- one guarded save; only an entry's own fault passes it
#   What: (1) stop() saves by _save_own_substrate() only; the engine is told not to save again (its ecosystem's save has no guard and
#             wrote over a file the guard had just refused). stop(tear_down=False): save, leave the body (the Tonic's worker still uses it).
#         (2) An entry is passed for an EntryFault only. No unpacker, no memory, an intake that raises as a whole: nothing moves, and the
#             same stall with its age says so. entries_taken_in_part counts entries the intake took some vectors of and refused others.
#         (3) A pass whose time ran out in a damaged tail still ends by emptying the file: the tail was scanned again at every pulse.
#         (4) "stopped" is said only when the engine said so; a failed offer to the encoder claims nothing about the vectors.
#   DECLARED: one writer of the state file, this hosted Elmer. A load that raises leaves the ecosystem without a substrate (vendored
#         _init_ng_lite), so nothing is learned and nothing saved over the file; load() answers False only when there was no file.
# [2026-12-30 02:08] DudeMan CC (laptop; brief conduit1229; outside reviews 1 and 2) -- Elmer takes in what the mind does, saves what it learned,
#   and stops without pulling anything from under a running worker (one entry for this branch's several; git has them)
#   What: (1) _take_in_conduit(), one call on the pulse, after its other tasks: every fired node's own vector, raw, in firing
#             order, uncapped, goes through the existing _on_river_events() into Elmer's one existing substrate. The reader
#             and its cursor are core/mind_conduit.py. A pass aims at half of the pulse's interval (a target, looked at
#             between entries); the rest stays in the file. What cannot be used is counted, said and passed. A failure of
#             Elmer itself (no substrate, a rim that is not whole, an intake that raises) takes nothing and moves nothing.
#         (2) The Cricket rim is checked by the identity of its 22 entries, under the ecosystem's _ops_lock.
#         (3) _on_river_events() (changed in place): returns what it did not take in; an empty answer is not a deposit; a rim
#             hit is counted apart; failures are ERROR with a count (were DEBUG). Its target and success rules are unchanged.
#         (4) _save_own_substrate(), the pulse's last task: the existing NGEcosystem.save(), when something was learned since the
#             last save; verified by the outcome count in the saved file itself.
#         (5) stop() returns whether everything ended. What has not ended is not torn down (addendum 20 G).
#   Why:  Josh: "Just deposits and buckets... all experience is deposited raw, to be worked by the mind's own mechanisms."
#         Hosted in the laptop daemon nothing ever saved this substrate (its file was from 2026-10-16).
#   How:  the existing pulse, intake and save; no new thread, no vendored file touched. No `violation:` deposit and no arousal
#         write from this path. NOTHING READS THESE DEPOSITS AS INTENT YET: the only get_context call runs on text turns.
# [2026-12-29 18:56] DudeMan CC (laptop; brief conduit1229 addendum 14) -- a switch for the start-up updater: ELMER_AUTO_UPDATE
#   What: 0 / false / no / off = ng_updater is not imported and not called, and one INFO line says so. Unset or any
#         other value = exactly as before (the updater runs; live keeps it).
#   Why:  Josh, 2026-12-29: "Elmer's updater doesn't need to be on in a test environment... We want it in live, and
#         don't need it in runs". In test runs it copied older vendored files over the worktree's own, twice.
#   How:  one read of the environment at the one call site. ng_updater.py is not touched (LAW 2).
# [2026-09-11] Codex — #426 retain CC Tonic discovery after delayed body loading.
# What: register a provider instead of testing CC readiness only once.
# Why: CC engine construction is deferred and can finish after this callback.
# How: BrainSwitcher reuses its own monitor to attach the one shared body.
# Ref: docs/handoffs/cc-shared-tonic-repair-20260911.md.
# [2026-06-30] Claude Code (Sonnet 4.6) — #329 deposit side: Elmer health assessments → Commons
#   What: _deposit_health_to_commons() salience-gates SubstrateSignal fields (coherence_score,
#         health_score, anomaly_level, novelty, confidence, severity) to Commons on each pulse.
#         Salience signal = coherence deviation from COHERENCE_HEALTHY (0.70): degraded substrate
#         → anomaly deposit with full detail; stable → nominal aggregate. Gate initialized in
#         __init__ via ng_salience_gate.SalienceGate("elmer", _elmer_health_surprise, ...).
#         Module-level _elmer_health_surprise() defines the surprise fn. Called in _pulse_cycle()
#         after _bucket_commons_substrate(). Also updated Darwin agg_fields + NG agg_fields
#         to restore total_nodes/total_synapses (same session).
#   Why:  THC and Immunis need Elmer's health signal for Triad self-regulation. Flood concern
#         is solved by the salience gate (same pattern as NG's metrics gate). LAW-7 concern:
#         health metrics are telemetry observations, same class as NG's graph counts (cleared
#         by Josh #320). Elmer CLAUDE.md §2 read-only rule applies to autonomic STATE writes,
#         not Commons deposits of health observations.
#   How:  _elmer_health_surprise at module level. Gate init in __init__ after _commons_seen.
#         _deposit_health_to_commons() method + _pulse_cycle() call. Fail-soft throughout.
# [2026-06-29] Claude Code (Sonnet 4.6) — #329 Commons bucket migration (bucket side, now complete)
#   What: _bucket_commons_substrate() in _pulse_cycle() buckets metrics:neurograph:* deposits from
#         the Commons → _commons_substrate_novelty EWMA. Exposed in health() as
#         'commons_substrate_novelty'. Mirrors THC's _bucket_commons_novelty() exactly.
#         _commons_seen dedup set bounded to 4096→trim to 2048.
#   Why:  Elmer's only Commons connection was _arousal() (#328). Without a bucket path for
#         NG topology metrics, Elmer has no live view of the shared substrate health since
#         the tract feed died 2026-06-07. This restores that observation path via the Commons.
#   How:  _pulse_cycle() → _bucket_commons_substrate() → commons.bucket_recent(limit=50,
#         with_metadata=True) → filter metrics:neurograph:* → _surprise_from_substrate_metric()
#         → EWMA update. Fail-soft throughout. _bucket_commons_substrate() mirrors
#         THC's _bucket_commons_novelty() (same limit/dedup/EWMA shape). The
#         _surprise_from_substrate_metric() reads ng_salience_gate.py's actual fields
#         (anomaly→meta["signal"], nominal→agg["predictions_surprised"]/total) — also
#         mirrors THC's _surprise_from_metric() exactly (healing_collective_hook.py:518).
# [2026-06-26] Claude Code (Sonnet 4.6) — Fix LAW 7 pulse violation + restore dead _on_river_events (LAW 3)
#   What: (1) _pulse_cycle() called process_text(f"pulse:autonomic={autonomic_state},drained={drained}")
#         every 30s — a synthetic pre-classified label deposited into the substrate, violating LAW 7.
#         Fixed: pulse now just calls _drain_river(); ProtoUniBrain Lenia is sustained by the
#         engine's brain drain idle branch (engine.py _drain_loop, empty_snapshot every 60s) which
#         was already running autonomously and never needed pulse injection (engine.py lines 741-758).
#         (2) _on_river_events() override added: _drain_river() (base class) calls it for each event
#         batch but ElmerHook never overrode it, so ALL BTF events silently hit the base no-op since
#         NEW-5 (2026-05-25), permanently dead-ending #154's raw River absorption path. Override now
#         deposits raw BTF event embeddings directly via eco.record_outcome() — no sensory pipeline,
#         no label wrapping (LAW 7). Events without embeddings are skipped.
#   Why:  "pulse:autonomic=PARASYMPATHETIC,drained=3" is a pre-classification label, not raw
#         experience (ARCHITECTURE.md §7, LAW 7 — substrate receives raw unclassified experience).
#         Dead _on_river_events = LAW 3 (restore not rebuild — #154's intent existed, override missing).
#   How:  _pulse_cycle → single self._drain_river() call. _on_river_events() loops events, handles
#         typed BTF (embedding_as_numpy()) and dicts; records via eco.record_outcome(). Substrate
#         _ecosystem accessed via getattr to fail-soft if engine not yet started.
# [2026-06-22] Claude Code (Opus 4.8) — #328 Step 2: Elmer reads arousal from the Commons
#   What: New _arousal() helper buckets get_commons().read_arousal(); the 4 ng_autonomic.read_state()
#         reads (_pulse_cycle, _process_message, _enrich_context, health) now call self._arousal().
#   Why: #328 reader sweep — autonomic is deposit (Immunis) + bucket (everyone). Elmer reads, never
#         writes (its Cricket-rim WRITE already became a Commons depositor in Step 3 B). Fail-soft.
#   How: read_arousal direct-lookup (vagus never missed). ng_autonomic import now unused (harmless).
# [2026-05-25] Claude Code (Sonnet 4.6) — NEW-5: Replace dead manual drain with _drain_river()
#   What: Replaced manual _eco._peer_bridge._drain_all() block in _pulse_cycle() with
#         self._drain_river(). Removed dead _eco.record_outcome() call that also silently
#         failed because _eco is None (SKIP_ECOSYSTEM=True).
#   Why:  self._eco is None (SKIP_ECOSYSTEM=True), so the bridge was always None and
#         the entire drain block was dead code — tracts were not being drained. The
#         _eco.record_outcome() call also silently failed for the same reason.
#         _drain_river() uses self._tract_bridge correctly (set up by OpenClawAdapter).
#   How:  Drop manual block entirely; call self._drain_river() which hits _tract_bridge.
# [2026-04-29] Claude Code (Sonnet 4.6) — Wire CC Tonic to BrainSwitcher for body sharing (#159)
#   What: Added CC Tonic registration in _delayed_brain_load() after Syl's wiring.
#   Why:  neurograph_rpc.py bootstrap attempt searched _memory._modules (empty at boot)
#         — always a no-op. _delayed_brain_load() fires 60s post-startup after
#         BrainSwitcher loads brains — correct timing for hot-swap offer.
#   How:  sys.modules.get('cc_ng_host') finds CC's TonicEngine; self._engine.set_tonic_engine()
#         registers with BrainSwitcher. Independent try-except from Syl's wiring.
# [2026-03-28] Claude Code (Opus 4.6) — #109 Pulse loop: Elmer alive between conversations
#   What: Added _pulse_loop() daemon thread following the Tonic pattern.
#   Why:  #109 — organs must run continuously, not only on fan-out messages.
#         Elmer's brainstem function (drain tracts, monitor topology) must
#         happen between conversations, not just during them.
#   How:  _shutdown_event + _in_conversation flag. Daemon thread drains
#         River tracts via _eco._peer_bridge.drain(), reads autonomic state,
#         and runs engine.process_text() with synthetic health signal when
#         engine is started. on_conversation_started/ended swap intervals
#         (30s resting / 10s conversation). Does not touch _module_on_message.
# [2026-04-22] Claude Code (Sonnet 4.6) — Guard _deferred_start against post-stop() runs
#   What: _deferred_start() checks _shutdown_event before calling self.start().
#   Why:  Thread spawned in __init__ fires after stop() in tests → see engine.py #205 fix.
#   How:  `if self._shutdown_event.is_set(): return` at thread entry.
# [2026-03-29] Claude Code (Opus 4.6) — Fan-out context: engine without brains
# What: Refined NEUROGRAPH_FANOUT_CONTEXT guard. Instead of skipping __init__
#   entirely (leaving _started=False forever), call engine.start(skip_brains=True).
#   Lightweight sockets + KISS run. process_text() is reachable. _started=True.
# Why: Fan-out was calling _module_on_message but _started was always False,
#   so every call fell through to legacy _process_message. Engine, KISS, and
#   brain socket observation never ran. Builder CC confirmed: start engine
#   without brains in fan-out, skip only the brain thread.
# How: _in_fanout flag. Fan-out path calls engine.start(skip_brains=True)
#   synchronously. Standalone path uses background thread with full brains.
# [2026-03-26] Claude Code (Opus 4.6) — Eager start + route through engine
# What: Engine starts in __init__ (brainstem always on). _module_on_message
#   now delegates to engine.process_text() instead of running parallel pipelines.
# Why: Brain sockets (frozen ElmerBrain + ProtoUniBrain w/ Lenia) were wired
#   into the engine but fan-out bypassed it. Proto needs real data + every cycle.
# How: self.start() in __init__, _module_on_message → engine.process_text().
#   Legacy _process_message retained for direct OC skill calls.
# [2026-03-23] Claude Code (Opus 4.6) — Wire _module_on_message (#101)
# What: Added _module_on_message override that delegates to _process_message.
# Why:  _process_message was never called from the OpenClawAdapter lifecycle.
#   Elmer's domain processing was dead. Punchlist #101 fan-out needs this.
# How:  _module_on_message(text, embedding) calls _process_message(text, embedding, result).
# [2026-03-19] Claude Code (Opus 4.6) — Migrate to BAAI/bge-base-en-v1.5 (#45)
# What: fastembed model all-MiniLM-L6-v2 → BAAI/bge-base-en-v1.5 (768-dim).
# Why: Ecosystem-wide embedding migration. Punchlist #45.
# How: TextEmbedding() model string + docstring update.
# -------------------
# [2026-02-28] Claude (Opus 4.6) — §6.1/§7/§9 compliant rewrite.
#   What: ElmerHook with §6.1 SubstrateSignal format, §7 autonomic
#         awareness (read-only), full pipeline chaining, and §14
#         threshold-aware health reporting.
#   Why:  PRD v0.2.0 §7 mandates autonomic integration; §6.1 mandates
#         flat scored signal fields; §9 mandates full pipeline chain.

# [2026-04-18] Claude Code (Sonnet 4.6) — Punchlist #154: Fix Law 7 violation in pulse loop
#   What: Replace text-extraction loop with raw embedding deposit to substrate.
#         Remove _extract_pulse_text staticmethod (dead after this change).
#   Why:  _pulse_cycle was calling process_text() with text extracted from topology
#         deltas — classifying River events before substrate deposit, violating Law 7.
#         Substrate must receive raw experience (embeddings), not extracted labels.
#   How:  Snapshot _peer_events before drain, iterate new events, skip events without
#         embeddings, deposit raw float32 embedding via record_outcome().
# -------------------
"""

from __future__ import annotations

import logging
import os

# Auto-update on startup — pull latest code + sync vendored files.
# ON unless ELMER_AUTO_UPDATE is 0 / false / no / off (tests and runs: tests/conftest.py sets it off).
if os.environ.get("ELMER_AUTO_UPDATE", "").strip().lower() in ("0", "false", "no", "off"):
    logging.getLogger("elmer.hook").info(
        "ng_updater skipped: ELMER_AUTO_UPDATE is off (no pull, no vendored-file sync)")
else:
    try:
        from ng_updater import auto_update; auto_update()
    except Exception:
        pass  # Never prevent module startup

import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from core.config import ElmerConfig, load_config
from core.mind_conduit import EntryFault, MindConduitReader, Say, fired_vectors
import ng_autonomic
from core.substrate_signal import COHERENCE_HEALTHY, SubstrateSignal
from openclaw_adapter import OpenClawAdapter
from pipelines.health import HealthPipeline
from pipelines.identity import IdentityPipeline
from pipelines.inference import InferencePipeline
from pipelines.memory import MemoryPipeline
from pipelines.sensory import SensoryPipeline
from runtime.engine import ElmerEngine

logger = logging.getLogger("elmer.hook")


def _elmer_health_surprise(m: dict) -> float:
    """Salience signal for Elmer's health gate — deviation of coherence from healthy baseline.

    COHERENCE_HEALTHY = 0.70 (core/substrate_signal.py).
    Returns 0.0 when fully healthy; climbs continuously as coherence degrades;
    ~1.0 at the critical threshold (0.15). This drives salience-gate granularity:
    anomaly deposits when health is noticeably degraded, nominal aggregates otherwise.
    """
    coherence = float(m.get("coherence_score", 0.70))
    return max(0.0, (COHERENCE_HEALTHY - coherence) / COHERENCE_HEALTHY)


# The Cricket rim of Elmer's substrate instance: data/constitutional_embeddings.json holds 22 entries in four
# categories (choice_clause, duck_ethics, person_protection, substrate_self_preservation). The mind's conduit vectors
# are deposited only when every one of them is a frozen node there (Executive addenda 3, 13 and 15).
_RIM_ENTRIES_REQUIRED = 22

# The TARGET share of one pulse's interval for the conduit, looked at between entries (an entry that was begun is finished, a
# slow disk can take longer). At half, a backlog is worked off for a third of the time. Measured 2026-12-30: 3.1 ms a
# vector while the mind's distinct patterns fit in the substrate's 1,000 nodes, 10 ms when they do not: 6.7 and 2.1 times
# the live mind's rate of about 1,000 vectors a minute.
_CONDUIT_PULSE_SHARE = 0.5
_ENTRY_TOPOLOGY = 2                         # the wheel's ENTRY_TOPOLOGY
_STOP_WAIT_S = 20.0                         # how long stop() waits for this hook's own threads to end

_CONDUIT_COUNTS = {
    "passes": 0, "pass_ms_sum": 0, "pass_ms_max": 0,
    "passes_ended_by_their_time": 0,        # the rest of the backlog stayed in the file for the next pulse
    "passes_cut_by_the_stop": 0, "passes_without_a_body": 0, "pass_failures": 0,
    "passes_refused": 0,                    # the rim was not whole or there was no substrate: nothing taken, nothing moved (ERROR)
    "passes_stalled": 0,                    # this reader could not read an entry, or the intake failed as a whole: nothing moved (ERROR)
    "entries_refused_by_the_intake": 0,     # the intake refused some or all of an entry's checked vectors: passed (ERROR)
    "vectors_refused_by_the_intake": 0,     # so many vectors of those entries
    "entries_not_unpackable": 0,            # passed (ERROR)
    "body_offers_failed": 0,                # the encoder did not get the newest entry (ERROR)
    "fired_nodes": 0, "vectors_missing": 0, "vectors_unusable": 0, "vectors_beyond_the_ids": 0,
    "entries_of_the_older_shape": 0,
}
_NOT_DEPOSITABLE = {
    "vectors_missing": "fired nodes came without a vector (the mind held none)",
    "vectors_unusable": "vectors failed the check before the intake (length, finite numbers, not all zero) and were passed",
    "vectors_beyond_the_ids": "vectors belong to no fired node the entry names and were not deposited",
    "entries_of_the_older_shape": "entries of the older shape (ids without vectors)",
}


class ElmerHook(OpenClawAdapter):
    """OpenClaw skill hook for the Elmer cognitive substrate.

    Extends OpenClawAdapter with:
      - §6.1 SubstrateSignal format (flat scored fields)
      - §7 Autonomic modulation (read-only)
      - §8 Full pipeline chaining (sensory → inference → memory → identity)
      - §14 Threshold-aware health reporting

    Ref: PRD §7, §9
    """

    MODULE_ID = "elmer"
    SKIP_ECOSYSTEM = True
    SKILL_NAME = "Elmer Cognitive Substrate"
    WORKSPACE_ENV = "ELMER_WORKSPACE_DIR"
    DEFAULT_WORKSPACE = "~/.openclaw/elmer"

    _instance: Optional["ElmerHook"] = None

    def __init__(
        self,
        config: Optional[ElmerConfig] = None,
    ) -> None:
        self._elmer_config = config or load_config()

        super().__init__()

        self._engine = ElmerEngine(config=self._elmer_config)
        # Autonomic state read via ng_autonomic.read_state() (read-only, PRD §7)

        # Pipelines  (PRD §8)
        self._sensory = SensoryPipeline()
        self._inference = InferencePipeline()
        self._health = HealthPipeline()
        self._memory = MemoryPipeline()
        self._identity = IdentityPipeline()

        # Pin Elmer's modules under names the fan-out won't stash.
        # The fan-out clears generic prefixes (core, pipelines, runtime, etc.)
        # from sys.modules between each module's _module_on_message call.
        # Pinning them under _elmer_pinned_* keeps them alive so lazy imports
        # inside process_text() can find them.
        import sys as _sys
        for mod_name in list(_sys.modules.keys()):
            if any(mod_name == p or mod_name.startswith(p + ".")
                   for p in ("core", "pipelines", "runtime")):
                _sys.modules[f"_elmer_pinned_{mod_name}"] = _sys.modules[mod_name]

        self._started = False

        # --- #329 Commons bucket + deposit: NG metrics in / Elmer health out ---
        # Bucket: mirrors THC's _substrate_novelty pattern. Reads metrics:neurograph:*
        # from Commons on each pulse — live substrate-health feed even when tracts dark.
        # Deposit: salience-gated health assessments out → THC diagnosis + Immunis correlation.
        self._commons_seen: set = set()
        self._commons_substrate_novelty: float = 1.0  # EWMA, starts high (unknown=novel)
        try:
            from ng_salience_gate import SalienceGate as _SG
            self._health_gate = _SG(
                "elmer", _elmer_health_surprise,
                agg_fields=("coherence_score", "health_score", "anomaly_level",
                            "novelty", "confidence", "severity"),
            )
        except Exception:
            self._health_gate = None

        # --- #109 Pulse loop infrastructure ---
        self._shutdown_event = threading.Event()
        self._in_conversation = False
        self._init_intake_state()
        self._resting_interval = 30.0
        self._conversation_interval = 10.0

        # [2026-03-29] Fan-out context: start engine WITHOUT brains.
        # Brain sockets (~1.3GB for two 0.5B models) cause OOM when loaded
        # in-process with NeuroGraph + 7 other module hooks during init spikes.
        # Engine starts with lightweight sockets (Comprehension, Monitoring,
        # Myelination, Tuning) + KISS observation. process_text() runs.
        # Standalone Elmer loads brains in background thread.
        import os
        self._in_fanout = os.environ.get("NEUROGRAPH_FANOUT_CONTEXT") == "1"

        if self._in_fanout:
            # Fan-out context: start engine immediately, skip brains
            try:
                self._engine.start(skip_brains=True)
                self._started = True
                logger.info("Elmer: engine started (fan-out context — no brains, KISS active)")
            except Exception as exc:
                logger.error("Elmer: the engine did not start; Elmer stays off, nothing tries again: %s: %s", type(exc).__name__, exc)

            # Delayed brain load — wait for all modules to settle + GC,
            # then load brains into the already-running engine.
            # Builder CC confirmed: ~9.5GB free at steady state, brains
            # add ~1.3GB. Elmer loads last, so by the time this fires
            # all other modules have initialized. 60s delay for safety.
            def _delayed_brain_load():
                import gc, time
                try:
                    if self._shutdown_event.wait(60):  # Let all modules settle
                        return  # stop() was called meanwhile: nothing is loaded into an engine that is ending
                    gc.collect()
                    with open("/tmp/elmer_eager.log", "a") as _f:
                        _f.write(f"[{__import__('datetime').datetime.now()}] Delayed brain load starting (fan-out context)...\n")
                    self._engine.load_brains()

                    # Wire Tonic engine to BrainSwitcher — direct reference,
                    # no threads, no timers, no hunting through globals.
                    try:
                        import sys as _sys
                        main_mod = _sys.modules.get('__main__')
                        mem = getattr(main_mod, '_memory', None)
                        logger.info("Tonic wiring: _memory=%s", type(mem).__name__ if mem else None)
                        if mem:
                            tonic = getattr(mem, '_tonic_thread', None)
                            logger.info("Tonic wiring: _tonic_thread=%s", type(tonic).__name__ if tonic else None)
                            if tonic:
                                tonic_engine = getattr(tonic, '_latent_engine', None)
                                logger.info("Tonic wiring: _latent_engine=%s", type(tonic_engine).__name__ if tonic_engine else None)
                                if tonic_engine:
                                    self._engine.set_tonic_engine(tonic_engine)
                                    logger.info("Tonic wired to BrainSwitcher — hot-swap active")
                                else:
                                    logger.warning("Tonic wiring: _latent_engine is None")
                            else:
                                logger.warning("Tonic wiring: _tonic_thread is None")
                        else:
                            logger.warning("Tonic wiring: _memory is None")
                    except Exception as exc:
                        logger.warning("Tonic wiring failed: %s", exc)

                    # Register CC's Tonic for body sharing (#159) — independent of Syl's.
                    # cc_ng_host is already imported in neurograph_rpc.py; sys.modules lookup
                    # is safe in namespace-isolated fan-out context.
                    try:
                        import sys as _sys
                        def cc_tonic_engine():
                            cc_mod = _sys.modules.get('cc_ng_host')
                            cc_state = getattr(cc_mod, '_STATE', None)
                            cc_ng = getattr(cc_state, 'cc_ng', None)
                            cc_tt = getattr(cc_ng, '_tonic_thread', None)
                            return getattr(cc_tt, '_latent_engine', None)
                        self._engine.set_tonic_engine_provider("cc", cc_tonic_engine)
                        logger.info("CC Tonic discovery registered with BrainSwitcher (#426)")
                    except Exception as _ccte:
                        logger.warning("CC Tonic BrainSwitcher registration failed: %s", _ccte)

                    with open("/tmp/elmer_eager.log", "a") as _f:
                        _f.write(f"[{__import__('datetime').datetime.now()}] Delayed brain load SUCCEEDED\n")
                except Exception as exc:
                    with open("/tmp/elmer_eager.log", "a") as _f:
                        import traceback
                        _f.write(f"[{__import__('datetime').datetime.now()}] Delayed brain load FAILED: {exc}\n")
                        _f.write(traceback.format_exc() + "\n")
                    logger.warning("Delayed brain load failed: %s", exc)
            self._brains_thread = threading.Thread(target=_delayed_brain_load, name="elmer-delayed-brains", daemon=True)
            self._brains_thread.start()
        else:
            # Standalone: start engine with brains in background thread
            def _deferred_start():
                if self._shutdown_event.is_set():
                    return  # stop() was called before thread ran — bail cleanly
                try:
                    with open("/tmp/elmer_eager.log", "a") as _f:
                        _f.write(f"[{__import__('datetime').datetime.now()}] Eager start beginning (background)...\n")
                    self.start()
                    with open("/tmp/elmer_eager.log", "a") as _f:
                        _f.write(f"[{__import__('datetime').datetime.now()}] Eager start SUCCEEDED\n")
                except Exception as exc:
                    with open("/tmp/elmer_eager.log", "a") as _f:
                        import traceback
                        _f.write(f"[{__import__('datetime').datetime.now()}] Eager start FAILED: {exc}\n")
                        _f.write(traceback.format_exc() + "\n")
                    logger.error("Elmer: the engine did not start; Elmer stays off, nothing tries again: %s: %s", type(exc).__name__, exc)
            t = threading.Thread(target=_deferred_start, name="elmer-eager-start", daemon=True)
            t.start()

        # --- #109 Start pulse loop daemon thread ---
        self._pulse_thread = threading.Thread(
            target=self._pulse_loop, name="elmer-pulse", daemon=True
        )
        self._pulse_thread.start()
        logger.info("Elmer: pulse loop started (resting=%.0fs, conversation=%.0fs)",
                     self._resting_interval, self._conversation_interval)

    # -----------------------------------------------------------------
    # #109 Pulse loop — organ alive between conversations
    # -----------------------------------------------------------------

    def _pulse_loop(self):
        """Continuous brainstem function — drain tracts, monitor topology.

        Follows the Tonic pattern: daemon thread with shutdown event wait.
        Each cycle does real domain work regardless of conversation state.
        """
        while not self._shutdown_event.is_set():
            try:
                self._pulse_cycle()
            except Exception as exc:
                self._pulse_errors += 1
                self._say(logging.ERROR, "pulse", "Elmer: a pulse cycle failed (%s: %s); %d so far",
                          type(exc).__name__, exc, self._pulse_errors)
            interval = (
                self._conversation_interval
                if self._in_conversation
                else self._resting_interval
            )
            self._shutdown_event.wait(timeout=interval)

    def _arousal(self) -> str:
        """#328 Step 2: current arousal from the Commons (the vagus bucket). Elmer reads, never writes.
        Immunis (sole authority) deposits autonomic:arousal; Elmer buckets it via read_arousal,
        replacing ng_autonomic.read_state() file reads. Fail-soft → PARASYMPATHETIC.
        """
        try:
            from commons import get_commons
            _c = get_commons()
            return _c.read_arousal() if _c is not None else "PARASYMPATHETIC"
        except Exception:
            return "PARASYMPATHETIC"

    def _pulse_cycle(self):
        """One pulse cycle — drain River tracts, absorb raw events into substrate.

        ProtoUniBrain Lenia runs autonomously on the engine's brain drain idle
        branch (engine.py _drain_loop empty_snapshot path, 60s interval) — no
        pulse injection needed. The classified label removed here was LAW 7 violation.
        """
        # Drain tracts. Calls _on_river_events() for LAW 7-compliant absorption.
        self._drain_river()
        # Bucket NG substrate metrics from the Commons (#329).
        self._bucket_commons_substrate()
        # Deposit Elmer's substrate health to Commons for THC/Immunis (#329).
        self._deposit_health_to_commons()
        # The mind's own conduit, after them: a backlog can then never keep the pulse from its other tasks. The ONE call site;
        # it lives on this pulse (LAW 8), not under a text turn.
        self._take_in_conduit()
        # What Elmer learned goes to disk: a task of its own, outside the conduit's share of the time, whatever it was learned from.
        self._save_own_substrate()
        self._owed()

    def _owed(self, now: bool = False) -> None:
        """What the quiet minutes held back, of this hook's lines and of its reader's."""
        for say in (self._say, self._conduit._say):
            say.owed(now)

    def _bucket_commons_substrate(self) -> None:
        """Bucket NG substrate metrics from the Commons → _commons_substrate_novelty EWMA.

        Mirrors THC's _bucket_commons_novelty(). Reads metrics:neurograph:* deposits
        (salience-gated by NG's _metrics_gate, every ~2s on the autonomous pulse).
        Updates _commons_substrate_novelty — an EWMA of substrate surprise visible to
        health() and the operator. Fail-soft: bucket failures never break the pulse.
        """
        try:
            from commons import get_commons
            commons = get_commons()
        except Exception:
            return
        if commons is None:
            return
        try:
            recs = commons.bucket_recent(limit=50, with_metadata=True)
        except Exception as exc:
            logger.debug("Elmer Commons substrate bucket failed: %s", exc)
            return
        for target_id, _w, _r, meta in recs:
            if not target_id.startswith("metrics:neurograph:") or target_id in self._commons_seen:
                continue
            self._commons_seen.add(target_id)
            surprise = self._surprise_from_substrate_metric(meta)
            if surprise is not None:
                self._commons_substrate_novelty = (
                    0.8 * self._commons_substrate_novelty + 0.2 * surprise
                )
        if len(self._commons_seen) > 4096:
            self._commons_seen = set(list(self._commons_seen)[-2048:])

    def _deposit_health_to_commons(self) -> None:
        """Deposit Elmer's substrate health assessment to Commons (salience-gated).

        THC buckets from elmer:* for diagnosis. Immunis buckets for threat correlation.
        The salience gate (keyed on coherence deviation from COHERENCE_HEALTHY = 0.70)
        emits granular anomaly deposits when health degrades, nominal aggregates when stable.
        Fail-soft: gate failures never break the pulse.
        """
        if not self._started or self._health_gate is None:
            return
        health_signal = self._health.check()
        metrics = {
            "coherence_score": health_signal.coherence_score,
            "health_score": health_signal.health_score,
            "anomaly_level": health_signal.anomaly_level,
            "novelty": health_signal.novelty,
            "confidence": health_signal.confidence,
            "severity": health_signal.severity,
        }
        try:
            self._health_gate.observe(metrics)
        except Exception as exc:
            logger.debug("Elmer health deposit failed: %s", exc)

    @staticmethod
    def _surprise_from_substrate_metric(meta) -> "Optional[float]":
        """Extract NG's surprise ratio from a bucketed salience-gate metric deposit.

        Mirrors THC's _surprise_from_metric() exactly. Producer is ng_salience_gate.py:
          anomaly  → meta["signal"] (the surprise ratio from the gate's own signal)
          nominal  → predictions_surprised / (predictions_confirmed + predictions_surprised)
        """
        if not isinstance(meta, dict):
            return None
        if meta.get("salience") == "anomaly" and "signal" in meta:
            return float(meta["signal"])
        agg = meta.get("aggregate") if meta.get("salience") == "nominal" else None
        if isinstance(agg, dict):
            c = agg.get("predictions_confirmed", 0)
            s = agg.get("predictions_surprised", 0)
            t = c + s
            return (s / t) if t else 0.0
        return None

    def _init_intake_state(self) -> None:
        """The River intake's counts, the conduit's one reader, and what is known of the substrate's last save."""
        self._river_events_seen = 0           # events handed to _on_river_events
        self._river_events_deposited = 0      # of those, deposited into Elmer's substrate
        self._river_events_constitutional = 0 # of those, that landed on a rim node (nothing learned; not a deposit)
        self._river_events_no_embedding = 0   # events that carried no vector (skipped)
        self._river_events_failed = 0         # events not taken in (ERROR)
        self._river_events_no_substrate = 0   # of those, because there was no substrate to take them in
        self._pulse_errors = 0                # pulse cycles that raised (ERROR)
        self._say = Say(logger)               # at once, then one line a minute per kind
        self._conduit = MindConduitReader()   # the one reader of the mind's conduit (this pulse's thread only)
        self._conduit_counts = dict(_CONDUIT_COUNTS)
        self._stall: Optional[Dict[str, Any]] = None   # the entry this reader cannot get past: place, its vectors, since when
        self._heard = 0                       # how far the body heard while nothing could be taken in
        self._saved_outcomes: Optional[int] = None     # the outcome count in the saved file, as last read from it
        self._saved_at: Optional[float] = None         # when a save was last verified in this process
        self._save_counts = {"substrate_saves": 0, "substrate_save_failures": 0, "substrate_save_ms_last": 0.0, "substrate_save_ms_max": 0.0}

    def _take_in_conduit(self) -> None:
        """Take in what the mind did: each entry's fired-node vectors, raw, in firing order, through _on_river_events()."""
        if not self._started:
            return                                      # the engine is still starting, or was stopped: the file keeps it all
        interval = self._conversation_interval if self._in_conversation else self._resting_interval
        t0 = time.monotonic()
        until = t0 + _CONDUIT_PULSE_SHARE * interval
        c, reader, newest = self._conduit_counts, self._conduit, None
        try:
            if not reader.begin():
                return
            broken = self._rim_problem()                # no substrate at all is one such problem
            if broken is not None:
                newest = self._only_hear(until, broken)
                return
            if self._stall is not None and self._stall["place"] == "the rim":
                self._stall = None
            self._heard = 0
            for frame in reader.frames():
                if self._shutdown_event.is_set():
                    c["passes_cut_by_the_stop"] += 1
                    break
                if not self._take_in_frame(frame):
                    break
                self._stall = None
                if getattr(frame.entry, "entry_type", None) == _ENTRY_TOPOLOGY:
                    newest = frame.entry
                if time.monotonic() >= until and not frame.tail:      # after a tail nothing follows: finish() is tried now, not never
                    c["passes_ended_by_their_time"] += 1
                    break
            else:
                reader.finish()
        except Exception as exc:
            c["pass_failures"] += 1
            self._say(logging.ERROR, "pass", "Mind conduit: a pass failed (%s: %s); the place it had reached stands; %d failures so far",
                      type(exc).__name__, exc, c["pass_failures"])
        finally:
            reader.close()
            if newest is not None:
                self._offer_to_the_body(newest)
            ms = int((time.monotonic() - t0) * 1000)
            c["passes"] += 1
            c["pass_ms_sum"] += ms
            c["pass_ms_max"] = max(c["pass_ms_max"], ms)

    def _take_in_frame(self, frame: Any) -> bool:
        """One stretch of the file. True = taken in, or passed because the fault is its own. False = stop; the place stands."""
        c, reader = self._conduit_counts, self._conduit
        if frame.entry is None and frame.what in reader.PASSED:
            return reader.ack(frame)                    # damage: counted and said there
        if frame.entry is None:
            return self._refused_by_the_intake(frame, None, frame.what)
        if getattr(frame.entry, "entry_type", None) != _ENTRY_TOPOLOGY:
            reader.counts["entries_of_another_type"] += 1
            self._say(logging.WARNING, "other_type", "Mind conduit: an entry of another type at %d was passed; %d so far",
                      frame.start, reader.counts["entries_of_another_type"], at=frame.start)
            return reader.ack(frame)
        if self._stall is not None and self._stall["place"] == (frame.start, frame.entry.timestamp) and self._stall["left"] is not None:
            events = self._stall["left"]                # all of it again, but not unpacked and counted again
        else:
            try:
                events = self._vectors_of(frame)
            except EntryFault as exc:
                c["entries_not_unpackable"] += 1
                self._say(logging.ERROR, "unpack", "Mind conduit: the entry at %d is whole but cannot be unpacked (%s): passed; %d so "
                          "far", frame.start, exc, c["entries_not_unpackable"], at=frame.start)
                return reader.ack(frame)
            except Exception as exc:
                return self._refused_by_the_intake(frame, None, "this reader cannot read it (%s: %s)" % (type(exc).__name__, exc))
        if not reader.hold(frame):
            return False
        none_before = self._river_events_no_substrate
        try:
            left = self._on_river_events(events)
        except Exception as exc:
            return self._refused_by_the_intake(frame, events, "the intake failed as a whole (%s: %s)" % (type(exc).__name__, exc))
        if self._river_events_no_substrate > none_before:       # not a refusal: nobody was there to refuse
            return self._refused_by_the_intake(frame, events, "there was no substrate to take it in")
        if left:                                        # the architect's ruling of 2026-12-30: counted, said, passed
            c["entries_refused_by_the_intake"] += 1
            c["vectors_refused_by_the_intake"] += len(left)
            self._say(logging.ERROR, "refused", "Mind conduit: the entry at %d: the intake refuses %d of its %d checked vectors: passed; %d entries, %d "
                      "vectors so far", frame.start, len(left), len(events), c["entries_refused_by_the_intake"], c["vectors_refused_by_the_intake"], at=frame.start)
        return reader.ack(frame)

    def _refused_by_the_intake(self, frame: Any, left: Optional[list], why: str) -> bool:
        """This reader's own failure, not the entry's and not a refusal of single vectors (those are passed, see _take_in_frame): it cannot
        read the entry (left None), the intake failed as a whole, or there was no substrate (left = all its vectors). Nothing is passed and
        nothing moves; Elmer stays deaf and says since when; the whole entry is offered again at the next pulse.
        """
        age = self._stalled((frame.start, getattr(frame.entry, "timestamp", None)), left)
        self._conduit_counts["passes_stalled"] += 1
        self._say(logging.ERROR, "stall", "Mind conduit: the entry at %d: %s; nothing is taken in from here on, for %.0f s now",
                  frame.start, why, age, at=frame.start)
        return False

    def _stalled(self, place: Any, left: Optional[list] = None) -> float:
        """Nothing is taken in, at this place: since when, in seconds."""
        since = self._stall["since"] if self._stall is not None and self._stall["place"] == place else time.monotonic()
        self._stall = {"place": place, "left": left, "since": since}
        return time.monotonic() - since

    def _vectors_of(self, frame: Any) -> list:
        """The entry's vectors as River events, in firing order: no target, no label, no success: the entry carries none."""
        c = self._conduit_counts
        before = dict(c)
        ng = getattr(getattr(self._engine, "_ecosystem", None), "_ng", None)
        try:
            vectors = fired_vectors(frame.entry, getattr(ng, "_embedding_dim", None), c)
        except Exception:
            c.update(before)                            # an entry that is offered again is not counted twice
            raise
        for key, text in _NOT_DEPOSITABLE.items():
            if c[key] > before[key]:
                self._say(logging.ERROR if key == "vectors_unusable" else logging.WARNING, key, "Mind conduit: %d %s on the entry at %d; "
                          "%d so far", c[key] - before[key], text, frame.start, c[key], at=frame.start)
        return [{"embedding": v} for v in vectors]

    def _only_hear(self, until: float, broken: str) -> Any:
        """Nothing can be taken in: nothing is deposited and the place stands. The body still hears the newest entry (returned):
        the rim bounds what is taken out as intent, never what is perceived."""
        self._conduit_counts["passes_refused"] += 1
        self._say(logging.ERROR, "rim", "Mind conduit: NOTHING is taken in: the Cricket rim is not whole: %s. It stays in the file (%d "
                  "passes so far, for %.0f s now)", broken, self._conduit_counts["passes_refused"], self._stalled("the rim"))
        newest = None
        for frame in self._conduit.frames(max(self._heard, self._conduit.position)):
            if getattr(frame.entry, "entry_type", None) == _ENTRY_TOPOLOGY:
                newest = frame.entry
            self._heard = frame.end
            if self._shutdown_event.is_set() or time.monotonic() >= until:
                break
        return newest

    def _offer_to_the_body(self, entry: Any) -> None:
        """Hand the newest entry to the proto socket for its encoder, if a body is there."""
        c = self._conduit_counts
        try:
            manager = getattr(self._engine, "_socket_manager", None)
            sock = manager.get_socket("elmer:proto_unibrain") if manager is not None else None
            if sock is None:
                c["passes_without_a_body"] += 1         # a state, not a loss: the vectors were taken in all the same
                return
            sock.offer_entry(entry)
        except Exception as exc:
            c["body_offers_failed"] += 1
            self._say(logging.ERROR, "offer", "Mind conduit: the newest entry could not be given to the body's encoder (%s: %s); %d so far",
                      type(exc).__name__, exc, c["body_offers_failed"])

    def _rim_problem(self) -> Optional[str]:
        """None when every entry of the rim file is in Elmer's ONE substrate instance as a frozen node, else what is wrong.

        Identity, not number: each entry's own key (the vendored seeding's: _normalize, then _hash_embedding) must have a
        node flagged constitutional. Read under the ecosystem's own operation lock.
        """
        try:
            entries = self._engine._load_constitutional_embeddings()
            if len(entries) != _RIM_ENTRIES_REQUIRED:
                return "the rim file gives %d entries, not %d" % (len(entries), _RIM_ENTRIES_REQUIRED)
            eco = self._engine._ecosystem
            with eco._ops_lock:
                ng = eco._ng
                frozen = {n.embedding_hash for n in ng.list_nodes(with_embedding=False) if n.constitutional}
                missing = [e for e in entries if e.get("embedding") is None
                           or ng._hash_embedding(ng._normalize(np.array(e["embedding"], dtype=np.float32))) not in frozen]
            if missing:
                return "%d of its %d entries are not seeded as frozen nodes (the first: category %s)" % (
                    len(missing), len(entries), missing[0].get("category"))
            return None
        except Exception as exc:
            return "it could not be inspected (%s: %s)" % (type(exc).__name__, exc)

    def _outcomes_on_disk(self, eco: Any) -> int:
        """The outcome count inside the file NGEcosystem.save() writes and load() read; 0 = there is no file."""
        import msgpack
        path = eco._ng.state_paths(str(eco._state_path))[0]
        if not os.path.exists(path):
            return 0
        with open(path, "rb") as f:
            return int(msgpack.unpackb(f.read(), raw=False, strict_map_key=False)["counters"]["total_outcomes"])

    def _save_own_substrate(self) -> bool:
        """Save Elmer's own substrate when it learned something since the last save, from any source. True = what it had learned
        when this began is on disk.

        The existing NGEcosystem.save(), nothing else. It returns nothing and only logs a failure, so what is on disk is read
        off the saved file itself: its own outcome count, before the first save (what was loaded) and after each one.
        """
        eco = getattr(self._engine, "_ecosystem", None) if self._started else None
        if eco is None or getattr(eco, "_ng", None) is None:
            return False
        c = self._save_counts
        try:
            learned = int(eco._ng.get_stats()["total_outcomes"])
            if self._saved_outcomes is None:
                self._saved_outcomes = self._outcomes_on_disk(eco)
            if learned == self._saved_outcomes:
                return True
            if learned < self._saved_outcomes:
                raise RuntimeError("the file holds %d outcomes, this substrate only %d: not written over" % (self._saved_outcomes, learned))
            t0 = time.monotonic()
            eco.save()
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            self._saved_outcomes = self._outcomes_on_disk(eco)
            if self._saved_outcomes < learned:
                raise OSError("the file holds %d outcomes, not %d (the ecosystem's own log says why)" % (self._saved_outcomes, learned))
            self._saved_at = time.time()
            c["substrate_saves"] += 1
            c["substrate_save_ms_last"], c["substrate_save_ms_max"] = ms, max(c["substrate_save_ms_max"], ms)
            return True
        except Exception as exc:
            c["substrate_save_failures"] += 1
            self._say(logging.ERROR, "save", "Elmer's substrate was NOT saved (%s: %s); the next pulse tries again; the last verified save: "
                      "%s; %d failures so far", type(exc).__name__, exc, self._last_save_said(), c["substrate_save_failures"])
            return False

    def _last_save_said(self) -> str:
        return "%.0f s ago" % (time.time() - self._saved_at) if self._saved_at is not None else "none in this process"

    def _substrate_save_status(self) -> Dict[str, Any]:
        """The last verified save and what was learned since. A crash loses that much, from ANY source."""
        out: Dict[str, Any] = dict(self._save_counts, a_crash_loses="what Elmer's substrate learned since its last save, from any source",
                                   last_verified_save_s_ago=None if self._saved_at is None else round(time.time() - self._saved_at))
        try:
            learned = int(self._engine._ecosystem._ng.get_stats()["total_outcomes"])
            out["outcomes_since_the_last_save"] = None if self._saved_outcomes is None else learned - self._saved_outcomes
        except Exception as exc:
            out["substrate_save_error"] = type(exc).__name__
        return out

    def _conduit_status(self) -> Dict[str, Any]:
        """Counts only: what was read off the mind's conduit, what became of it, and what the River intake did with events."""
        out: Dict[str, Any] = {
            "events_seen": self._river_events_seen,
            "embeddings_deposited": self._river_events_deposited,
            "deposits_that_hit_the_rim": self._river_events_constitutional,
            "events_without_embedding": self._river_events_no_embedding,
            "events_not_taken_in": self._river_events_failed,
            "events_without_a_substrate": self._river_events_no_substrate,
            "pulse_errors": self._pulse_errors,
            "rim": self._rim_problem() or "whole",
        }
        out.update(self._conduit_counts)
        out.update(self._conduit.status())
        out["stalled_for_s"] = None if self._stall is None else round(time.monotonic() - self._stall["since"])
        out.update(self._substrate_save_status())
        try:
            manager = getattr(self._engine, "_socket_manager", None)
            sock = manager.get_socket("elmer:proto_unibrain") if manager is not None else None
            if sock is not None:
                out.update(sock.encoder_status())
        except Exception as exc:
            out["socket_status_error"] = type(exc).__name__
        return out

    def _on_river_events(self, events: list) -> list:
        """Absorb raw River topology into Elmer's substrate. Restores #154.

        Law 7: BTF event embeddings are raw experience from peer module deposits.
        Record directly — no sensory pipeline classification before deposit.
        Events without embeddings are skipped (hash fallback is not a substitute
        for a missing raw signal — would deposit noise, not experience).

        Returns the events that were NOT taken in (none of their effect reached the substrate); [] = all were.
        """
        if not events:
            return []
        eco = getattr(self._engine, '_ecosystem', None)
        if not self._started or eco is None:
            self._river_events_failed += len(events)
            self._river_events_no_substrate += len(events)
            self._say(logging.ERROR, "no_substrate", "River intake: %d events were not taken in: %s; %d so far", len(events),
                      "Elmer is not started" if not self._started else "there is no substrate instance", self._river_events_failed)
            return list(events)
        left = []
        for event in events:
            try:
                # Handle typed BTF objects and legacy dicts
                if hasattr(event, 'embedding_as_numpy'):
                    emb = event.embedding_as_numpy()
                elif isinstance(event, dict):
                    raw = event.get('embedding')
                    emb = np.asarray(raw, dtype=np.float32) if raw is not None else None
                else:
                    emb = None
                self._river_events_seen += 1
                if emb is None or not len(emb):
                    self._river_events_no_embedding += 1
                    self._say(logging.WARNING, "no_embedding", "River intake: an event without an embedding was skipped; %d so far",
                              self._river_events_no_embedding)
                    continue
                target_id = (event.get('target_id', 'river:event') if isinstance(event, dict)
                             else getattr(event, 'target_id', 'river:event'))
                success = (event.get('success', True) if isinstance(event, dict)
                           else bool(getattr(event, 'success', True)))
                result = eco.record_outcome(
                    embedding=np.asarray(emb, dtype=np.float32),
                    target_id=target_id,
                    success=success,
                )
                if not result:                  # the ecosystem's own answer when it holds no NG-Lite: no deposit was made
                    left.append(event)
                    self._river_events_failed += 1
                    self._river_events_no_substrate += 1
                    self._say(logging.ERROR, "no_ng", "River intake: the ecosystem holds no substrate: an event was not taken in; "
                              "%d so far", self._river_events_failed)
                    continue
                # A deposit that landed on a rim node: the vendored NG-Lite learned nothing from it. Counted apart, never
                # as deposited: no `violation:` deposit and no arousal write from this path (addendum 2.4).
                if result.get("constitutional"):
                    self._river_events_constitutional += 1
                else:
                    self._river_events_deposited += 1
            except Exception as exc:
                left.append(event)
                self._river_events_failed += 1
                self._say(logging.ERROR, "absorb", "River event absorption error: %s (%d failures so far)",
                          exc, self._river_events_failed)
        return left

    def on_conversation_started(self):
        """Mode swap: shorter pulse interval during active conversation."""
        self._in_conversation = True
        logger.debug("Elmer: conversation started — pulse interval %.0fs",
                      self._conversation_interval)

    def on_conversation_ended(self):
        """Mode swap: longer pulse interval between conversations."""
        self._in_conversation = False
        logger.debug("Elmer: conversation ended — pulse interval %.0fs",
                      self._resting_interval)

    # -----------------------------------------------------------------
    # Singleton
    # -----------------------------------------------------------------

    @classmethod
    def get_instance(cls, config: Optional[ElmerConfig] = None) -> "ElmerHook":
        if cls._instance is None:
            cls._instance = cls(config=config)
        return cls._instance

    @classmethod
    def reset_instance(cls) -> None:
        if cls._instance is not None:
            cls._instance.stop()
        cls._instance = None

    # -----------------------------------------------------------------
    # Embedding (OpenClawAdapter abstract method)
    # -----------------------------------------------------------------

    def _embed(self, text: str) -> np.ndarray:
        """Embed text via ng_embed (centralized ecosystem embedding).

        Ecosystem standard: Snowflake/snowflake-arctic-embed-m-v1.5 (768-dim).
        ONNX Runtime, no torch dependency. Fail-closed: let embed errors raise.

        # ---- Changelog ----
        # [2026-09-22] Chief CC — fail-closed _embed (Packet 022 addendum)
        # What: Removed SHA256 hash fallback; _embed now delegates directly to ng_embed.embed.
        # Why: Hash fallback masked EmbeddingUnavailableError and violated LAW 4. QuantumGraph
        #      canonicalized this pattern at f03f611; Josh requested all hooks use one canonical
        #      _embed.
        # How: Direct import+call; exceptions propagate to caller. Tests updated.
        # -------------------
        """
        from ng_embed import embed
        return embed(text)

    # -----------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------

    def start(self) -> Dict[str, Any]:
        """Start the Elmer engine and all subsystems.

        Called eagerly from __init__ — Elmer is the brainstem,
        it should always be on.  Brain sockets (frozen ElmerBrain +
        living ProtoUniBrain with Lenia dynamics) need every cycle
        they can get.
        """
        if self._started:
            return {"status": "already_started"}
        result = self._engine.start()
        if self._engine._starting or not self._engine._started:
            return result                               # another start is under way (or has just failed): the mark is its to set
        self._started = True
        logger.info("ElmerHook started (eager — brainstem always on)")
        return result

    def stop(self, tear_down: bool = True) -> bool:
        """End this hook's threads, save what Elmer learned, then stop the engine. True = everything ended and is on disk.

        tear_down=False: a worker Elmer cannot see (the Tonic's) may still use the body, its host says: save, leave the body.

        Saving is not tearing down. A worker that has not ended keeps everything it uses: nothing is unloaded, unhooked or
        written under it (addendum 20 G); the process's exit ends it.
        """
        try:
            return self._stop(tear_down)
        finally:
            self._owed(now=True)

    def _stop(self, tear_down: bool) -> bool:
        self._shutdown_event.set()
        deadline = time.monotonic() + _STOP_WAIT_S
        alive = []
        for name in ("_pulse_thread", "_brains_thread"):
            t = getattr(self, name, None)
            if t is not None and t is not threading.current_thread():
                t.join(max(0.0, deadline - time.monotonic()))
                if t.is_alive():
                    alive.append(t.name)
        if not self._started:
            return not alive
        pulse = getattr(self, "_pulse_thread", None)
        if pulse is not None and pulse.name in alive:
            logger.error("Elmer: the pulse did not end within %.0f s: nothing is saved and nothing torn down under it; the last verified "
                         "save of its substrate: %s", _STOP_WAIT_S, self._last_save_said())
            return False
        self._save_own_substrate()                      # first: ending the body can take long
        if alive or not tear_down:
            logger.error("Elmer: %s: the body is not unloaded under it", "%s did not end within %.0f s" % (", ".join(alive), _STOP_WAIT_S)
                         if alive else "its host does not know the Tonic to be done with the body")
            return False
        ended = self._engine.stop(save=False) is not False
        saved = self._save_own_substrate()              # again: what a last pass of the body taught; nothing when there is nothing new
        if not ended:
            logger.error("ElmerHook: NOT stopped: its engine has not ended")
            return False
        self._started = False
        logger.info("ElmerHook stopped%s", "" if saved else "; its substrate is NOT saved (see above)")
        return saved

    # -----------------------------------------------------------------
    # OpenClawAdapter overrides  (PRD §7, §8)
    # -----------------------------------------------------------------

    def _module_on_message(self, text: str, embedding: np.ndarray) -> Dict[str, Any]:
        """Route through the engine — pipelines + sockets + brain sockets.

        The engine runs the full processing chain: sensory → GraphSnapshot →
        socket routing (including frozen ElmerBrain + living ProtoUniBrain
        with Lenia dynamics) → inference → memory → identity → ecosystem.
        """
        # Restore pinned modules — fan-out stashes core/pipelines/runtime
        # between calls. Re-inject them so the engine can function.
        import sys as _sys
        for mod_name in list(_sys.modules.keys()):
            if mod_name.startswith("_elmer_pinned_"):
                real_name = mod_name[len("_elmer_pinned_"):]
                _sys.modules[real_name] = _sys.modules[mod_name]

        # If engine isn't ready yet (background start still loading),
        # fall back to lightweight pipeline processing
        if not self._started:
            result: Dict[str, Any] = {}
            self._process_message(text, embedding, result)
            return result

        try:
            engine_result = self._engine.process_text(text)

            return {
                "elmer": {
                    "pipelines_active": True,
                    "autonomic_state": engine_result.get("autonomic_state", "PARASYMPATHETIC"),
                    "process_id": engine_result.get("process_id"),
                    "socket_outputs": engine_result.get("socket_outputs"),
                },
                "_substrate_target_id": "elmer:substrate_input",
                "_substrate_success": True,
            }

        except Exception as exc:
            logger.warning("Engine processing failed: %s", exc)
            return {
                "elmer": {"pipelines_active": False, "error": str(exc)},
                "_substrate_target_id": "elmer:substrate_input",
                "_substrate_success": False,
            }

    def _process_message(
        self,
        text: str,
        embedding: np.ndarray,
        result: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Legacy pipeline path — retained for direct OpenClaw skill calls.

        Fan-out messages now go through _module_on_message → engine.
        This path is only hit if OpenClaw invokes the skill directly.
        """
        try:
            autonomic_state = self._arousal()
            sensory_signal = self._sensory.process(text)
            inference_signal = self._inference.process(sensory_signal)
            self._memory.store(inference_signal)

            result["elmer"] = {
                "sensory_signal": sensory_signal.signal_id,
                "inference_signal": inference_signal.signal_id,
                "pipelines_active": True,
                "autonomic_state": autonomic_state,
                "coherence_score": inference_signal.coherence_score,
                "coherence_status": inference_signal.coherence_status,
            }

        except Exception as exc:
            logger.warning("Pipeline processing failed: %s", exc)
            result["elmer"] = {"pipelines_active": False, "error": str(exc)}

        elmer_data = result.get("elmer", {})
        status = elmer_data.get("coherence_status", "healthy")
        result["_substrate_target_id"] = f"elmer:health:{status}"
        result["_substrate_success"] = elmer_data.get("pipelines_active", False)

        return result

    def _enrich_context(
        self,
        text: str,
        embedding: np.ndarray,
        context: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Add Elmer-specific context (memory, identity, autonomic)."""
        try:
            # Memory recall
            memory_signal = self._memory.recall(text)
            context["memory"] = memory_signal.metadata

            # Identity context
            identity_signal = self._identity.query()
            context["identity"] = identity_signal.metadata.get("identity", {})

            # Autonomic awareness  (PRD §7)
            autonomic_state = self._arousal()
            context["autonomic_state"] = autonomic_state

        except Exception as exc:
            logger.debug("Context enrichment failed: %s", exc)

        return context

    def _derive_target(self, text: str) -> str:
        return "elmer:substrate_input"

    # -----------------------------------------------------------------
    # Health  (PRD §14)
    # -----------------------------------------------------------------

    def _module_stats(self) -> Dict[str, Any]:
        """Elmer-specific stats — sockets, ProtoUniBrain, pipelines, autonomic."""
        if not self._started:
            return {"started": False}
        h = self._engine.health()
        sockets = h.get("sockets") or {}
        brain = h.get("brain") or {}
        pipelines = h.get("pipelines") or {}
        return {
            "started": True,
            "mind_conduit": self._conduit_status(),
            "autonomic_state": h.get("autonomic_state", "PARASYMPATHETIC"),
            "process_count": h.get("process_count", 0),
            "proto_unibrain": sockets.get("elmer:proto_unibrain", {}).get("status", "offline"),
            "sockets": {sid: s.get("status", "offline") for sid, s in sockets.items()},
            "brain": brain,
            "pipelines": {k: v.get("processed", 0) for k, v in pipelines.items() if isinstance(v, dict)},
        }

    # -----------------------------------------------------------------

    def health(self) -> Dict[str, Any]:
        """Comprehensive health report with §14 threshold status."""
        engine_health = self._engine.health() if self._started else {"status": "offline"}
        health_signal = self._health.check()

        return {
            "module": "elmer",
            "version": self._elmer_config.version,
            "started": self._started,
            "engine": engine_health,
            "pipelines": {
                "sensory": self._sensory.stats(),
                "inference": self._inference.stats(),
                "health": self._health.stats(),
                "memory": self._memory.stats(),
                "identity": self._identity.stats(),
            },
            "autonomic_state": self._arousal(),
            "coherence_status": health_signal.coherence_status,
            "commons_substrate_novelty": round(self._commons_substrate_novelty, 4),
            "ecosystem": self.stats(),
        }
