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
# [2026-12-29 22:48] DudeMan CC (laptop; brief conduit1229 addendum 18 A; law review 36) -- Elmer saves its own substrate on its own pulse
#   What: _save_own_substrate(), the pulse's last task and the first act of stop() after the pulse is joined: the existing
#         NGEcosystem.save(), only when something was deposited since the last save. A failure is an ERROR with a count and is
#         tried again. The status: age of the last save, deposits since it, saves, failures, the save's time.
#   Why:  hosted in the laptop daemon nothing ever saved it (its file was from 2026-10-16): the only save was the engine's
#         stop, which nobody called, and the adapter's every-10-messages save is off here (and would break LAW 8).
#   How:  no new writer, file or format; no vendored file touched. How often: at most once a pulse until the save's cost at
#         1,000 nodes is measured (every deposit waits on _ops_lock while it runs).
# [2026-12-29 22:40] DudeMan CC (laptop; brief conduit1229 addendum 17 point 1) -- a failing entry goes to the retry file at once
#   What: _take_in_frame() moves it (core/mind_conduit.py to_retry()) and goes on; _offer_the_retries(), after the conduit,
#         offers what waited there when the pulse began; only the vectors still owed are deposited.
# [2026-12-29 22:26] DudeMan CC (laptop; brief conduit1229 addendum 16 points 1, 3) -- one entry that cannot be taken in no longer stops the conduit
#   What: an entry with a vector that raises, is unusable, or whose payload cannot be unpacked is tried once a pulse and, by
#         the gateway drain's rule, moved whole to the quarantine (core/mind_conduit.py failed()). No substrate at all is not
#         counted against the entry. The status says when Elmer's substrate was last saved and what a crash loses.
#   Why:  it was retried for ever, and everything behind it waited.
# [2026-12-29 22:10] DudeMan CC (laptop; brief conduit1229 addendum 15 points 2, 3, 6; outside review 1: H3, H4, H5, M3, M6)
#   What: (1) _take_in_conduit(), the LAST task of the pulse: each entry is named in the cursor, deposited, then
#             acknowledged (core/mind_conduit.py); a pass uses at most half of the pulse's interval and leaves the rest in
#             the file. (2) A rim that is not whole: nothing deposited, nothing acknowledged, the vectors stay in the file.
#             (3) The rim is checked by the identity of its 22 entries, under the ecosystem's _ops_lock; a failed
#             inspection says its cause. (4) _on_river_events() returns the events it did not take in; an empty answer of
#             record_outcome() is not a deposit; a rim hit is counted apart. (5) stop() joins the pulse before the engine
#             is torn down. (6) Failures that were silent or DEBUG here are ERROR or WARNING, with counts.
#   Why:  acknowledged vectors were held only in memory; a refusal threw them away; a backlog could hold the pulse for
#         over a minute; the rim gate counted 22 of anything.
#   How:  the existing pulse and the existing intake; no new thread, no vendored file touched.
# [2026-12-29 18:56] DudeMan CC (laptop; brief conduit1229 addendum 14) -- a switch for the start-up updater: ELMER_AUTO_UPDATE
#   What: 0 / false / no / off = ng_updater is not imported and not called, and one INFO line says so. Unset or any
#         other value = exactly as before (the updater runs; live keeps it).
#   Why:  Josh, 2026-12-29: "Elmer's updater doesn't need to be on in a test environment... We want it in live, and
#         don't need it in runs". In test runs it copied older vendored files over the worktree's own, twice.
#   How:  one read of the environment at the one call site. ng_updater.py is not touched (LAW 2).
# [2026-12-29 17:16] DudeMan CC (laptop; brief conduit1229 addendum 12) -- words only: Elmer's NG-Lite instance is Elmer's
#   SUBSTRATE (the deposit goes in and it works it); the BUCKET is the scoop taken out (get_context).
# [2026-12-29 15:08] DudeMan CC (Claude Fable 5.2, laptop; brief conduit1229 addenda 6 + 7) -- the mind's fired-node
#   vectors reach Elmer's existing substrate through the existing River intake
#   What: (1) _pulse_cycle() hands the fired-node vectors the proto socket read off the mind's conduit to
#             _on_river_events() as events: ONE call, on the pulse thread (Elmer's own 30 s / 10 s clock), never under a
#             text turn. No second deposit loop, no second substrate instance, no new consumer.
#         (2) _on_river_events() (changed in place, LAW 3): an absorption error is a WARNING with a running count (was
#             DEBUG, silent); it counts events seen, deposited, deposits that came back `constitutional` (landed on a
#             rim node: learned nothing, by the vendored NG-Lite) and events without a vector. Its rules are unchanged:
#             the event's own target if it carries one, else 'river:event'; success defaults to True.
#         (3) No `violation:` deposit and no arousal write from this path: a rim hit is counted, nothing else.
#         (4) _module_stats() carries the counts under 'mind_conduit'.
#         (5) The conduit's vectors are deposited only when all 22 rim entries are seeded in the instance; otherwise
#             they are NOT deposited, counted (refused_rim_incomplete) and said at ERROR on every pulse that has any.
#   Why:  the Executive's addenda 6 and 7 with the architect's ruling ("Just deposits and buckets... all experience is
#         deposited raw, to be worked by the mind's own mechanisms").
#   How:  the vectors are taken from the socket's take_fired_embeddings() (core/proto_brain_socket.py), which owns the
#         conduit's only cursor. NOTHING READS THESE DEPOSITS AS INTENT YET: the only get_context call
#         (runtime/engine.py process_text) runs on text turns and this hook drops its result.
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
from core.mind_conduit import MindConduitReader, Say, fired_vectors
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

# How much of one pulse's interval the conduit may use (a share of the pulse's own time, not a count of entries). Half: the
# pulse then does its other tasks first, uses at most half an interval here, and sleeps a whole one, so a backlog is
# worked off for a third of the time. Measured 2026-12-30: 3.1 ms a vector while the mind's distinct patterns fit in the
# substrate's 1,000 nodes, 10 ms when they do not (each new one then drops the least used): 6.7 and 2.1 times the live
# mind's rate of about 1,000 vectors a minute. An entry that was begun is finished, so a pass can run over by one entry.
_CONDUIT_PULSE_SHARE = 0.5
_NO_ANSWER = "there is no substrate"          # not the entry's failure: it is not counted against it (#1302's distinction)
_ENTRY_TOPOLOGY = 2                         # the wheel's ENTRY_TOPOLOGY
_STOP_WAIT_S = 20.0                         # how long stop() waits for the pulse to finish the entry in hand

_CONDUIT_COUNTS = {
    "passes": 0, "pass_ms_sum": 0, "pass_ms_max": 0,
    "passes_ended_by_their_time": 0,        # the rest of the backlog stayed in the file for the next pulse
    "passes_cut_by_the_stop": 0, "passes_without_a_body": 0, "passes_refused": 0, "pass_failures": 0,
    "vectors_refused": 0,                   # waiting in the file because the rim is not whole (ERROR); not lost
    "fired_nodes": 0, "vectors_missing": 0, "vectors_unusable": 0, "vectors_beyond_the_ids": 0,
    "entries_of_the_older_shape": 0,
}
_NOT_DEPOSITABLE = {
    "vectors_missing": "fired nodes came without a vector (the mind held none)",
    "vectors_unusable": "vectors are not finite numbers of the substrate's own length and cannot be deposited",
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
                logger.warning("Elmer: fan-out engine start failed: %s", exc)

            # Delayed brain load — wait for all modules to settle + GC,
            # then load brains into the already-running engine.
            # Builder CC confirmed: ~9.5GB free at steady state, brains
            # add ~1.3GB. Elmer loads last, so by the time this fires
            # all other modules have initialized. 60s delay for safety.
            def _delayed_brain_load():
                import gc, time
                try:
                    time.sleep(60)  # Let all modules settle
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
            t = threading.Thread(target=_delayed_brain_load, name="elmer-delayed-brains", daemon=True)
            t.start()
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
                    logger.warning("Eager start failed (will retry on first message): %s", exc)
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
        self._note_what_was_loaded()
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
        """The River intake's counts and the conduit's one reader."""
        # River intake counts (numbers only; _conduit_status()).
        self._river_events_seen = 0           # events handed to _on_river_events
        self._river_events_deposited = 0      # of those, deposited into Elmer's substrate
        self._river_events_constitutional = 0 # of those, deposits that landed on a rim node (nothing learned)
        self._river_events_no_embedding = 0   # events that carried no vector (skipped, as before)
        self._river_events_failed = 0         # absorption errors (WARNING)
        self._pulse_errors = 0                # pulse cycles that raised (ERROR)
        self._say = Say(logger)               # at once, then one line a minute per kind
        self._conduit = MindConduitReader()   # the one reader of the mind's conduit (this pulse's thread only)
        self._conduit_counts = dict(_CONDUIT_COUNTS)
        self._saved_outcomes = None           # the substrate's own count of outcomes at its last save
        self._save_counts = {"substrate_saves": 0, "substrate_save_failures": 0, "substrate_save_ms_last": 0.0, "substrate_save_ms_max": 0.0}
        self._absorb_cause = None             # what the substrate raised at the last event it did not take in
        self._refused_to = None               # how far a broken rim's refusal has already counted

    def _take_in_conduit(self) -> None:
        """Take in what the mind did: each entry's fired-node vectors, raw, in firing order, through _on_river_events().

        One entry at a time: named in the cursor, deposited, then acknowledged. What is not deposited stays in the file.
        A pulse gives this _CONDUIT_PULSE_SHARE of its own interval and leaves the rest IN THE FILE for the next one
        (pacing: nothing is dropped and nothing is chosen). It ends early when the hook is stopped.
        """
        if not self._started:
            return                                      # the engine is still starting, or was stopped: the file keeps it all
        interval = self._conversation_interval if self._in_conversation else self._resting_interval
        t0 = time.monotonic()
        until = t0 + _CONDUIT_PULSE_SHARE * interval
        c, reader = self._conduit_counts, self._conduit
        try:
            again = reader.retry_length()               # what waits from earlier pulses; not what this one adds
            start = reader.begin()
            if start is None and not again:
                return
            broken = self._rim_problem()                # no substrate at all is one such problem: nothing is taken, nothing counted
            if broken is not None:
                self._refuse_conduit(start, until, broken)
                return
            self._refused_to = None
            newest = None
            for frame in reader.frames(start) if start is not None else ():
                if self._shutdown_event.is_set():
                    c["passes_cut_by_the_stop"] += 1
                    break
                if not self._take_in_frame(reader, frame):
                    break
                if getattr(frame.entry, "entry_type", None) == _ENTRY_TOPOLOGY:
                    newest = frame.entry
                if time.monotonic() >= until:
                    c["passes_ended_by_their_time"] += 1
                    break
            else:
                if start is not None:
                    reader.empty(reader.position)
            if newest is not None:
                self._offer_to_the_body(newest)
            if again:
                self._offer_the_retries(again, until)
        except Exception as exc:
            c["pass_failures"] += 1
            self._say(logging.ERROR, "pass", "Mind conduit: a pass failed (%s: %s); what was not acknowledged stays in the file; "
                      "%d failures so far", type(exc).__name__, exc, c["pass_failures"])
        finally:
            ms = int((time.monotonic() - t0) * 1000)
            c["passes"] += 1
            c["pass_ms_sum"] += ms
            c["pass_ms_max"] = max(c["pass_ms_max"], ms)

    def _take_in_frame(self, reader: MindConduitReader, frame: Any) -> bool:
        """One stretch of the file. True = acknowledged, go on. False = stop here; it stays in the file."""
        c = self._conduit_counts
        if frame.entry is None:
            return reader.ack(frame)                    # damage: counted and said there
        if getattr(frame.entry, "entry_type", None) != _ENTRY_TOPOLOGY:
            reader.counts["entries_of_another_type"] += 1
            self._say(logging.WARNING, "other_type", "Mind conduit: an entry of another type at %d was read past; %d so far",
                      frame.start, reader.counts["entries_of_another_type"])
            return reader.ack(frame)
        before = reader.moved_before(frame)
        if before is not None:
            return before
        if not reader.hold(frame):
            return False
        owed, cause = self._deposit_entry(frame, None)
        if cause is None:
            return reader.ack(frame)
        if cause == _NO_ANSWER:
            self._say(logging.ERROR, "no_answer", "Mind conduit: the entry at %d waits: there is no substrate to take it in. That is not "
                      "counted against the entry", frame.start)
            return False
        return reader.to_retry(frame, owed, cause)

    def _deposit_entry(self, frame: Any, only: Optional[list], count: bool = True) -> tuple:
        """Deposit one entry's vectors (`only` = the places still owed). (places still owed or None, why or None)."""
        try:
            events, unusable = self._vectors_of(frame, count)
        except Exception as exc:
            return None, "it is whole but cannot be unpacked: %s: %s" % (type(exc).__name__, exc)
        places = list(range(len(events))) if only is None else [i for i in only if i < len(events)]
        offered = [events[i] for i in places]
        self._absorb_cause = None
        left = {id(e) for e in self._on_river_events(offered)}
        owed = [i for i in places if id(events[i]) in left]
        if owed and self._absorb_cause is None:
            return owed, _NO_ANSWER
        why = ["%d of its vectors raised %s" % (len(owed), self._absorb_cause)] if owed else []
        if unusable:
            why.append("%d of its vectors are not finite numbers of the substrate's length" % unusable)
        return owed, "; ".join(why) or None

    def _offer_the_retries(self, length: int, until: float) -> None:
        """Every entry that waited in the retry file when this pulse began is offered once more, after the conduit, in the time
        the pulse has left (at least one). What there is no time for keeps its place at the front."""
        reader, offered = self._conduit, []
        try:
            for frame, key, line in reader.retries(length):
                if line.get("done"):
                    offered.append((frame, key, True))   # done before an exit: only the file was not rewritten yet
                    continue
                if self._shutdown_event.is_set():
                    break
                owed, cause = self._deposit_entry(frame, line["owed"], count=False)
                if cause == _NO_ANSWER:
                    break                               # not counted against it
                offered.append((frame, key, reader.retried(frame, key, owed, cause)))
                if time.monotonic() >= until:
                    break
        finally:
            if offered:
                reader.settle_retries(offered)

    def _vectors_of(self, frame: Any, count: bool = True) -> tuple:
        """(events, how many vectors cannot be deposited): the entry's vectors as River events, in firing order: no target, no
        label, no success: the entry carries none."""
        c = self._conduit_counts if count else dict(self._conduit_counts)      # a retry's vectors were counted the first time
        before = dict(c)
        ng = getattr(getattr(self._engine, "_ecosystem", None), "_ng", None)
        vectors = fired_vectors(frame.entry, getattr(ng, "_embedding_dim", None), c)
        for key, text in _NOT_DEPOSITABLE.items():
            if count and c[key] > before[key]:
                self._say(logging.WARNING, key, "Mind conduit: %d %s on the entry at %d; %d so far", c[key] - before[key], text,
                          frame.start, c[key])
        return [{"embedding": v} for v in vectors], c["vectors_unusable"] - before["vectors_unusable"]

    def _refuse_conduit(self, start: Optional[int], until: float, broken: str) -> None:
        """The rim is not whole: nothing is deposited and nothing is acknowledged. The vectors stay in the file.

        The body still hears the newest entry (the rim bounds what is taken out as intent, never what is perceived).
        Each vector is counted once per refusal, however many pulses it waits.
        """
        c, reader, newest = self._conduit_counts, self._conduit, None
        c["passes_refused"] += 1
        if start is None:                               # only the retry file waits
            self._say(logging.ERROR, "rim", "Cricket rim NOT WHOLE: %s. The entries of the retry file are not offered", broken)
            return
        seen = self._refused_to if self._refused_to is not None and self._refused_to >= start else start
        tally = {k: 0 for k in c}
        for frame in reader.frames(seen):
            if getattr(frame.entry, "entry_type", None) == _ENTRY_TOPOLOGY:
                newest = frame.entry
                try:
                    c["vectors_refused"] += len(fired_vectors(frame.entry, None, tally))
                except Exception:  # noqa: BLE001 -- not counted here: it is named when the entry is taken in
                    pass
            self._refused_to = frame.end
            if self._shutdown_event.is_set() or time.monotonic() >= until:
                break
        self._say(logging.ERROR, "rim", "Cricket rim NOT WHOLE: %s. Nothing of the mind's conduit is deposited; the vectors stay in "
                  "the file, not acknowledged (%d waiting because of this so far)", broken, c["vectors_refused"])
        if newest is not None:
            self._offer_to_the_body(newest)

    def _offer_to_the_body(self, entry: Any) -> None:
        """Hand the newest entry to the proto socket for its encoder, if a body is there."""
        manager = getattr(self._engine, "_socket_manager", None)
        sock = manager.get_socket("elmer:proto_unibrain") if manager is not None else None
        if sock is None:
            self._conduit_counts["passes_without_a_body"] += 1   # a state, not a loss: the vectors were taken in all the same
            return
        sock.offer_entry(entry)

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

    def _substrate_file(self, eco: Any) -> str:
        """The file NGEcosystem.save() writes (the vendored NG-Lite's own mapping of the state path)."""
        return eco._ng.state_paths(str(eco._state_path))[0]

    def _note_what_was_loaded(self) -> None:
        """Once, before the first pulse deposits anything: the count the substrate came with is on disk already."""
        eco = getattr(self._engine, "_ecosystem", None) if self._started else None
        if self._saved_outcomes is None and getattr(eco, "_ng", None) is not None:
            self._saved_outcomes = int(eco._ng.get_stats()["total_outcomes"])

    def _save_own_substrate(self) -> None:
        """Save Elmer's own substrate, when something was deposited in it since the last save (from any source).

        The existing NGEcosystem.save(), nothing else. It returns nothing and only logs a failure, so whether it saved is
        read off the file. A failed save leaves the count as it is: the next pulse tries again.
        """
        eco = getattr(self._engine, "_ecosystem", None) if self._started else None
        if eco is None or getattr(eco, "_ng", None) is None:
            return
        c = self._save_counts
        try:
            learned = int(eco._ng.get_stats()["total_outcomes"])
            if learned == (self._saved_outcomes or 0):      # None: never looked (stopped before a first pulse): save what there is
                return
            path = self._substrate_file(eco)

            def seen():
                try:
                    st = os.stat(path)
                    return st.st_mtime_ns, st.st_ino, st.st_size
                except FileNotFoundError:
                    return None
            before, t0 = seen(), time.monotonic()
            eco.save()
            ms = round((time.monotonic() - t0) * 1000.0, 1)
            if seen() == before:
                raise OSError("NGEcosystem.save() left %s as it was (its own log says why)" % path)
            self._saved_outcomes = learned
            c["substrate_saves"] += 1
            c["substrate_save_ms_last"], c["substrate_save_ms_max"] = ms, max(c["substrate_save_ms_max"], ms)
        except Exception as exc:
            c["substrate_save_failures"] += 1
            self._say(logging.ERROR, "save", "Elmer's substrate was NOT saved (%s: %s); the next pulse tries again; %d failures so far",
                      type(exc).__name__, exc, c["substrate_save_failures"])

    def _substrate_save_status(self) -> Dict[str, Any]:
        """When Elmer's substrate was last saved and how much it took in since. A crash loses that much, from ANY source, the
        conduit's acknowledged vectors among it: the cursor cannot protect it."""
        out: Dict[str, Any] = dict(self._save_counts, a_crash_loses="what Elmer's substrate learned since its last save, from any source")
        try:
            eco = self._engine._ecosystem
            path = self._substrate_file(eco)
            out["substrate_last_saved_s_ago"] = round(time.time() - os.stat(path).st_mtime) if os.path.exists(path) else None   # None = never
            learned = int(eco._ng.get_stats()["total_outcomes"])
            out["deposits_since_the_last_save"] = learned - self._saved_outcomes if self._saved_outcomes is not None else None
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
            "pulse_errors": self._pulse_errors,
            "rim": self._rim_problem() or "whole",
        }
        out.update(self._conduit_counts)
        out.update(self._conduit.status())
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
                self._absorb_cause = "%s: %s" % (type(exc).__name__, exc)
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
        self._started = True
        logger.info("ElmerHook started (eager — brainstem always on)")
        return result

    def stop(self) -> None:
        """Stop the engine, pulse loop, and save state."""
        self._shutdown_event.set()
        # The pulse ends before anything it uses is taken down. An entry in hand is finished; the rest stays in the file.
        pulse = getattr(self, "_pulse_thread", None)
        if pulse is not None and pulse.is_alive() and pulse is not threading.current_thread():
            pulse.join(timeout=_STOP_WAIT_S)
            if pulse.is_alive():
                logger.error("Elmer: the pulse did not end within %.0f s of the stop; the engine is stopped under it (what it "
                             "had not acknowledged is read again at the next start)", _STOP_WAIT_S)
        if not self._started:
            return
        # What the last pulse learned, first: the engine's stop saves too, but as its last act, after the brains' weights
        # (1.6 GB) are written, and a host may not wait that long.
        self._save_own_substrate()
        self._engine.stop()
        # Save ecosystem state if available (OpenClawAdapter may not define save())
        if hasattr(super(), 'save'):
            super().save()
        self._started = False
        logger.info("ElmerHook stopped")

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
