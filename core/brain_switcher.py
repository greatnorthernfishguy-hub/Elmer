"""
BrainSwitcher — Dynamic Resource-Aware Brain Socket Management

Manages both brain sockets on the 16GB VPS:
  - ElmerBrain (frozen, 0.5B, ~2GB, fast) — stable reference
  - ProtoUniBrain (living, 1.5B, ~5.5GB, Lenia) — learning from use

Default: both running (~7.5GB total). Falls back to ElmerBrain-only
if VPS memory gets tight. Monitors resources in background.

Decision factors:
  - Available RAM (need ~6GB free to load ProtoUniBrain)
  - CPU load (need headroom for ~80s Lenia steps)
  - User activity (no recent input = good time for ProtoUniBrain)
  - Autonomic state (SYMPATHETIC = stay light, PARASYMPATHETIC = go heavy)

# ---- Changelog ----
# [2026-12-30 02:08] DudeMan CC (laptop; brief conduit1229 addendum 20 point 7) -- stop() does not unload under a live monitor, and says so;
#   the monitor's 60 s pause ends at the stop (it was a sleep)
# [2026-10-14] Claude Code (Opus 5.5, lane atomic-saves) — proto_body_status.json written atomically
#   What: _write_proto_body_status() writes through core.atomic_io.atomic_write_text (temp + fsync + os.replace).
#   Why:  Josh 2026-10-14 "anything that can't risk a failed save, be atomic": an interrupted open('w') + json.dump
#         left an empty / half status file that a Tonic consumer would read as unparseable.
#   How:  same path, same JSON content; removal on shed unchanged.
# [2026-10-11] Claude Code (Opus 5.5, lane river-feed-fix) — #1075 instance-scoped body lock + status file
# What: proto_body.lock and proto_body_status.json resolve through core.instance_paths.instance_file: under
#       $ELMER_WORKSPACE_DIR when it is set, else ~/.et_modules/elmer/ exactly as before.
# Why: the CC's Elmer wrote Syl-scoped coordination paths (punch list #1075). The Tonic gets the lock path from
#      here (engine.set_lock_file), so this one resolution keeps both sides on the same file.
# How: _get_lock_file_path() / _write_proto_body_status() call instance_file(); no new variable.
# [2026-09-11] Codex — #426 resolve late Tonic engines on the existing monitor.
# What: named engine providers join the existing registry; locks precede body offers.
# Why: CC can finish initialization after the one-shot delayed sharing attempt.
# How: reuse monitor cadence and shared-body offer/revoke; no model load or new clock.
# Ref: docs/handoffs/cc-shared-tonic-repair-20260911.md.
# [2026-06-12] Claude Code (Opus 4.8, Tonic CC) — Seam C: self-heal re-offer (BrainSwitcher race fix)
# What: _evaluate_and_switch() now, when proto is loaded ('both') and not shedding, re-offers proto's
#   body to any registered Tonic engine still on _shared_body=None (missed the offer). Level-triggered.
# Why: at a boot the Tonic can register BEFORE proto's body is attached in-process, so the immediate
#   offer doesn't fire and nothing re-offers — the Tonic stays on its rogue own-copy body (code/doc-
#   flavored latent thread = 'zero NeuroGraph', seen 2026-06-12 06:21). Now self-healing within one
#   check_interval, permanently. Pairs with NeuroGraph tonic_engine seams A+B.
# How: else-branch + _shared_body-is-None filter; reuses _offer_body_to_tonic().
# [2026-04-18] Claude Code (Sonnet 4.6) — Wire NeuralComprehensionSocket to ProtoUniBrain
#   What: _wire_neural_comprehension() / _revoke_neural_comprehension() added.
#         Called alongside _offer_body_to_tonic() in _activate_both(),
#         _add_proto_unibrain(), and _shed_proto_unibrain().
#   Why:  NeuralComprehensionSocket needs proto's full brain (encoder+body+decoder).
#         ElmerBrain is disabled — zero separate transformer loads.
#   How:  socket_manager.get_socket("elmer:neural_comprehension").set_brain(proto._brain)
# [2026-04-16] Claude (Sonnet 4.6) — #159: Multi-tonic BrainSwitcher
#   What: _tonic_engine (single) -> _tonic_engines (list). register_tonic_engine(),
#          _offer_body_to_single(), _write_proto_body_status(), _get_lock_file_path().
#          set_tonic_engine() kept as backward-compat shim.
#          Writes ~/.et_modules/elmer/proto_body_status.json on ProtoUniBrain load/shed.
#   Why:  CC's Tonic (in-process via cc_ng_host.py) can share ProtoUniBrain's
#         transformer body. Both Tonics use the same threading._body_lock.
#         fcntl.LOCK_SH file lock enforces read-only invariant cross-process:
#         any future writer must hold LOCK_EX, blocking all inference.
#         One CC, one time — architecture is the guardrail, not documentation.
#   How:  register_tonic_engine() appends to list, offers body immediately if
#         proto already loaded. _body_lock_context() in TonicEngine composes
#         threading.Lock + fcntl.flock. neurograph_rpc.py registers CC's Tonic
#         after cc_ng_host.init_cc_host().
# [2026-03-25] Claude Code (Opus 4.6) — Initial implementation
#   What: Resource-aware brain switching
#   Why:  Can't run both brains simultaneously on 16GB VPS
# -------------------
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from core.instance_paths import instance_file

logger = logging.getLogger("elmer.brain_switcher")


@dataclass
class ResourceThresholds:
    """Thresholds for switching between brains."""
    # Minimum free RAM (MB) to keep ProtoUniBrain loaded
    min_free_ram_mb: int = 2000
    # Maximum CPU load average (1-min) before shedding ProtoUniBrain
    max_cpu_load: float = 3.5  # out of 4 cores
    # Minimum seconds between switch attempts (cooldown)
    switch_cooldown_seconds: float = 300.0
    # How often to check resources (seconds)
    check_interval: float = 60.0


class BrainSwitcher:
    """Manages dynamic brain socket switching based on resource availability.

    Usage:
        switcher = BrainSwitcher(socket_manager)
        switcher.start()          # begins monitoring in background
        switcher.notify_input()   # call on user activity
        switcher.stop()           # cleanup
    """

    def __init__(
        self,
        socket_manager,
        thresholds: ResourceThresholds = None,
        brain_socket_cls=None,
        proto_brain_socket_cls=None,
        ecosystem=None,
    ):
        self._socket_manager = socket_manager
        self._thresholds = thresholds or ResourceThresholds()
        self._brain_socket_cls = brain_socket_cls
        self._proto_brain_socket_cls = proto_brain_socket_cls
        self._ecosystem = ecosystem  # Elmer's own NGEcosystem
        self._active_brain: str = "none"  # "elmer_brain", "proto_unibrain", "none"
        self._last_input_time: float = time.time()
        self._last_switch_time: float = 0.0
        self._monitor_thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()      # set by stop(): the monitor's pause ends at once
        self._running = False
        self._lock = threading.RLock()  # serialize registry and body lifecycle, including nested offers
        self._body_lock = threading.Lock()  # shared by proto + Tonic
        self._tonic_engines = []  # list of registered Tonic engines — see register_tonic_engine()
        self._tonic_engine_providers = {}
        self._unresolved_tonic_providers = set()

    def set_tonic_engine(self, engine) -> None:
        """Backward-compatible shim — calls register_tonic_engine()."""
        self.register_tonic_engine(engine)

    def register_tonic_engine(self, engine) -> None:
        """Register a TonicEngine to share ProtoUniBrain's transformer body.

        All registered engines receive the body when ProtoUniBrain loads
        and are revoked when it sheds. The same _body_lock (threading.Lock)
        is passed to all engines for in-process serialization; the cross-
        process flock lock file path is also passed via set_lock_file().

        Idempotent — re-registering the same engine is a no-op.
        """
        if engine is None:
            return
        with self._lock:
            if engine in self._tonic_engines:
                return
            # Configure serialization BEFORE making a body visible to inference.
            engine.set_body_lock(self._body_lock)
            engine.set_lock_file(self._get_lock_file_path())
            self._tonic_engines.append(engine)
            if self._active_brain in ("both", "proto_unibrain", "proto_only"):
                self._offer_body_to_single(engine)

    def register_tonic_engine_provider(self, name, provider) -> None:
        """Resolve a hosted Tonic that may initialize after the shared body.

        Providers return an existing engine or None; they never load a body.
        The existing monitor retries discovery, independently of conversations.
        """
        with self._lock:
            self._tonic_engine_providers[name] = provider
        self._refresh_tonic_engines()

    def _refresh_tonic_engines(self) -> None:
        with self._lock:
            providers = tuple(self._tonic_engine_providers.items())
        for name, provider in providers:
            try:
                engine = provider()
                if engine is not None:
                    if name in self._unresolved_tonic_providers:
                        logger.info("Tonic provider %s became ready", name)
                        self._unresolved_tonic_providers.discard(name)
                    self.register_tonic_engine(engine)
                elif name not in self._unresolved_tonic_providers:
                    self._unresolved_tonic_providers.add(name)
                    logger.warning("Tonic provider %s not ready; monitor will retry", name)
            except Exception as exc:
                logger.warning("Tonic provider %s unavailable: %s", name, exc)

    def _offer_body_to_single(self, engine) -> None:
        """Offer the loaded body under the existing body lifecycle lock."""
        with self._lock:
            try:
                proto = self._socket_manager.get_socket("elmer:proto_unibrain")
                if proto and getattr(proto, '_loaded', False) and getattr(proto, '_brain', None):
                    body = getattr(proto._brain, 'transformer_body', None)
                    if body is not None:
                        # Inference must have the locks before the first offer.
                        engine.set_body_lock(self._body_lock)
                        engine.set_lock_file(self._prepare_body_lock_file())
                        if not engine.offer_shared_body(body, blocking=False):
                            logger.info("Tonic shared-body offer deferred; monitor will retry")
            except Exception as exc:
                logger.warning("Failed to offer shared body to Tonic: %s", exc)

    def _offer_body_to_tonic(self) -> None:
        """Offer ProtoUniBrain's body to all registered Tonic engines."""
        with self._lock:
            for engine in self._tonic_engines:
                self._offer_body_to_single(engine)

    def _revoke_body_from_tonic(self) -> None:
        """Tell all Tonic engines to reload their own body — ProtoUniBrain shedding."""
        for engine in self._tonic_engines:
            try:
                engine.revoke_shared_body()
                engine.set_lock_file(None)
            except Exception as exc:
                logger.debug("Failed to revoke body from engine: %s", exc)

    def _wire_neural_comprehension(self) -> None:
        """Wire NeuralComprehensionSocket to ProtoUniBrain's brain after proto loads."""
        try:
            proto = self._socket_manager.get_socket("elmer:proto_unibrain")
            if proto and getattr(proto, "_loaded", False) and getattr(proto, "_brain", None):
                comp = self._socket_manager.get_socket("elmer:neural_comprehension")
                if comp and hasattr(comp, "set_brain"):
                    comp.set_brain(proto._brain)
                    logger.info("NeuralComprehensionSocket wired to ProtoUniBrain")
        except Exception as exc:
            logger.debug("Failed to wire comprehension socket: %s", exc)

    def _revoke_neural_comprehension(self) -> None:
        """Revoke NeuralComprehensionSocket brain — proto shedding."""
        try:
            comp = self._socket_manager.get_socket("elmer:neural_comprehension")
            if comp and hasattr(comp, "revoke_brain"):
                comp.revoke_brain()
        except Exception as exc:
            logger.debug("Failed to revoke comprehension socket: %s", exc)

    def _get_lock_file_path(self) -> str:
        """Return the path to the cross-process body access lock file."""
        return instance_file("~/.et_modules/elmer/proto_body.lock", "proto_body.lock")

    def _prepare_body_lock_file(self) -> str:
        """Create the existing coordination lock before publishing a shared body."""
        path = self._get_lock_file_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'a'):
            pass
        return path

    def _write_proto_body_status(self, available: bool) -> None:
        """Write or remove the proto body coordination file.

        Writes ~/.et_modules/elmer/proto_body_status.json when ProtoUniBrain
        is loaded so in-process and future cross-process Tonic consumers can
        discover the body and lock file path. Removes the file when shed.
        """
        status_path = instance_file("~/.et_modules/elmer/proto_body_status.json", "proto_body_status.json")
        lock_path = self._get_lock_file_path()
        try:
            if available:
                import json as _json
                os.makedirs(os.path.dirname(status_path), exist_ok=True)
                self._prepare_body_lock_file()
                from core.atomic_io import atomic_write_text
                atomic_write_text(status_path, _json.dumps({   # atomic: a reader never sees half a status file
                    "available": True,
                    "lock": lock_path,
                    "loaded_at": time.time(),
                }))
            else:
                if os.path.exists(status_path):
                    os.remove(status_path)
        except Exception as exc:
            logger.debug("Failed to update proto body status: %s", exc)

    @property
    def active_brain(self) -> str:
        return self._active_brain

    def notify_input(self):
        """Call this when user input arrives. Resets idle timer."""
        self._last_input_time = time.time()

    def start(self):
        """Start background resource monitoring."""
        if self._running:
            return
        self._running = True
        self._stopping.clear()
        # Start both brains — VPS has 16GB, both fit (~7.5GB total)
        self._activate_both()
        self._monitor_thread = threading.Thread(
            target=self._monitor_loop,
            daemon=True,
            name="brain-switcher",
        )
        self._monitor_thread.start()
        logger.info("BrainSwitcher started (checking every %.0fs)",
                     self._thresholds.check_interval)

    def stop(self) -> bool:
        """Stop monitoring and unload active brain. False = the monitor has not ended (it may be switching): nothing was unloaded."""
        self._running = False
        self._stopping.set()
        if self._monitor_thread:
            self._monitor_thread.join(timeout=5)
            if self._monitor_thread.is_alive():
                logger.error("BrainSwitcher: the monitor did not end within 5 s: the brains are not unloaded under it")
                return False
        self._deactivate_current()
        logger.info("BrainSwitcher stopped")
        return True

    # -----------------------------------------------------------------
    # Resource monitoring
    # -----------------------------------------------------------------

    def _monitor_loop(self):
        """Background loop that checks resources and switches brains."""
        while self._running:
            try:
                self._evaluate_and_switch()
            except Exception as exc:
                logger.error("BrainSwitcher monitor error: %s", exc)
            self._stopping.wait(self._thresholds.check_interval)

    def _evaluate_and_switch(self):
        """Check resources and shed ProtoUniBrain if memory gets tight."""
        self._refresh_tonic_engines()
        resources = self._check_resources()

        if self._active_brain == "both":
            # Only shed ProtoUniBrain if resources are genuinely tight
            should_shed = (
                resources['free_ram_mb'] < self._thresholds.min_free_ram_mb
                or resources['cpu_load_1m'] > self._thresholds.max_cpu_load
            )
            if should_shed:
                elapsed = time.time() - self._last_switch_time
                if elapsed < self._thresholds.switch_cooldown_seconds:
                    return
                reason = []
                if resources['free_ram_mb'] < self._thresholds.min_free_ram_mb:
                    reason.append(f"RAM low ({resources['free_ram_mb']}MB)")
                if resources['cpu_load_1m'] > self._thresholds.max_cpu_load:
                    reason.append(f"CPU high ({resources['cpu_load_1m']:.1f})")
                logger.warning(
                    "Resources tight (%s) — shedding ProtoUniBrain, keeping ElmerBrain",
                    ", ".join(reason),
                )
                self._shed_proto_unibrain()
        elif self._active_brain == "elmer_brain":
            # Try to restore ProtoUniBrain if resources recovered
            can_restore = (
                resources['free_ram_mb'] >= 6000
                and resources['cpu_load_1m'] <= 2.0
            )
            if can_restore:
                elapsed = time.time() - self._last_switch_time
                if elapsed < self._thresholds.switch_cooldown_seconds:
                    return
                logger.info(
                    "Resources recovered (RAM: %dMB free, CPU: %.1f) "
                    "— restoring ProtoUniBrain",
                    resources['free_ram_mb'],
                    resources['cpu_load_1m'],
                )
                self._add_proto_unibrain()

        # Re-offer in every loaded-body state, including ProtoUniBrain solo.
        # This does not change the resource policy or load a private model.
        if self._active_brain in ("both", "proto_unibrain", "proto_only"):
            with self._lock:
                missed = any(getattr(e, "_shared_body", None) is None
                             for e in self._tonic_engines)
            if missed:
                self._offer_body_to_tonic()

    def _check_resources(self) -> Dict[str, Any]:
        """Check current VPS resource availability."""
        try:
            import psutil
            mem = psutil.virtual_memory()
            load = os.getloadavg()
            return {
                'free_ram_mb': mem.available // (1024 * 1024),
                'total_ram_mb': mem.total // (1024 * 1024),
                'ram_percent': mem.percent,
                'cpu_load_1m': load[0],
                'cpu_load_5m': load[1],
            }
        except ImportError:
            # Fallback without psutil
            try:
                with open('/proc/meminfo') as f:
                    lines = f.readlines()
                mem_available = 0
                for line in lines:
                    if line.startswith('MemAvailable:'):
                        mem_available = int(line.split()[1]) // 1024  # kB to MB
                load = os.getloadavg()
                return {
                    'free_ram_mb': mem_available,
                    'total_ram_mb': 0,
                    'ram_percent': 0,
                    'cpu_load_1m': load[0],
                    'cpu_load_5m': load[1],
                }
            except Exception:
                return {
                    'free_ram_mb': 0,
                    'total_ram_mb': 0,
                    'ram_percent': 100,
                    'cpu_load_1m': 99.0,
                    'cpu_load_5m': 99.0,
                }

    # -----------------------------------------------------------------
    # Brain activation
    # -----------------------------------------------------------------

    def _activate_both(self):
        """Load both brains — frozen reference + living Lenia."""
        with self._lock:
            ok_brain = False
            ok_proto = False

            def _flog(msg):
                with open("/tmp/elmer_eager.log", "a") as _f:
                    from datetime import datetime
                    _f.write(f"[{datetime.now()}] SWITCHER: {msg}\n")

            # Ensure Elmer's install dir is importable — the fan-out's
            # namespace isolation may have stashed 'core' from sys.modules
            # by the time this background thread runs.
            import sys as _sys
            _elmer_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if _elmer_dir not in _sys.path:
                _sys.path.insert(0, _elmer_dir)

            # Load ElmerBrain (frozen reference) — skip if disabled
            if self._brain_socket_cls is None:
                ok_brain = True  # not needed, proto is solo
                _flog("Frozen brain disabled — proto solo")
                logger.info("Frozen brain disabled — ProtoUniBrain solo")
            else:
                try:
                    BrainSocket = self._brain_socket_cls
                    brain_socket = BrainSocket()
                    if self._ecosystem:
                        brain_socket.set_ecosystem_ref(self._ecosystem)
                    _flog(f"BrainSocket created, model_path={brain_socket._model_path}")
                    self._socket_manager.register(brain_socket)
                    ok_brain = brain_socket.load("models/brain")
                    _flog(f"BrainSocket.load() returned {ok_brain}")
                    if not ok_brain:
                        logger.error("ElmerBrain failed to load")
                        self._socket_manager.unregister(brain_socket.socket_id)
                except Exception as exc:
                    import traceback
                    _flog(f"ElmerBrain EXCEPTION: {exc}\n{traceback.format_exc()}")
                    logger.error("ElmerBrain activation failed: %s", exc)

            # Load ProtoUniBrain (living, Lenia dynamics)
            try:
                ProtoUniBrainSocket = self._proto_brain_socket_cls
                proto_socket = ProtoUniBrainSocket()
                if self._ecosystem:
                    proto_socket.set_ecosystem_ref(self._ecosystem)
                _flog(f"ProtoUniBrainSocket created, model_path={proto_socket._model_path}")
                proto_socket.set_body_lock(self._body_lock)
                self._socket_manager.register(proto_socket)
                ok_proto = proto_socket.load("models/proto_brain")
                _flog(f"ProtoUniBrainSocket.load() returned {ok_proto}")
                if not ok_proto:
                    logger.warning("ProtoUniBrain failed to load — ElmerBrain only")
                    self._socket_manager.unregister(proto_socket.socket_id)
            except Exception as exc:
                import traceback
                _flog(f"ProtoUniBrain EXCEPTION: {exc}\n{traceback.format_exc()}")
                logger.warning("ProtoUniBrain activation failed: %s", exc)

            if ok_proto and self._brain_socket_cls is None:
                self._active_brain = "proto_only"
                logger.info("ProtoUniBrain solo — living brain active")
                self._offer_body_to_tonic()
                self._wire_neural_comprehension()
            elif ok_brain and ok_proto:
                self._active_brain = "both"
                logger.info("Both brains active (frozen + living)")
                self._offer_body_to_tonic()
                self._wire_neural_comprehension()
            elif ok_proto:
                self._active_brain = "proto_only"
                logger.info("ProtoUniBrain only")
                self._offer_body_to_tonic()
                self._wire_neural_comprehension()
            elif ok_brain:
                self._active_brain = "elmer_brain"
                logger.info("ElmerBrain only (ProtoUniBrain unavailable)")
            else:
                self._active_brain = "none"
                logger.error("No brain sockets loaded")

            # Write coordination file when proto is part of active configuration
            if self._active_brain in ("both", "proto_unibrain", "proto_only"):
                self._write_proto_body_status(True)

            self._last_switch_time = time.time()

    def _shed_proto_unibrain(self):
        """Shed ProtoUniBrain to free resources, keep ElmerBrain."""
        if self._brain_socket_cls is None:
            # Proto is solo — no frozen brain to fall back to. Don't shed.
            logger.info("Proto solo mode — refusing to shed (no fallback)")
            return
        with self._lock:
            self._revoke_body_from_tonic()
            self._revoke_neural_comprehension()
            self._write_proto_body_status(False)
            try:
                self._socket_manager.unregister("elmer:proto_unibrain")
            except (ValueError, KeyError):
                pass
            self._active_brain = "elmer_brain"
            self._last_switch_time = time.time()
            import gc
            gc.collect()
            logger.info("ProtoUniBrain shed — ElmerBrain only")

    def _add_proto_unibrain(self):
        """Restore ProtoUniBrain alongside ElmerBrain."""
        with self._lock:
            try:
                proto_socket = self._proto_brain_socket_cls()
                proto_socket.set_body_lock(self._body_lock)
                if self._ecosystem:
                    proto_socket.set_ecosystem_ref(self._ecosystem)
                self._socket_manager.register(proto_socket)
                if proto_socket.load("models/proto_brain"):
                    self._active_brain = "both"
                    self._last_switch_time = time.time()
                    logger.info("ProtoUniBrain restored — both brains active")
                    self._offer_body_to_tonic()
                    self._wire_neural_comprehension()
                    self._write_proto_body_status(True)
                else:
                    self._socket_manager.unregister(proto_socket.socket_id)
                    logger.warning("ProtoUniBrain restore failed")
            except Exception as exc:
                logger.warning("ProtoUniBrain restore failed: %s", exc)

    def _deactivate_current(self):
        """Unload and unregister all brain sockets."""
        for sid in ["elmer:brain", "elmer:proto_unibrain"]:
            try:
                self._socket_manager.unregister(sid)
            except (ValueError, KeyError):
                pass
        self._active_brain = "none"
        import gc
        gc.collect()

    # -----------------------------------------------------------------
    # Status
    # -----------------------------------------------------------------

    def status(self) -> Dict[str, Any]:
        """Get current switcher status."""
        resources = self._check_resources()
        idle = time.time() - self._last_input_time
        since_switch = time.time() - self._last_switch_time
        return {
            'active_brain': self._active_brain,
            'idle_seconds': idle,
            'since_last_switch': since_switch,
            'resources': resources,
            'would_shed_proto': (
                resources['free_ram_mb'] < self._thresholds.min_free_ram_mb
                or resources['cpu_load_1m'] > self._thresholds.max_cpu_load
            ),
        }
