"""Tests for ElmerHook (PRD §7, §9).

# ---- Changelog ----
# [2026-12-31 23:30] DudeMan CC (laptop; brief conduit1229) -- a start() during the hook's own background start does not mark it started
# [2026-12-31 23:30] DudeMan CC (laptop; brief conduit1229) -- an engine start that raises: the second start is loud, the failure an ERROR without a promise
# [2026-12-31 22:35] DudeMan CC (laptop; brief conduit1229) -- test_start_stop waits for the hook's own start and asserts its contract
#   What: the hook starts itself from its "elmer-eager-start" thread; a start() after that answers already_started. Why: the test demanded
#         "started" of its own call, so it passed only when it was faster than that thread. How: join the thread; look at what the one
#         engine's start() answered. The hook is unchanged.
# -------------------
"""

import threading
from unittest.mock import patch

import numpy as np
import pytest

from ng_ecosystem import NGEcosystem
from elmer_hook import ElmerHook
from core.config import ElmerConfig
from core.socket_manager import SocketManager
from runtime.engine import ElmerEngine


@pytest.fixture(autouse=True)
def _reset_singletons():
    """Reset singletons before each test."""
    ElmerHook.reset_instance()
    NGEcosystem.reset_instance("elmer")
    yield
    ElmerHook.reset_instance()
    NGEcosystem.reset_instance("elmer")


class TestElmerHook:
    def test_singleton(self):
        h1 = ElmerHook.get_instance()
        h2 = ElmerHook.get_instance()
        assert h1 is h2

    def test_on_message(self):
        fake = np.random.randn(768).astype(np.float32)
        with patch.object(ElmerHook, "_embed", return_value=fake):
            hook = ElmerHook()
            result = hook.on_message("Hello, Elmer!")
        assert result["status"] == "ingested"
        assert result["tier"] >= 0
        assert "module_results" in result
        assert result["module_results"]["elmer"]["pipelines_active"] is True
        assert "autonomic_state" in result["module_results"]["elmer"]

    def test_on_message_empty(self):
        hook = ElmerHook()
        result = hook.on_message("")
        assert result["status"] == "skipped"

    def test_stats(self):
        hook = ElmerHook()
        stats = hook.stats()
        assert stats["module_id"] == "elmer"
        assert "tier" in stats["ecosystem"]

    def test_health(self):
        hook = ElmerHook()
        health = hook.health()
        assert health["module"] == "elmer"
        assert health["version"] == "0.2.0"
        assert "pipelines" in health
        assert "sensory" in health["pipelines"]
        assert "autonomic_state" in health
        assert "coherence_status" in health

    def test_start_stop(self):
        """The hook starts its engine itself, once; a second start() answers already_started and starts nothing."""
        answers, real = [], ElmerEngine.start

        def start(engine, *args, **kwargs):
            out = real(engine, *args, **kwargs)
            answers.append((engine, out))
            return out
        with patch.object(ElmerEngine, "start", start):
            hook = ElmerHook()
            for t in threading.enumerate():
                if t.name == "elmer-eager-start":
                    t.join(60)
            assert hook.start() == {"status": "already_started"}
        (result,) = [out for engine, out in answers if engine is hook._engine]
        assert result["status"] == "started"
        assert "sockets" in result
        hook.stop()

    def test_a_start_during_the_background_start_does_not_mark_the_hook_started(self, monkeypatch):
        """The engine answered already_started while it was still starting, and the hook called itself started."""
        import runtime.engine
        inside, go, real = threading.Event(), threading.Event(), SocketManager.load_all

        def slow(self):
            inside.set()
            go.wait(60)
            return real(self)
        monkeypatch.setattr(runtime.engine, "_BRAIN_AVAILABLE", False)
        monkeypatch.setattr(SocketManager, "load_all", slow)
        hook = ElmerHook()
        try:
            assert inside.wait(60)
            assert hook.start() == {"status": "already_started"}
            early = hook._started
        finally:
            go.set()
        for t in threading.enumerate():
            if t.name == "elmer-eager-start":
                t.join(60)
        assert early is False and hook._started is True, "only when its engine was ready"
        hook.stop()

    def test_a_start_that_raised_is_followed_by_a_loud_failure_not_by_already_started(self, monkeypatch):
        """The flag "starting" stayed set: every later start() answered already_started, and Elmer was off without a word."""
        def broken(self):
            raise RuntimeError("no room")
        engine = ElmerEngine(config=ElmerConfig())
        monkeypatch.setattr(SocketManager, "load_all", broken)
        with pytest.raises(RuntimeError, match="no room"):
            engine.start(skip_brains=True)
        monkeypatch.undo()
        assert engine._starting is False
        with pytest.raises(ValueError, match="Socket already registered"):
            engine.start(skip_brains=True)
        assert engine._starting is False and engine._started is False

    @pytest.mark.parametrize("hosted", [True, False])
    def test_an_engine_that_does_not_start_is_an_error_and_promises_no_retry(self, monkeypatch, caplog, hosted):
        def broken(self, *args, **kwargs):
            raise RuntimeError("no room")
        monkeypatch.setenv("NEUROGRAPH_FANOUT_CONTEXT", "1" if hosted else "0")
        monkeypatch.setattr(ElmerEngine, "start", broken)
        with caplog.at_level("WARNING", logger="elmer.hook"):
            hook = ElmerHook()
            for t in threading.enumerate():
                if t.name == "elmer-eager-start":
                    t.join(60)
        said = [r for r in caplog.records if "no room" in r.getMessage()]
        assert [r.levelname for r in said] == ["ERROR"] and "stays off, nothing tries again" in said[0].getMessage()
        assert hook._started is False
        hook.stop()

    def test_derive_target(self):
        hook = ElmerHook()
        target = hook._derive_target("any text")
        assert target == "elmer:substrate_input"

    def test_custom_config(self):
        cfg = ElmerConfig()
        cfg.version = "9.9.9"
        hook = ElmerHook(config=cfg)
        health = hook.health()
        assert health["version"] == "9.9.9"
