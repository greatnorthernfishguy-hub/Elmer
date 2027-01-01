"""Tests for ElmerHook (PRD §7, §9).

# ---- Changelog ----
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
