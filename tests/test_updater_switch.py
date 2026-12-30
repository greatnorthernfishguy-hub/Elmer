"""The start-up updater's switch, ELMER_AUTO_UPDATE (elmer_hook.py): off = not imported, not called, said; unset = called once.

# ---- Changelog ----
# [2026-12-29 18:56] DudeMan CC (laptop; brief conduit1229 addendum 14) -- created
#   What: the two sides of the switch.
#   Why:  Josh: the updater is on in live and off in tests and runs.
#   How:  elmer_hook.py is executed under another module name, so its import-time code runs again. The updater is
#         ALWAYS a stand-in here: no real pull or copy can happen, whatever the switch does.
# -------------------
"""

import importlib.util
import logging
import os
import sys
import types

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture
def load_hook(monkeypatch):
    """(run elmer_hook.py's import-time code again, the list of auto_update calls, the list of ng_updater imports)."""
    calls, imports = [], []

    class _StandIn:
        """Answers `import ng_updater` before the real file can be found."""

        def find_spec(self, name, path=None, target=None):
            if name != "ng_updater":
                return None
            imports.append(name)
            return importlib.util.spec_from_loader(name, self)

        def create_module(self, spec):
            mod = types.ModuleType(spec.name)
            mod.auto_update = lambda: calls.append(1)
            return mod

        def exec_module(self, module):
            pass

    monkeypatch.setattr(sys, "meta_path", [_StandIn()] + sys.meta_path)
    monkeypatch.delitem(sys.modules, "ng_updater", raising=False)

    def load():
        spec = importlib.util.spec_from_file_location("_elmer_hook_switch_test", os.path.join(ROOT, "elmer_hook.py"))
        spec.loader.exec_module(importlib.util.module_from_spec(spec))

    yield load, calls, imports
    sys.modules.pop("ng_updater", None)                       # never leave the stand-in behind


def _said(caplog):
    return [r for r in caplog.records if "ng_updater skipped" in r.getMessage()]


@pytest.mark.parametrize("value", ["off", "0", "false", "no", " OFF "])
def test_off_the_updater_is_not_imported_and_it_is_said_once(load_hook, monkeypatch, caplog, value):
    load, calls, imports = load_hook
    monkeypatch.setenv("ELMER_AUTO_UPDATE", value)
    with caplog.at_level(logging.INFO, logger="elmer.hook"):
        load()
    assert imports == [] and calls == [] and "ng_updater" not in sys.modules
    said = _said(caplog)
    assert len(said) == 1 and said[0].levelno == logging.INFO and "ELMER_AUTO_UPDATE" in said[0].getMessage()


@pytest.mark.parametrize("value", [None, "", "on", "1"])
def test_unset_or_on_the_updater_runs_once_as_before(load_hook, monkeypatch, caplog, value):
    load, calls, imports = load_hook
    if value is None:
        monkeypatch.delenv("ELMER_AUTO_UPDATE", raising=False)
    else:
        monkeypatch.setenv("ELMER_AUTO_UPDATE", value)
    with caplog.at_level(logging.INFO, logger="elmer.hook"):
        load()
    assert imports == ["ng_updater"] and calls == [1] and _said(caplog) == []


def test_the_test_run_itself_has_the_updater_off():
    assert os.environ.get("ELMER_AUTO_UPDATE") == "off"       # tests/conftest.py
