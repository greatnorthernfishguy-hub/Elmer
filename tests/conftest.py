"""Elmer's tests run with the start-up updater OFF.

# ---- Changelog ----
# [2026-12-29 18:56] DudeMan CC (laptop; brief conduit1229 addendum 14) -- created
#   What: sets ELMER_AUTO_UPDATE=off before any test module is imported.
#   Why:  importing elmer_hook runs ng_updater.auto_update(): a git pull in this checkout and a copy of the vendored
#         files from another one, over this one's own. Josh: on in live, off in tests and runs.
#   How:  pytest imports this file before the test modules. Set, not setdefault: a shell that has it on does not count.
# -------------------
"""

import os

os.environ["ELMER_AUTO_UPDATE"] = "off"
