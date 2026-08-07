"""The packaged demo project.

`lensguard demo` opens the Studio on a real, pre-scored corpus so a stranger sees a full
report in seconds — no model download, no account, no config. The candidate scores were
computed once by running the metrics on the corpus, and are shipped here; `bake-off` then
derives from them *live* (real threshold fitting, real intervals), because the maths needs no
GPU. That is the whole point of shipping scores rather than models.

The corpus is the concept-preservation slice of DreamBench++ — see ``NOTICE`` for attribution.
The scores and blind labels that make the report ship in the wheel (``corpus.csv``); the
images are too heavy, so they are fetched on first run (see ``ensure_demo_project``).
"""

from __future__ import annotations

from pathlib import Path

DEMO_DIR = Path(__file__).parent

#: The pre-scored, blind-labelled corpus — what makes the demo derive with no models.
CORPUS = DEMO_DIR / "corpus.csv"

#: The project name the demo ledger is created under.
PROJECT_NAME = "DreamBench++ · concept preservation"
