"""Fetch the locked manifest without running any forecasts."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chimera11"))
import study

if __name__ == "__main__":
    study.root = Path("outputs/chimera14/confirmation")
    study.lock = json.loads((HERE / "confirmation.json").read_text())
    files = [f for r in study.lock["cohort"] for f in r["maps"]]
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(study.fetch, files))
    print("complete", len(files))
