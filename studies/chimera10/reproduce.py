"""Offline reproducibility check in a separate working directory using cached demos."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CACHE = Path("outputs/chimera10").resolve()


def check(expected, actual):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for k, v in expected.items():
            check(v, actual[k])
    elif isinstance(expected, list):
        for a, b in zip(expected, actual, strict=True):
            check(a, b)
    elif isinstance(expected, float):
        np.testing.assert_allclose(expected, actual, rtol=0, atol=1e-12)
    else:
        assert expected == actual


def main():
    if not (CACHE / "demos").is_dir():
        raise FileNotFoundError("Run acquire.py first")
    with tempfile.TemporaryDirectory(dir=CACHE) as folder:
        dest = Path(folder) / "outputs/chimera10"
        dest.mkdir(parents=True)
        (dest / "demos").symlink_to(CACHE / "demos", target_is_directory=True)
        for script in ["extract", "evaluate", "verify", "replay", "sensitivity", "clock_effects", "components"]:
            print("Rebuilding", script, flush=True)
            subprocess.run(
                [sys.executable, HERE / (script + ".py")],
                cwd=folder,
                env={**os.environ, "OPENBLAS_NUM_THREADS": "1"},
                check=True,
            )
        for name in ["audit.json", "metrics.json", "replay.json", "sensitivity.json", "timing.csv", "components.csv"]:
            expected = (HERE / name).read_bytes()
            actual = (dest / name).read_bytes()
            if actual == expected:
                print(name, "identical")
            elif name.endswith(".json"):
                check(json.loads(expected), json.loads(actual))
                print(name, "matches within 1e-12")
            else:
                raise ValueError(name + " mismatch")
        print("All six aggregate files verified")


if __name__ == "__main__":
    main()
