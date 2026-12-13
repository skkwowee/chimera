"""Validate scoring against archived development results without opening confirmation files."""

import argparse
import json

import numpy as np
import pandas as pd
from blend14 import project, read
from calibrate14 import combine
from features14 import HERE, OUT, ROOT
from report14 import report
from search14 import TASKS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=3)
    stage = parser.parse_args().round
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    y = np.load(OUT / "labels.npy")[idx]
    win = pd.read_csv(ROOT / "expanded/predictions.csv").state.values
    with np.load("outputs/chimera13/held.npz") as z:
        control = np.column_stack([win, z["endpoint"]])
    base = {task: project(control, task) for task in TASKS}
    specs = json.loads((HERE / f"development/pool{stage}.json").read_text())
    candidate = {}
    for task, spec in specs.items():
        pred = {name: read(d, idx, name, task) for name in spec["neural"] + spec["trees"]}
        candidate[task] = combine(pred, **{k: spec[k] for k in ["neural", "trees", "share", "power"]})
    results = report(d.iloc[idx], y, base, candidate)
    table = results["summary"].set_index("task")
    ranks = pd.read_csv(HERE / f"development/round{stage}.csv")
    reference = ranks[ranks.name == "reference"].set_index("task")
    for task in TASKS:
        np.testing.assert_allclose(table.loc[task, "candidate"], specs[task]["brier"])
        np.testing.assert_allclose(table.loc[task, "control"], reference.loc[task, "brier"])
    assert (results["omit_team"].series > 0).all()
    same = report(d.iloc[idx], y, base, base)["summary"]
    assert (same[["gain", "lower", "upper"]] == 0).all().all() and not same.recommend.any()
    print(table[["windows", "rounds", "series", "control", "candidate", "gain", "improved"]].to_string())


if __name__ == "__main__":
    main()
