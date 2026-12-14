"""Replay one development fold from training labels only and compare cached predictions."""

import argparse
import json

import numpy as np
import pandas as pd
from blend14 import project, read
from calibrate14 import combine
from features14 import HERE, ROOT, development
from refit14 import predict
from search14 import split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int)
    stage = parser.parse_args().round
    d, h, r, y = development()
    a = np.concatenate([np.load(p / "behavior.npy") for p in [ROOT, ROOT / "extra"]])
    tr, te = split(d, 0)
    idx = np.flatnonzero(d.fold >= 0)
    specs = {
        "win": dict(neural=["snapHalf-e2-n3"], trees=["tree-all-7-50"], share=0.75, power=1.0),
        "endpoint": dict(neural=["past-e5-n3"], trees=["tree-groupW-7-100"], share=0.5, power=0.9),
        "direction": dict(neural=["groupSwing-e8-n3"], trees=["tree-compact-7-180"], share=0.5, power=1.2),
    }
    if stage is not None:
        pool = json.loads((HERE / f"development/pool{stage}.json").read_text())
        assert set(pool) == set(specs)
        specs = {
            task: {key: record[key] for key in ("neural", "trees", "share", "power")} for task, record in pool.items()
        }
    base, candidate = predict(d.drop(columns="win"), h, r, tr, te, d.win.values[tr], y[tr], a[tr], specs)
    win = pd.read_csv(ROOT / "expanded/predictions.csv").state.values
    with np.load("outputs/chimera13/held.npz") as z:
        control = np.column_stack([win, z["endpoint"]])
    errors = []
    for task, spec in specs.items():
        pred = {name: read(d, idx, name, task) for name in spec["neural"] + spec["trees"]}
        for key, actual, expected in [
            ("control", base[task], project(control, task)[te]),
            ("candidate", candidate[task], combine(pred, **spec)[te]),
        ]:
            error = np.abs(actual - expected)
            print(task, key, "mean abs", error.mean(), "max abs", error.max(), flush=True)
            errors.append(error.max())
    assert max(errors) < 1e-5
    print("verified", len(te))


if __name__ == "__main__":
    main()
