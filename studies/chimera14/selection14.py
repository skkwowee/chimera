"""Compare the successive calibration winners using cached development predictions only."""

import json

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine
from features14 import HERE, OUT
from search14 import TASKS, scoring, target


def main():
    folder = HERE / "development"
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    ranks = pd.read_csv(folder / "round17.csv")
    rows = ranks[ranks.name == "reference"].to_dict("records")
    winners = {}
    for task in TASKS:
        truth = target(d, y, task)
        cache = {}
        choices = []
        for stage in range(2, 18):
            spec = json.loads((folder / f"pool{stage}.json").read_text())[task]
            for name in spec["neural"] + spec["trees"]:
                if name not in cache:
                    cache[name] = read(d, idx, name, task)
            pred = combine(cache, **{k: spec[k] for k in ["neural", "trees", "share", "power"]})
            score = scoring(d, truth, idx, pred).mean()
            np.testing.assert_allclose(score, spec["brier"], atol=1e-9)
            rows.append(dict(task=task, name=f"pool{stage}", brier=score))
            choices.append((score, stage, spec))
        score, stage, winners[task] = min(choices, key=lambda x: (x[0], x[1]))
        print(task, stage, score)
    pd.DataFrame(rows).to_csv(OUT / "round18.csv", index=False)
    (OUT / "pool18.json").write_text(json.dumps(winners, indent=2) + "\n")


if __name__ == "__main__":
    main()
