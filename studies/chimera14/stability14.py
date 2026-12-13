"""Leave development folds out of both component ranking and mixture selection."""

import argparse
import json
from itertools import product

import numpy as np
import pandas as pd
from blend14 import read
from calibrate14 import combine, fold_loss, select
from features14 import HERE, OUT
from search14 import TASKS, target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--round", type=int, default=8)
    stage = parser.parse_args().round
    ranks = pd.read_csv(HERE / f"development/round{stage}.csv")
    fixed = json.loads((HERE / f"development/pool{stage}.json").read_text())
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    rows = []
    for task in TASKS:
        loss = fold_loss(d, target(d, y, task), idx)
        sub = ranks[(ranks.task == task) & (ranks.name != "reference")].copy()
        assert sub.name.is_unique and sub.name.str.contains(r"^tree-|-n3$").all()
        # Keep only fold scores in memory during the full ranking pass.
        scores = np.stack([loss(read(d, idx, name, task).astype(float)) for name in sub.name])
        np.testing.assert_allclose(scores.mean(1), sub.brier, atol=1e-8)
        cache = {}
        spec = fixed[task]
        keys = ["neural", "trees", "share", "power"]
        for k in spec["neural"] + spec["trees"]:
            cache[k] = read(d, idx, k, task)
        ref = loss(combine(cache, **{k: spec[k] for k in keys}))
        np.testing.assert_allclose(ref.mean(), spec["brier"])
        for omit in range(8):
            keep = np.arange(8) != omit
            sub["brier"] = scores[:, keep].mean(1)
            neural, trees = select(sub, task)
            for k in neural + trees:
                if k not in cache:
                    cache[k] = read(d, idx, k, task)
            candidates = []
            for n, t, w, power in product([1, 3, 5], [1, 3], [0.25, 0.5, 0.75], [0.8, 0.9, 1.0, 1.1, 1.2, 1.3]):
                s = loss(combine(cache, neural[:n], trees[:t], w, power))
                candidates.append((s[keep].mean(), n, t, w, power, s[omit]))
            train, n, t, w, power, test = min(candidates, key=lambda item: item[0])
            rows.append(
                dict(
                    task=task,
                    omitted_fold=omit,
                    neural=" ".join(neural[:n]),
                    trees=" ".join(trees[:t]),
                    share=w,
                    power=power,
                    selection_brier=train,
                    omitted_brier=test,
                    fixed_brier=ref[omit],
                )
            )
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"stability{stage}.csv", index=False)
        print(task, table[table.task == task][["fixed_brier", "omitted_brier"]].mean().to_dict(), flush=True)


if __name__ == "__main__":
    main()
