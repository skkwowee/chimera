"""Compare pair history, current geometry and the unmodified player model."""

import numpy as np
import pandas as pd
from blend14 import read
from features14 import OUT
from joint14 import SEEDS
from pairnet14 import RECIPES, STAGES
from search14 import branches, scoring


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    y = np.load(OUT / "labels.npy")
    probs = {}
    for name in RECIPES:
        raw = np.full((len(SEEDS), len(idx), len(STAGES), 6), np.nan, dtype=np.float32)
        for i, seed in enumerate(SEEDS):
            for fold in range(8):
                with np.load(OUT / "pairnet" / f"{name}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(z["idx"], np.flatnonzero(d.fold == fold))
                    raw[i, z["idx"]] = z["p"].transpose(1, 0, 2)
        assert np.isfinite(raw).all()
        probs[name] = raw.mean(0).astype(float)
    rows = []
    for j, epoch in enumerate(STAGES):
        estimates = {"noMapPool": read(d, idx, f"noMapPool-e{epoch}-n3", "endpoint").astype(float)}
        estimates.update({k: v[:, j, 1:] for k, v in probs.items()})
        for task, truth in [("endpoint", y), ("swing", branches(y)[2]), ("direction", branches(y)[3])]:
            take = idx[truth[idx] >= 0]
            scores = {}
            for name, p in estimates.items():
                q = p[take]
                if task == "swing":
                    q = np.column_stack([q[:, 1], q[:, 0] + q[:, 2]])
                elif task == "direction":
                    q = q[:, [0, 2]]
                scores[name] = scoring(d, truth, take, q / q.sum(1, keepdims=True))
            for name, s in scores.items():
                diff = scores["noMapPool"] - s
                current = scores["pairCurrent"] - s
                rows.append(
                    dict(
                        task=task,
                        epoch=epoch,
                        model=name,
                        windows=len(take),
                        series=len(s),
                        brier=s.mean(),
                        gain=diff.mean(),
                        improved=int((diff > 0).sum()),
                        gain_vs_current=current.mean(),
                        better_than_current=int((current > 0).sum()),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "pairnet.csv", index=False)
    print(table[table.epoch == 12].to_string(index=False))


if __name__ == "__main__":
    main()
