"""Can a network tell which teammate changes behavior in the same observation?"""

import json

import numpy as np
import pandas as pd
from behavior14 import ACTIONS
from features14 import HERE, OUT, ROOT
from joint14 import SEEDS
from search14 import split


def concordance(p, y):
    # Restrict pairs to labeled teammates with opposite outcomes in the same window.
    y = y.reshape(-1, 2, 5)
    p = p.reshape(-1, 2, 5)
    eligible = (y[..., None] == 1) & (y[..., None, :] == 0)
    delta = p[..., None] - p[..., None, :]
    correct = (delta > 0) + 0.5 * (delta == 0)
    count = eligible.sum((1, 2, 3))
    return count, (correct * eligible).sum((1, 2, 3)) / count.clip(min=1)


def main():
    d = pd.read_csv(OUT / "rows.csv")
    idx = np.flatnonzero(d.fold >= 0)
    np.testing.assert_array_equal(idx, np.arange(len(idx)))
    a = np.load(ROOT / "behavior.npy")
    assert len(a) == len(idx)
    specs = json.loads((HERE / "development/pool6.json").read_text())
    audit = pd.read_csv(OUT / "audit_actions.csv").set_index(["task", "action"])
    results = []
    for task, spec in specs.items():
        (name,) = spec["neural"]
        kind = name.split("-")[0]
        pred = np.full((len(SEEDS), *a.shape), np.nan, dtype=np.float32)
        for fold in range(8):
            _, te = split(d, fold)
            for i, seed in enumerate(SEEDS):
                with np.load(OUT / f"audit_actions/{kind}-{seed}-{fold}.npz") as z:
                    np.testing.assert_array_equal(z["idx"], te)
                    pred[i, te] = z["behavior"]
        assert np.isfinite(pred).all()
        for j, action in enumerate(ACTIONS):
            y = a[:, :, j]
            p = pred[:, :, :, j].mean(0)
            known = y >= 0
            frame = d.iloc[idx].copy()
            frame["brier"] = (((p - y) ** 2) * known).sum(1) / known.sum(1).clip(min=1)
            count, frame["concordance"] = concordance(p, y)
            keys = ["series", "demo", "round"]
            score = frame[known.any(1)].groupby(keys).brier.mean().groupby(level=0).mean().mean()
            np.testing.assert_allclose(score, audit.loc[(task, action), "brier"], atol=1e-8)
            rounds = frame[count > 0].groupby(keys).concordance.mean()
            series = rounds.groupby(level=0).mean()
            assert len(series) == 16
            results.append(
                dict(
                    task=task,
                    action=action,
                    pairs=int(count.sum()),
                    windows=int((count > 0).sum()),
                    rounds=len(rounds),
                    series=len(series),
                    above_half=int((series > 0.5).sum()),
                    concordance=series.mean(),
                )
            )
    table = pd.DataFrame(results)
    table.to_csv(OUT / "within_team.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
