"""Rebuild the selected development forecast without running any search grids."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from checkend15 import ending
from difference15 import Difference
from integrate15 import combine, offset
from normalize15 import prepare
from rate15 import SEEDS as SIDE_SEEDS
from robust15 import outcomes
from sequence15 import EPOCHS, train
from swing15 import DEST, load_forecasts, partition, round_weights, weights

CHANGE_SEEDS = (315, 415, 515, 15, 115, 215)


def cached():
    change = np.concatenate([np.load(DEST / f"{k}-17-1-1.npy")[:, EPOCHS.index(12)] for k in ("rep", "seq")])
    side = np.load(DEST / "ratedirection-17-teams.npy")[:, EPOCHS.index(8)]
    return change, side


def fit(dev, labels):
    from coordinate14 import no_map
    from features14 import development
    from search14 import target

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    d, h, r, y = development()
    pd.testing.assert_frame_equal(dev, d.iloc[: len(dev)][dev.columns], check_dtype=False)
    np.testing.assert_array_equal(labels, y[: len(dev)])
    inputs = no_map(d, h, r, "cuda")
    change, side = [np.full((6, len(dev)), np.nan) for _ in range(2)]
    truth = target(d, y, "direction")

    def tensor(a):
        return torch.tensor(a, device="cuda", dtype=torch.float32)

    w = tensor(round_weights(d))
    t = tensor(y != 1)
    u = tensor(truth)
    covered = np.zeros(len(dev), int)
    for fold in range(8):
        tr, te = partition(d, fold)
        covered[te] += 1
        idx = tr[y[tr] < 3]
        for i, seed in enumerate(CHANGE_SEEDS):
            change[i, te] = train(inputs, t, w, idx, te, 17, True, seed, checkpoints=(12,))[0]
        idx = tr[truth[tr] >= 0]
        scaled = prepare(inputs, idx, "all")
        wt = round_weights(d.iloc[idx])
        v = torch.zeros_like(w)
        v[torch.tensor(idx, device="cuda")] = tensor(wt / wt.mean())
        for i, seed in enumerate(SIDE_SEEDS):
            side[i, te] = train(
                scaled, u, v, idx, te, 17, True, seed, factory=partial(Difference, mode="teams"), checkpoints=(8,)
            )[0]
        print("completed fold", fold, flush=True)
    np.testing.assert_array_equal(covered, 1)
    return change, side


def main(refit=False):
    d, y, m = load_forecasts()
    ref = m["candidate"]
    change, side = fit(d, y) if refit else cached()
    for a in (change, side):
        assert a.shape == (6, len(d)) and np.all((a >= 0) & (a <= 1))
    p = ref["endpoint"].astype(float)
    q = offset((change.mean(0) + p[:, [0, 2]].sum(1) / p[:, :3].sum(1)) / 2, 0.1)
    direction = offset(0.75 * ref["direction"][:, 1].astype(float) + 0.25 * side.mean(0), 0.15)
    out = ending(combine(p, q, direction, 1), offset(p[:, 3:].sum(1), 0.2))
    assert np.all((out >= 0) & (out <= 1))
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
    scores = outcomes(out, y)
    baseline = outcomes(p, y, ref)
    rows = []
    for task, mask in [("endpoint", np.ones(len(y), bool)), ("change", y < 3), ("direction", np.isin(y, [0, 2]))]:
        w = weights(d[mask])
        rows.append(
            dict(task=task, windows=mask.sum(), pool18=w @ baseline[task][mask], selected=w @ scores[task][mask])
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if refit:
        np.savez(DEST / "refit.npz", change=change, side=side)
    table.to_csv(DEST / ("refit.csv" if refit else "selected.csv"), index=False)


if __name__ == "__main__":
    main(refit=True)
