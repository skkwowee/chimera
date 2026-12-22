"""Pyromorphite. Who loses access when players fall?
Development misses only. Hold the more T-accessible site and current
positions fixed at the query. Death by two seconds removes that slot.
A team loses its nearest player even if a teammate is equally close.
Controls preserve the entire within-side count distribution.
"""

import numpy as np
import pandas as pd
from adamitenet16 import rotate
from mimetiteprice16 import development, g, load, m, masks, objective, read, roster
from pyromorphitenet16 import FILE, SETS, targets

COUNT = SETS.sum(1)
CODE = 2 ** np.arange(5)


def distributions(p, live):
    prob = p[:, :64].reshape(-1, 2, 32).astype(float)
    np.testing.assert_allclose(prob.sum(2), 1, atol=2e-6)
    allowed = (~live.reshape(-1, 2, 5)) @ SETS.T == 0
    assert prob[~allowed].max() < 1e-6
    counts = prob @ np.eye(6)[COUNT]
    n = allowed @ np.eye(6)[COUNT]
    flat = (counts / n.clip(min=1))[:, :, COUNT] * allowed
    peer = np.where(live, rotate(live), np.arange(10)).reshape(-1, 2, 5) % 5
    remap = np.zeros_like(prob, dtype=int)
    for j in range(5):
        remap += SETS[:, j] * CODE[peer[:, :, j, None]]
    wrong = np.take_along_axis(prob, remap, 2)
    for arm in (flat, wrong):
        np.testing.assert_allclose(arm @ np.eye(6)[COUNT], counts, atol=2e-6)
        assert arm[~allowed].max() < 1e-6
    return dict(named=prob, flat=flat, wrong=wrong)


def costs(v):
    # Values are declines in best reach and total reach at fixed positions.
    n = len(v)
    x = v.reshape(n, 2, 5).astype(float)
    keep = np.zeros((n, 2, 32))
    for j in range(5):
        np.maximum(keep, x[:, :, j, None] * (1 - SETS[:, j]), out=keep)
    return x.max(2, keepdims=True) - keep, x @ SETS.T


def realized(q, idx):
    return np.take_along_axis(q, idx[:, :, None], axis=2)[:, :, 0]


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    w = load(z)
    _, us, them, _, _ = roster(z)
    a = objective(z, w)[0][:, :, 0]
    best, total = costs(a)
    live = z["live"]
    first, reply, trade, *_, dead = targets(z)
    idx = dead.reshape(-1, 2, 5) @ CODE
    nearest = a.reshape(-1, 2, 5).argmax(2)
    lost = SETS[:, nearest].transpose(1, 2, 0)
    target = np.eye(32)[idx]
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        p = bank[split]
        scores = {}
        for name, v in distributions(p, live).items():
            err = [((v - target) ** 2).sum(2).mean(1), (((v @ SETS).reshape(-1, 10) - dead) ** 2).sum(1) / live.sum(1)]
            for q in (best, total, lost):
                err.append((((v * q).sum(2) - realized(q, idx)) ** 2).mean(1))
            scores[name] = np.stack(err, 1)
        print(split, {k: x.mean(0).round(7).tolist() for k, x in scores.items()}, flush=True)
        for scope, i in masks(z, w, us, them).items():
            for name in ("flat", "wrong"):
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "error",
                    split,
                    scope,
                    name + "_vs_named",
                    ["set", "player", "best", "total", "nearest"],
                    scores[name][i],
                    scores["named"][i],
                )
    pd.DataFrame(rows).to_csv(m.OUT / "pyromorphitescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
