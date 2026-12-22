"""Danburite. Summed Brier for timing and the four round endings.

Strict development first eligible preplant freeze per round is primary.
T win includes unplanted T wins and all T wins following a plant.
Previous uses the same ten-player Kornerupine role model by held fold.
"""

import numpy as np
import pandas as pd
from anatasescore16 import masks
from danburitenet16 import FILE, OUT, SPLIT, TEST, add, path, states, target
from iolitenet16 import data
from kornerupinescore16 import read as previous
from kornerupinescore16 import record


def read(u, s, k, fn=path):
    with np.load(fn(s, k)) as f:
        np.testing.assert_array_equal(f["u"], u)
        return f["pred"].astype(float)


def setup():
    z = add(data())
    with np.load(FILE) as f:
        b = dict(f)
    u = b["u"]
    use = dict(all=np.ones(len(u), bool), first=masks(z)["first"][u])
    assert use["first"].sum() == 1777
    return z, b, u, z["frame"].iloc[u], use


def combine(p):
    clock = p[:, :15].reshape(-1, 5, 3)
    plant, t, ct = clock.sum(1).T
    won = p[:, 15:20].sum(1)
    return np.c_[won, plant - won, t, ct]


def four(q, y):
    d = q - y
    return dict(
        state=(d**2).sum(1),
        plant=d[:, :2].sum(1) ** 2,
        win=(d[:, 0] + d[:, 2]) ** 2,
        unplanted=d[:, 2] ** 2,
        denial=d[:, 3] ** 2,
    )


def main():
    _, b, u, frame, use = setup()
    obs = target(b)[:, :15]
    y = states(b)

    def errors(p):
        d = p[:, :15] - obs
        heat = d.reshape(-1, 5, 3)
        return dict(
            clock=(d**2).sum(1),
            when=(heat.sum(2) ** 2).sum(1),
            plant8=heat[:, :2, 0].sum(1) ** 2,
            denial8=heat[:, :2, 2].sum(1) ** 2,
            plant16=heat[:, :3, 0].sum(1) ** 2,
        ) | four(combine(p), y)

    rows = []
    for s in SPLIT:
        q = read(u, s, "race")
        old = previous(u, s, "role")
        won = old[:, 3:5].sum(1)
        history = np.c_[won, 1 - old[:, 2] - won, old[:, 5], old[:, 2] - old[:, 5]]
        tests = dict(head=four(q[:, 21:], y), binary=dict(win=(q[:, 20] - b["win_t"]) ** 2), previous=four(history, y))
        for k in ("flat", "freeze") + (TEST if s == "strict" else ()):
            p = read(u, s, k)
            tests[k] = four(p[:, 21:], y) if k == "direct" else errors(p)
        record(rows, s, frame, use, errors(q), tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "danburitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and task=='state' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
