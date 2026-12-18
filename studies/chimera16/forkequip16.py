"""Separate holding the objective from weapon availability."""

import numpy as np
import pandas as pd
from forkmix16 import inputs
from forkreserve16 import evaluate
from history16 import OUT, load_forecasts


def design(d, h):
    ix, x = inputs(d, h)
    base = x["both"]
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    kind, ammo, reload = np.load(OUT / "readystate-local.npy")[ix].transpose(3, 0, 1, 2)
    live = h[ix, -1, :, 5] > 0
    r = np.arange(len(ix))

    def state(t):
        ready = (kind[:, t] >= 4) & (ammo[:, t] > 0) & (reload[:, t] == 0) & live
        return np.c_[ready.reshape(-1, 2, 5).sum(2), ready[r, c]]

    bomb = kind[r, -1, c] == 3
    counts = state(-1)
    team = counts[:, :2]
    current = counts[:, -1]
    test = ix < len(load_forecasts()[0])
    pd.DataFrame(dict(equipped=bomb[test], ready=current[test], zone=base[test, 2])).value_counts().reset_index(
        name="windows"
    ).to_csv(OUT / "forkequipaudit.csv", index=False)
    neutral = counts.copy()
    neutral[bomb, 0] += 1
    neutral[bomb, 2] = 1
    return ix, dict(
        routes=base,
        counts=np.c_[base, counts],
        team=np.c_[base, team],
        carrier=np.c_[base, current],
        equipped=np.c_[base, bomb],
        combined=np.c_[base, bomb, counts],
        neutral=np.c_[base, neutral],
        earlier=np.c_[base, state(-5)],
    )


if __name__ == "__main__":
    evaluate(design, [("equipped", "combined"), ("counts", "combined"), ("earlier", "counts")], "forkequip.csv")
