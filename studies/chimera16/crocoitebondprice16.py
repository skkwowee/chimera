"""Price competing next-kill outcomes by side, with direct state controls."""

import numpy as np
import pandas as pd
from crocoitebondrace16 import OUT, clocks, development, features, g, predict, sample, score, target
from crocoitefeedprice16 import context, integrate


def main():
    d = development()[0]
    z = sample()
    s, label, lag = target(z)
    _, pressure, sign = context(z, d, 0, s)
    win = d.win.to_numpy()[z["r"][s]].astype(float)
    plan = clocks(z, s)
    make = features(z, s)
    full = make("full")
    # T victim is negative. Exact reply and allied death cost the killer's side.
    delta = np.array([0, 1, -1, 1, -1, 0])
    signed = (1 + delta[label] * sign).astype(int)
    # Split by side without conditioning on an observed future event at inference.
    cell = np.where(label == 0, 0, label + 5 * (sign > 0)).astype(int)
    cols = np.arange(6)[None, :] + 5 * (sign[:, None] > 0)
    cols[:, 0] = 0
    choice = (1 + sign[:, None] * delta).astype(int)
    y = np.eye(6)[label]
    rows = []
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        cv = tr[:, s], te[:, s]
        bank = {k: predict(make(k), y, cv) for k in ("full", "static", "mute")}
        for panel, mat in (("pressure", pressure), ("expanded", np.c_[pressure, full])):
            direct, simple = integrate(mat, win, cv, signed, 3)
            # Use 12 columns to bypass the 11-level signed-count convention.
            _, table = integrate(mat, win, cv, cell, 12)
            row = np.arange(len(y))[:, None]
            pred = {k: (table[row, cols] * v).sum(1) for k, v in bank.items()}
            pred["signed"] = (simple[row, choice] * bank["full"]).sum(1)
            pred["direct"] = direct
            pred["quiet"] = table[:, 0]
            pred["blend"] = (pred["full"] + direct) / 2
            score(rows, d, plan, split, panel, {k: ((v - win) ** 2)[:, None] for k, v in pred.items()}, ["win"], "full")
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitebondprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
