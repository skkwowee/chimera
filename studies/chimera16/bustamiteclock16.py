"""Bustamite. Translate casualty horizons to round win forecasts.

Predict net deaths independently from player marginals. For each
horizon fit a logistic win curve conditional on that net count and
resources. Compare the time models using Brier at a common query.
Equal blends with the two-seed focal win regression are compared
with four direct seeds. Outcomes enter training and scoring only.
Balanced means equal weight to each development round, averaging
losses within round. Series intervals fix forecasts.
"""

import numpy as np
import pandas as pd
from bustamiteprice16 import FILE, FOCAL, development, e, estimate, g, law, m
from bustamitetime16 import FILE as TIME
from bustamitetime16 import TIMES


def read():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(TIME) as f:
        q = dict(f)
    with np.load(FOCAL) as f:
        net = dict(f)
    for key in ("r", "u", "t"):
        for v in (q, net):
            np.testing.assert_array_equal(v[key], z[key])
    return z, q, net


def main():
    z, q, net = read()
    d = development()[0]
    r = z["r"]
    meta = d.iloc[r].reset_index(drop=True)
    rounds, idx = np.unique(r, return_inverse=True)
    first = e.first_crossing(z, np.ones(len(r)), 0)
    rows = []
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        direct = net[split + "_real"].astype(float)
        win = dict(ensemble=(direct + net[split + "_replicate"]) / 2)
        for j, tick in enumerate(TIMES):
            y = ((z["die"] <= tick) & z["live"]).astype(float)
            delta = ((1 - 2 * ally.astype(int)) * y).sum(1).astype(int)
            truth = np.eye(11)[delta + 5]
            cost = estimate(z, cv, delta)
            scores = {}
            for tag in ("flat", "hazard", "current"):
                p = q[split + "_" + tag][:, j:40:4].astype(float)
                mass = law(p, ally)
                pred = (mass * cost).sum(1)
                scores[tag] = np.c_[
                    ((p - y) ** 2).sum(1) / z["live"].sum(1), ((mass - truth) ** 2).sum(1), (pred - z["win"]) ** 2
                ]
                win[tag + str(tick)] = (direct + pred) / 2
            if j == 0:
                original = law(z[split + "_stride"][:, 3:40:4].astype(float), ally)
                win["short"] = (direct + (original * cost).sum(1)) / 2
            for ref in ("flat", "current"):
                g.summarize(
                    rows,
                    meta,
                    "risk",
                    split,
                    str(tick),
                    ref + "_vs_hazard",
                    ["death", "balance", "win"],
                    scores[ref],
                    scores["hazard"],
                )
        win["average"] = np.mean([win["hazard" + str(t)] for t in TIMES], 0)
        for scope, i in (("all", np.arange(len(r))), ("balanced", None), ("first", first)):
            frame = meta.iloc[i] if i is not None else d.iloc[rounds]
            for ref in ("ensemble", "short"):
                keys = [k for k in win if k.startswith("hazard") or k == "average"]
                losses = []
                for arm in (dict.fromkeys(keys, win[ref]), win):
                    a = np.stack([(arm[k] - z["win"]) ** 2 for k in keys], 1)
                    a = np.stack([np.bincount(idx, v) / np.bincount(idx) for v in a.T], 1) if i is None else a[i]
                    losses.append(a)
                g.summarize(rows, frame, "blend", split, scope, ref, keys, *losses)
        print(split, {k: round(((v - z["win"]) ** 2).mean().item(), 7) for k, v in win.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "bustamiteclock.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
