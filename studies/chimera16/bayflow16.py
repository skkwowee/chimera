"""Integrate C4, local presence, and casualties for two development outcomes.

C4 is independent of the joint count forecast given the cutoff, a
deliberate approximation that can produce inconsistent branches. Price
each combination under a regression fitted to training endpoints only.
For the plant task a five-second plant settles the outcome immediately.
Otherwise no subsequent plant is allowed after a wipe or the deadline.
Mix35 updates only the loss marginals using the spatial sensitivity
from baytail. Both the strategy and weights are exploratory.
"""

import argparse

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import grid
from history16 import OUT, development, load_forecasts
from order16 import weights
from passagegrid16 import read
from pressmatch16 import compare
from scipy.special import expit
from shorerace16 import fit
from strandcount16 import branch_fields
from strandfit16 import SPLITS
from strandgrid16 import targets
from tideroster16 import L, R
from volleyfirst16 import folds


def path(s):
    return OUT / f"bayflow-{s}-local.npz"


def build(s):
    d = development()[0]
    t = read()
    f = fields()
    r = t["r"]
    c = grid()
    for z in [f, c]:
        np.testing.assert_array_equal(z["r"], r)
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    loc = r[use]

    def get(source, key):
        with np.load(OUT / f"{source}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], loc)
            return z[key].astype(float)

    group = 2 * L.clip(max=2) + (R > 0)
    proj = np.eye(6)[group]
    law = get(f"baymix-{s}", "joint") @ proj
    counts = law.sum(2)
    local = law.sum(1)
    direct = get(f"baydirect-{s}", "full") @ proj
    bomb = get(f"braidsite-{s}", "pressure")
    mix = get(f"baytail-{s}-counts", "mix35")
    cond = law / counts[:, :, None].clip(min=1e-30)
    cond[:, :, 0] += counts == 0
    alt = mix[:, :, None] * cond
    for v in [counts, local, bomb, alt.sum(2), direct]:
        np.testing.assert_allclose(v.sum(1), 1, atol=1e-6)
    with np.load(OUT / "baymix-strict-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        target = group[z["y"]]
    lost = (targets()[r] > 0).reshape(-1, 2, 5).sum(2)
    idx = lost @ [6, 1]
    sizes = f["state"][:, 3:5]
    roster = branch_fields(sizes[:, None], L, R)
    open_round = (sizes[:, 0, None] > L) & (sizes[:, 1, None] > R) & (t["left"][:, None] > 5)
    i = np.arange(len(r))
    site = 3 * np.eye(6)[:, 1:]
    state = 3 * np.eye(4)[:, 1:]
    out = {}
    for task, y in dict(win=t["win"], plant=t["delay"] <= 15).items():
        plant = task == "plant"
        base = np.c_[np.full(len(r), 6), t["base"]]
        if plant:
            base = np.c_[base, f["state"], f["velocity"], f["route"]]
        n = base.shape[1]
        train = np.c_[base, roster[i, idx], site[target], state[c["state"]]]
        valid = (open_round[i, idx] & (c["state"] != 3)) if plant else r >= 0
        vals = {k: np.full(len(loc), np.nan) for k in ["joint", "mix", "product", "directsite"]}
        for a, b in groups:
            beta = fit(train[a & valid], y[a & valid].astype(float), 25)
            offset = (site @ beta[-8:-3])[:, None] + state @ beta[-3:]
            hold = np.flatnonzero(b)
            test = np.flatnonzero(b[use])
            np.testing.assert_array_equal(loc[test], r[hold])
            for start in range(0, len(test), 384):
                j = test[start : start + 384]
                h = hold[start : start + 384]
                m = (base[h] @ beta[:n])[:, None] + roster[h] @ beta[n : n + 7]
                p = expit(m[:, :, None, None] + offset)
                np.testing.assert_allclose(
                    p[np.arange(len(j)), idx[h], target[h], c["state"][h]], expit(train[h] @ beta), atol=1e-8
                )
                if plant:
                    p *= open_round[h, :, None, None]
                    p[:, :, :, 3] = 1
                q = np.einsum("ijkl,il->ijk", p, bomb[j])
                vals["joint"][j] = (q * law[j]).sum((1, 2))
                vals["mix"][j] = (q * alt[j]).sum((1, 2))
                margin = np.einsum("ijk,ij->ik", q, counts[j])
                vals["product"][j] = (margin * local[j]).sum(1)
                vals["directsite"][j] = (margin * direct[j]).sum(1)
        for k, v in vals.items():
            assert ((v >= 0) & (v <= 1 + 1e-6)).all()
            out[task + "_" + k] = v
        for k, v in [("tide", "joint"), ("passage", "passage"), ("direct", "direct"), ("count", "count")]:
            out[task + "_" + k] = get(f"tidevalue-{s}", task + "_" + v)
    np.savez(path(s), r=loc, **out)


def score():
    d = development()[0]
    t = read()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z.pop("r")
        frame = d.iloc[r]
        for task in ["win", "plant"]:
            vals = {k.split("_")[1]: v for k, v in z.items() if k.startswith(task + "_")}
            y = frame.win.to_numpy() if task == "win" else t["delay"][np.searchsorted(t["r"], r)] <= 15
            w = weights(frame) if task == "win" else np.full(len(frame), 1 / len(frame))
            for k, p in vals.items():
                if k == "joint":
                    continue
                rows.append(dict(split=s, task=task, ref=k, **compare(frame, y, p, vals["joint"], w)))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "bayflow.csv", index=False)
    print(df.query("split=='strict'").iloc[:, :7].round(7).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opt = a.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
