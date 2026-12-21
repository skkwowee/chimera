"""Five-second site presence and roster changes as intermediate targets.

Predict a plant within 15 seconds and round victory independently.
Averaging over 36 by 36 cells preserves the predicted relation between
survivors and local presence. Product preserves the two marginals while
allowing impossible combinations. Compare simpler direct models and
earlier C4 studies. Use the 25% team-shared forecast for the main test.
The 50% sensitivity was added after inspecting the local count score.
"""

import argparse

import numpy as np
import pandas as pd
from breachfield16 import fields
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from order16 import weights
from passagegrid16 import read
from pressmatch16 import compare
from scipy.special import expit
from strandcount16 import branch_fields
from strandfit16 import SPLITS
from strandgrid16 import targets
from tidepace16 import path as shared
from tideroster16 import CONTROL, L, R
from tideroster16 import path as roster
from volleyfirst16 import folds


def path(s):
    return OUT / f"tidevalue-{s}-local.npz"


def build(s):
    d = development()[0]
    t = read()
    f = fields()
    r = t["r"]
    np.testing.assert_array_equal(f["r"], r)
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    loc = r[use]
    with np.load(roster(s)) as z:
        np.testing.assert_array_equal(z["r"], loc)
        first = z["joint"]
    with np.load(shared(s)) as z:
        np.testing.assert_array_equal(z["r"], loc)
        joint = z["joint"]
        share = z["shared"]
        half = z["half"]
    with np.load(roster("strict")) as z:
        np.testing.assert_array_equal(z["r"], r)
        site = z["y"]
    counts = joint.sum(2, dtype=float)
    np.testing.assert_allclose(counts, first.sum(2), atol=1e-6)
    np.testing.assert_allclose(share, joint.sum(1), atol=1e-6)
    lost = (targets()[r] > 0).reshape(-1, 2, 5).sum(2)
    size = f["state"][:, 3:5]
    roster_features = branch_fields(size[:, None], L, R)
    idx = lost @ [6, 1]
    present = np.c_[L, R, CONTROL[:, 1:] * 2, (L > R), (L < R), (L - R) / (L + R).clip(min=1), L >= 2, R >= 2]
    base = t["base"]
    wide = np.c_[base, f["state"], f["route"], f["velocity"], f["face"], f["lane"]]
    train = np.c_[base, roster_features[np.arange(len(r)), idx]]
    x = np.c_[train, present[site]]
    n = base.shape[1]
    out = {}
    for name, y in dict(win=t["win"], plant=t["delay"] <= 15).items():
        pred = {k: np.zeros(len(loc)) for k in ("direct", "wide", "count", "joint", "product", "independent", "half")}
        for a, b in groups:
            test = b[use]
            for key, data in [("direct", base), ("wide", wide)]:
                pred[key][test] = fitlog(data[a], y[a]).predict_proba(data[b])[:, 1]
            fit = fitlog(train[a], y[a])
            beta = fit.coef_[0]
            raw = (base[b] @ beta[:n] + fit.intercept_[0])[:, None] + roster_features[b] @ beta[n:]
            pred["count"][test] = (expit(raw) * counts[test]).sum(1)
            fit = fitlog(x[a], y[a])
            beta = fit.coef_[0]
            raw = (base[b] @ beta[:n] + fit.intercept_[0])[:, None] + roster_features[b] @ beta[n : n + 7]
            effect = present @ beta[n + 7 :]
            p = expit(raw[:, :, None] + effect)
            ids = np.flatnonzero(b)
            np.testing.assert_allclose(
                p[np.arange(len(ids)), idx[b], site[b]], fit.predict_proba(x[b])[:, 1], atol=1e-8
            )
            pred["joint"][test] = np.einsum("ijk,ijk->i", p, joint[test])
            pred["independent"][test] = np.einsum("ijk,ijk->i", p, first[test])
            margin = np.einsum("ijk,ij->ik", p, counts[test])
            pred["product"][test] = (margin * share[test]).sum(1)
            pred["half"][test] = (margin * half[test]).sum(1)
        for k, v in pred.items():
            assert ((v > 0) & (v < 1)).all()
            out[name + "_" + k] = v
    for source, key, col in [
        ("passagevalue", "win_passage", "full"),
        ("passageflow", "plant_passage", "full"),
        ("breachvalue", "win_breach", "full"),
        ("braidrate", "win_gun", "pressure_win"),
    ]:
        with np.load(OUT / f"{source}-{s}-local.npz") as z:
            np.testing.assert_array_equal(z["r"], loc)
            out[key] = z[col][:, 1] if key == "plant_passage" else z[col]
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
    df.to_csv(OUT / "tidevalue.csv", index=False)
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
