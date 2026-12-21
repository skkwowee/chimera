"""Integrate a three-second ten-player roster over learned round values.

Observed deaths and remaining HP are training outcomes. For test injuries
evaluate the same surface on every candidate loss set and use estimated
survivor HP. Score the exact sum for each distribution of losses. Pair
identity terms are replaced by the players' current ability and site
access. We do not assign zero chance to a round ending despite survival.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from ripplegrid16 import read
from ripplejoint16 import fetch
from ripplepath16 import SPLITS, report
from scipy.special import expit
from volleyfirst16 import folds
from weavebalance16 import readjust, shuffled
from weavedirect16 import inputs
from weavefit16 import bank, distribution
from weavegrid16 import CELL, SETS, load


def path(split):
    return OUT / f"weavevalue-{split}-local.npz"


def attr(t, hp):
    with np.load(OUT / "ripplekit-local.npz") as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(t[k], f[k])
        kit = f["kit"]
        dist = f["dist"][:, :, :, 0]
    x = t["now"]
    live = x[:, :, 5] > 0
    sign = np.where(t["own"], 1.0, -1.0)
    critical = np.exp(-dist.min(1) / 900)
    strike = (np.arange(10) == t["i"][:, None]) | (np.arange(10) == t["j"][:, None])
    values = [
        hp,
        hp < 0.35,
        x[:, :, 7] / 4500,
        x[:, :, 6] / 100,
        kit[:, :, 0],
        kit[:, :, 10],
        critical,
        critical * hp,
        strike,
    ]
    return np.stack(values, 2) * (live * sign)[:, :, None]


def counts(amount):
    own, opp = amount[..., 0], amount[..., 1]
    return np.stack(
        [
            own * 2,
            opp * 2,
            own == 1,
            opp == 1,
            (own - opp) * 5 / (own + opp).clip(min=1),
            (own == 0) * 4,
            (opp == 0) * 4,
        ],
        -1,
    )


def values(x, t, train, test, current, observed):
    loss = t["lag"][train] <= 192
    left = t["count"][train] - np.stack([(loss & m[train]).sum(1) for m in (t["own"], ~t["own"])], 1)
    remaining = np.einsum("npa,np->na", observed[train], ~loss)
    model = fitlog(np.c_[x[train], counts(left), remaining], t["win"][train], 0.08)
    v = model.coef_[0]
    m = x.shape[1]
    # Candidate team loss counts are T first. Flip for an injured CT.
    n = test.sum()
    loss = np.c_[np.arange(36) // 6, np.arange(36) % 6]
    loss = np.broadcast_to(loss, (n, 36, 2)).copy()
    flip = t["j"][test] >= 5
    loss[flip] = loss[flip, :, ::-1].copy()
    left = t["count"][test, None] - loss
    base = x[test] @ v[:m] + model.intercept_[0]
    offset = counts(left) @ v[m : m + 7]
    impact = current[test] @ v[m + 7 :]
    return base, offset, impact


def fit(split, t, d, n):
    x = inputs(d, t)["direct"]
    use, groups = folds(d, t["r"], n, split)
    g = load(t)
    fitbank = bank(split, t)
    adjust = readjust(split, t)
    with np.load(OUT / f"weavehealth-{split}-local.npz") as f:
        np.testing.assert_array_equal(use, f["use"])
        hp = attr(t, f["hp"])
        estimate = attr(t, f["forecast"])
    start = attr(t, t["now"][:, :, 5] / 100)
    out = {key: np.zeros(len(use)) for key in ["matched", "joint", "plain", "wrong", "rotate", "initial"]}
    contribution = np.zeros_like(g["live"], float)
    for m, (a, b) in enumerate(groups):
        base, offset, impact = values(x, t, a, b, estimate, hp)
        contribution[b] = impact
        score = base[:, None] + offset[:, CELL] + impact.sum(1)[:, None] - impact @ SETS.T
        effect = expit(score)
        edge = fitbank["terms"][b]
        live = g["live"][b]
        for key in ("plain", "matched", "joint", "wrong"):
            links = shuffled(edge, live) if key == "wrong" else edge if key != "plain" else None
            u = adjust["permuted"][b] if key == "wrong" else adjust[key][b] if key == "matched" else fitbank[key][b]
            p = distribution(u, links, live)
            out[key][b] = (p * effect).sum(1)
            if key == "matched":
                q = impact[np.arange(len(impact))[:, None], rotate(live)]
                out["rotate"][b] = (p * expit(score + (impact - q) @ SETS.T)).sum(1)
                base0, c0, v0 = values(x, t, a, b, start, start)
                score0 = base0[:, None] + c0[:, CELL] + v0.sum(1)[:, None] - v0 @ SETS.T
                out["initial"][b] = (p * expit(score0)).sum(1)
        if m % 20 == 0:
            print(split, m, flush=True)
    for name, v in out.items():
        assert ((v[use] > 0) & (v[use] < 1)).all()
        print(name, np.mean((v[use] - t["win"][use]) ** 2))
    np.savez(path(split), r=t["r"], tick=t["tick"], use=use, contribution=contribution, **out)


def score(d, t):
    rows = []
    for split in SPLITS:
        old = fetch(split, t)
        u = old["use"]
        with np.load(path(split)) as f:
            for k in ["r", "tick", "use"]:
                np.testing.assert_array_equal(old[k], f[k])
            z = {k: f[k][u] for k in f.files}
        for k in ["direct", "both"]:
            z[k] = old[k][u]
        if split == "strict":
            with np.load(OUT / "weavedirect-local.npz") as w:
                z["contrast"] = w["contrast_mean"][u]
        z["blend"] = (z["matched"] + z["both"]) / 2
        pairs = [(k, "matched") for k in ["direct", "both", "initial", "joint", "plain", "wrong", "rotate"]]
        if split == "strict":
            pairs.append(("contrast", "matched"))
        pairs.extend([("both", "blend"), ("both", "initial"), ("direct", "plain")])
        report(rows, d, t["r"][u], split, "win", t["win"][u], z, pairs)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "weavevalue.csv", index=False)
    print(
        table.query("split=='strict'")[["ref", "model", "base", "brier", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    d = development()[0]
    t = read()
    n = len(load_forecasts()[0])
    if args.split:
        fit(args.split, t, d, n)
        return
    if not args.score:
        for split in SPLITS:
            fit(split, t, d, n)
    score(d, t)


if __name__ == "__main__":
    main()
