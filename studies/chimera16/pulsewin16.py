"""Price engagement timing, follow-up survival and all ten players.

Matched-only count responses use the same training features and held
folds as apexpay16. Separately price five-second death sets through the
stored held continuation for all deaths. Compare an established model
based on the first gun losses plus residual casualties on identical
clocks. Swap only count or identity probabilities. Pool at fixed 50%
weights before examining outcomes. Series and event resampling hold
predictions fixed. No actual held exchange or death is used for pricing.
"""

import argparse

import numpy as np
import pandas as pd
from apexpay16 import CELL, MASK, C, T, state
from braidtail16 import read
from commitjoint16 import fitlog
from history16 import OUT, development, load_forecasts
from latticekill16 import targets
from leanforce16 import models
from order16 import weights
from pressmatch16 import compare
from pulsemask16 import actors
from pulsemask16 import path as inputs
from scipy.special import expit
from strandcount16 import branch_fields
from strandfit16 import SPLITS
from strandgrid16 import grid
from strandmerge16 import calibrate
from volleyfirst16 import folds
from weavegrid16 import BITS, SETS


def path(split):
    return OUT / f"pulsewin-{split}-local.npz"


def price(split, d, h, v, t):
    r = t["r"]
    wins = d.win.to_numpy()[r]
    pre, raw, book, _ = models(d, h)
    np.testing.assert_array_equal(r, np.flatnonzero(pre))
    x = np.c_[raw[r], book["count"][r], book["skilled"][r, 0]]
    live = (h[r, -1, :, 5] > 0).reshape(len(r), 2, 5).sum(2)
    status = branch_fields(live[:, None, None], T, C)
    status -= status[:, :1, :1].copy()
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    np.testing.assert_array_equal(r[use], v["r"])
    with np.load(OUT / f"apexpay-{split}-local.npz") as f:
        np.testing.assert_array_equal(r[use], f["r"])
        out = {k: f[k] for k in ["pressure", "direct", "terminal", "mix"]}
    a, b = state(t["y"], t["end"], "all")
    train = np.c_[x, status[np.arange(len(r)), a, b]]
    keys = ["timed", "shared", "flip", "wrong", "prior"]
    out.update({k: np.zeros(use.sum()) for k in keys})
    for tr, te in groups:
        m = fitlog(train[tr], wins[tr])
        beta = m.coef_[0]
        base = x[te] @ beta[: x.shape[1]] + m.intercept_[0]
        score = expit(base[:, None, None] + status[te] @ beta[x.shape[1] :])
        j = te[use]
        for k in keys:
            out[k][j] = (score * v[k][j]).sum((1, 2))
    np.testing.assert_allclose(out["prior"], out["terminal"], atol=1e-9)
    return out


def build(s):
    d, h = development()[:2]
    t = targets()
    with np.load(inputs(s)) as f:
        v = dict(f)
    r = v["r"]
    out = price(s, d, h, v, t)
    x = read(s)
    np.testing.assert_array_equal(r, x["r"])
    np.testing.assert_array_equal(MASK, SETS)
    i = np.searchsorted(t["r"], r)
    target = ((t["dead"][i] <= 320) @ BITS).astype(int)
    old = np.load(OUT / f"braidrate-{s}-pressure-local.npy", mmap_mode="r")
    new = np.load(actors(s), mmap_mode="r")
    for k in ["chain", "gun", "names", "volume", "pool"]:
        out[k] = np.zeros(len(r))
        out[k + "_loss"] = np.zeros(len(r))
    for first in range(0, len(r), 384):
        u = slice(first, first + 384)
        risk = expit(x["base"][u][:, CELL] + x["price"][u] @ MASK.T)
        p, q = old[u], new[u]
        batch = dict(
            gun=p,
            chain=q,
            pool=(p + q) / 2,
            names=calibrate(q, p @ np.eye(36)[CELL]),
            volume=calibrate(p, q @ np.eye(36)[CELL]),
        )
        for k, a in batch.items():
            out[k][u] = (risk * a).sum(1)
            out[k + "_loss"][u] = 1 + (a * a).sum(1) - 2 * a[np.arange(len(a)), target[u]]
    with np.load(OUT / f"braidrate-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose(out["gun"], f["pressure_win"], atol=1e-9)
        np.testing.assert_allclose(out["gun_loss"], f["pressure_exact"], atol=1e-9)
    for k in ["chain", "timed", "pool"]:
        out["mix_" + k] = (out["pressure"] + 0.5 * (out[k] - out["direct"])).clip(0, 1)
    np.savez(path(s), r=r, **out)


def score():
    d = development()[0]
    g = grid()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            v = dict(f)
        r = v["r"]
        for scope, m in dict(all=r >= 0, hidden=g["hidden"][r], ray=~g["hidden"][r]).items():
            frame = d.iloc[r[m]]
            w = weights(frame)
            y = frame.win.to_numpy()
            pairs = [(k, "timed") for k in ("direct", "terminal", "shared", "wrong", "flip", "pressure")]
            pairs += [(k, "chain") for k in ("timed", "pressure", "gun", "direct")]
            pairs += [("gun", k) for k in ("pool", "names", "volume")]
            pairs += [("pressure", "mix_" + k) for k in ("timed", "chain", "pool")] + [("mix", "mix_timed")]
            for ref, k in pairs:
                rows.append(
                    dict(split=s, scope=scope, task="win", ref=ref, model=k, **compare(frame, y, v[ref][m], v[k][m], w))
                )
            for k in ["chain", "pool", "names", "volume"]:
                # Taking square roots maps exact-set losses to compare's squared-error convention.
                a = np.sqrt(v["gun_loss"][m].clip(min=0))
                b = np.sqrt(v[k + "_loss"][m].clip(min=0))
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        task="exact",
                        ref="gun",
                        model=k,
                        **compare(frame, np.zeros(len(m[m])), a, b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "pulsewin.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all'")[
            ["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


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
