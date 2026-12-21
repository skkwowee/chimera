"""Trace why a stronger contact model can lose on round wins.

Compare the established first-gun-loss model with the personal
exchange model for five-second all-cause death counts. Freeze the
conditional price of each T/CT casualty count at the established
model's expectation over identities. Replace five conditional factors
in all 120 orders. Their mean contributions to Brier gains sum to the
observed count-only change. No held label affects any replacement.
Intervals resample series holding the forecasts fixed.
"""

import argparse
from math import comb

import numpy as np
import pandas as pd
from apexpay16 import CELL, MASK
from braidtail16 import read
from commitstrict16 import compare
from history16 import OUT, development
from order16 import weights
from pulsemask16 import path as chain
from scipy.special import expit
from strandfit16 import SPLITS
from strandgrid16 import grid, targets

T, C = np.indices((6, 6)).reshape(2, 36)
NUM = T + C
GAP = abs(T - C)
STAGES = ["any", "multiple", "number", "imbalance", "direction"]
GROUPS = [(NUM > 0).astype(int), NUM.clip(max=2), NUM, NUM * 6 + GAP, np.arange(36)]
BIT = 2 ** np.arange(len(STAGES))
LAST = 31
ASSIGN = np.eye(36)[CELL]
MARGIN = np.eye(11)[5 + C - T]
TOTAL = np.eye(11)[NUM]


def path(s):
    return OUT / f"crestcount-{s}-local.npz"


def load(s):
    z = read(s)
    r = z["r"]
    gun = np.load(OUT / f"braidrate-{s}-pressure-local.npy", mmap_mode="r")
    base = np.zeros((len(r), 36))
    price = np.zeros_like(base)
    for i in range(0, len(r), 384):
        u = slice(i, i + 384)
        value = expit(z["base"][u][:, CELL] + z["price"][u] @ MASK.T)
        base[u] = gun[u] @ ASSIGN
        price[u] = (gun[u] * value) @ ASSIGN
    price = np.divide(price, base, out=np.zeros_like(base), where=base > 0)
    with np.load(chain(s)) as f:
        np.testing.assert_array_equal(f["r"], r)
        new = f["chain"].reshape(-1, 36)
    with np.load(OUT / f"pulsewin-{s}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        np.testing.assert_allclose((base * price).sum(1), f["gun"], atol=1e-9)
        np.testing.assert_allclose((new * price).sum(1), f["volume"], atol=1e-7)
    return r, base, new, price


def factors(p, q):
    # Each group refines its predecessor. If a conditioning event
    # has zero mass in one model, take the other model's conditional.
    a, b = np.ones_like(p), np.ones_like(q)
    bank = []
    for g in GROUPS:
        idx = np.unique(g, return_inverse=True)[1]
        select = np.eye(idx.max() + 1)[idx]
        x = (p @ select)[:, idx]
        y = (q @ select)[:, idx]
        l = np.divide(x, a, out=np.zeros_like(p), where=a > 0)
        h = np.divide(y, b, out=np.zeros_like(q), where=b > 0)
        bank.append((np.where(a > 0, l, h), np.where(b > 0, h, l)))
        a, b = x, y
    return bank


def mix(bank, k):
    out = np.ones_like(bank[0][0])
    for j, (a, b) in enumerate(bank):
        out *= b if k & BIT[j] else a
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-8)
    return out


def build(s):
    d = development()[0]
    r, p, q, price = load(s)
    deaths = targets()[r] > 0
    actual = deaths.reshape(-1, 2, 5).sum(2)
    ids = 6 * actual[:, 0] + actual[:, 1]
    y = d.win.to_numpy()[r]
    out = {k: np.empty((len(r), 32)) for k in ["win", "counts", "margin", "total", "estimate"]}
    for i in range(0, len(r), 1536):
        u = slice(i, i + 1536)
        bank = factors(p[u], q[u])
        ix = ids[u]
        for k in range(32):
            v = mix(bank, k)
            if k in (0, LAST):
                np.testing.assert_allclose(v, (q if k else p)[u], atol=1e-9)
            w = (v * price[u]).sum(1)
            out["estimate"][u, k] = w
            out["win"][u, k] = (w - y[u]) ** 2
            out["counts"][u, k] = 1 - 2 * v[np.arange(len(v)), ix] + (v * v).sum(1)
            out["margin"][u, k] = ((v @ MARGIN - MARGIN[ix]) ** 2).sum(1)
            out["total"][u, k] = ((v @ TOTAL - TOTAL[ix]) ** 2).sum(1)
    np.savez(path(s), r=r, gun=p, chain=q, price=price, **out)


def shapley(v):
    gain = {}
    for j, name in enumerate(STAGES):
        b = int(BIT[j])
        gain[name] = sum((v[:, k] - v[:, k + b]) / (5 * comb(4, k.bit_count())) for k in range(32) if not k & b)
    np.testing.assert_allclose(sum(gain.values()), v[:, 0] - v[:, LAST], atol=1e-12)
    return gain


def score():
    g = grid()
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            z = dict(f)
        r = z["r"]
        for task in ("win", "counts", "margin", "total"):
            loss = z[task]
            gains = shapley(loss)
            for scope, m in dict(all=r >= 0, hidden=g["hidden"][r], open=~g["hidden"][r]).items():
                if scope != "all" and (task != "win" or split != "strict"):
                    continue
                frame = d.iloc[r[m]]
                w = weights(frame)
                for k, (key, value) in enumerate(gains.items()):
                    delta = value[m]
                    rows.append(
                        dict(
                            split=split,
                            task=task,
                            scope=scope,
                            stage=key,
                            n=len(frame),
                            base=w @ loss[m, 0],
                            score=w @ loss[m, LAST],
                            gain=w @ delta,
                            alone=w @ (loss[m, 0] - loss[m, BIT[k]]),
                            last=w @ (loss[m, LAST - BIT[k]] - loss[m, LAST]),
                            **compare(frame, delta, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "crestcount.csv", index=False)
    print(
        df.query("task=='win' and (scope=='all' or split=='strict')")[
            ["split", "scope", "stage", "gain", "alone", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
