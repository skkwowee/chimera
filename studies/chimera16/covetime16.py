"""Which timed engagement and round result occur together?

Decompose the passage forecast into 21 mutually exclusive histories.
Use the original first-kill probabilities, recover time given the first
pair and whether a second kill followed, then integrate the legal follow-up
distribution. Keep victim-conditional C4 access, 15-second resolution
and round odds fixed. Holds every victim-set marginal and the full round
forecast fixed. Within a set the valuation cannot distinguish different
orders. No held realization enters inference. Products break only the
history and round pairing. Clock drops the second-kill update to first
time, retaining each name and all ordered probabilities. First interval
is strictly before one second. Same-tick ambiguity follows volleygrid.
Development only.
"""

import argparse

import numpy as np
import pandas as pd
from breachgrid16 import SLOTS, grid
from breachvalue16 import changes
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from covejoint16 import get
from firstrike16 import J
from history16 import OUT, development, load_forecasts
from passageflow16 import ACCESS, labels
from passagegrid16 import read
from replymix16 import load
from scipy.sparse import csr_matrix
from scipy.special import expit
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read as gun
from volleyjoint16 import STATE, encode


def path(s):
    return OUT / f"covetime-{s}-local.npz"


def value(t, b, g, groups, use, s):
    r = t["r"][use]
    y = labels(t)
    keep = y[:, 2:].sum(1) == 0
    x = t["base"]
    change = changes(g)
    train = np.c_[x, change[np.arange(len(x)), b["code"]], ACCESS[b["state"]], 3 * y[:, 1]]
    k = x.shape[1]
    j = k + change.shape[2]
    early = get("breachflow", s, r, "table")
    late = get("passageflow", s, r, "table")
    out = np.zeros((len(r), 56))
    for a, v in groups:
        tr = a & keep
        ids = v[use]
        m = fitlog(train[tr], t["win"][tr])
        beta = m.coef_[0]
        z = (
            (x[v] @ beta[:k] + m.intercept_[0])[:, None, None]
            + (change[v] @ beta[k:j])[:, :, None]
            + ACCESS @ beta[j:-1]
        )
        stage = late[ids]
        payoff = stage[:, :, :, 0] * expit(z) + stage[:, :, :, 1] * expit(z + 3 * beta[-1]) + stage[:, :, :, 3]
        out[ids] = (early[ids] * payoff).sum(2)
    return out


def build(s):
    d = development()[0]
    g = data()[0]
    t = read()
    b = grid()
    np.testing.assert_array_equal(t["r"], b["r"])
    np.testing.assert_array_equal(t["r"], g["r"])
    use, groups = folds(d, t["r"], len(load_forecasts()[0]), s)
    r = t["r"][use]
    pay = value(t, b, g, groups, use, s)
    first = get("reticledir", s, r, "support")
    base = get("triggerjoint", s, r, "pooled")[:, :50]
    ratio = first[:, :50] / base.clip(min=1e-70)
    more = get("replyhazard", s, r, "bytime")
    steps = get("triggerjoint", s, r, "time")

    def early(f):
        return f[:, :2].sum(1) / f.sum(1).clip(min=1e-70)

    one = early(steps * (1 - more))
    two = early(steps * more)
    flat = early(steps)
    idx = np.r_[0, 1 + J, SLOTS.ravel()]
    role = np.r_[0, 1 + np.arange(50) // 25, STATE.ravel()]
    project = csr_matrix(np.eye(11)[role])
    masks = csr_matrix(np.eye(56)[idx])
    z = load("replymix", s, r)
    h = get("breachgrid", s, r, "pressure")
    win = get("passagevalue", s, r, "full")
    np.testing.assert_allclose((h * pay).sum(1), win, atol=1e-8)
    bank = {k: np.empty((len(r), 21, 2)) for k in ["full", "clock"]}
    for st in range(0, len(r), 384):
        j = slice(st, st + 384)
        p = z["single"][j] * ratio[j]
        q = z["two"][j] * ratio[j, :, None]
        allmass = np.c_[first[j, 50], p, q.reshape(len(p), -1)]
        np.testing.assert_allclose(allmass @ masks, h[j], atol=1e-6)
        np.testing.assert_allclose(p * one[j] + q.sum(2) * two[j], first[j, :50] * flat[j], atol=1e-6)
        for key, early1, early2 in [("full", one, two), ("clock", flat, flat)]:
            before = np.c_[first[j, 50], p * early1[j], (q * early2[j, :, None]).reshape(len(p), -1)]
            for col, m in enumerate([1 - pay[j][:, idx], pay[j][:, idx]]):
                early_mass = (before * m) @ project
                later = ((allmass - before) * m) @ project
                bank[key][j, :, col] = np.c_[early_mass, later[:, 1:]]
    for v in bank.values():
        np.testing.assert_allclose(v[:, :, 1].sum(1), win, atol=1e-6)
        np.testing.assert_allclose(v.sum((1, 2)), 1, atol=1e-6)
        assert v.min() > -1e-7
    v = bank["full"]
    bank["product"] = v.sum(2)[:, :, None] * v.sum(1)[:, None, :]
    np.savez(path(s), r=r, **bank)


def score():
    d = development()[0]
    t = gun()
    y = encode(t)[0]
    before = t["lead"] < 64
    hist = np.c_[y[:, 0], y[:, 1:] * before[:, None], y[:, 1:] * (~before)[:, None]]
    np.testing.assert_allclose(hist.sum(1), 1)
    truth = hist[:, :, None] * np.eye(2)[d.win.to_numpy()[t["r"]].astype(int)][:, None, :]
    rows = []
    a, win = np.indices((21, 2)).reshape(2, -1)
    role = np.where(a > 10, a - 10, a)
    converted = (role % 2 == 1) == win
    trade = np.isin(role, [7, 8])
    runs = np.isin(role, [3, 4, 5, 6])
    # The trading team is the opposite of the opening team.
    tasks = dict(
        joint=np.eye(42),
        role=np.repeat(np.eye(21), 2, axis=0),
        traded_win=(trade & ~converted)[:, None],
        run_win=(runs & converted)[:, None],
        early_win=((a > 0) & (a <= 10) & converted)[:, None],
        late_win=((a > 10) & converted)[:, None],
    )
    for s in SPLITS:
        with np.load(path(s)) as z:
            r = z["r"]
            pred = {k: z[k].reshape(len(r), 42) for k in ["full", "product", "clock"]}
        act = truth[np.searchsorted(t["r"], r)].reshape(len(r), 42)
        f = d.iloc[r]
        w = np.ones(len(r)) / len(r)
        for task, m in tasks.items():
            actual = act @ m
            estimates = {k: v @ m for k, v in pred.items()}
            err = {k: ((v - actual) ** 2).sum(1) for k, v in estimates.items()}
            for ref in ["product", "clock"]:
                if (task == "role" and ref == "product") or (task in ("traded_win", "run_win") and ref == "clock"):
                    continue
                gain = err[ref] - err["full"]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        ref=ref,
                        n=len(r),
                        base=w @ err[ref],
                        brier=w @ err["full"],
                        gain=w @ gain,
                        forecast=estimates["full"][:, 0].mean(),
                        actual=actual[:, 0].mean(),
                        **compare(f, gain, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "covetime.csv", index=False)
    print(
        df.query("split=='strict'")[["task", "ref", "base", "brier", "gain", "series_low", "series_high"]]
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
