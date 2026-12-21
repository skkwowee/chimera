"""Does the order of the same victims change the forecast?

Combine the 2,051 gun sequences with first-kill time before one second
or later. Collapse to possible (victim set, timed role) pairs. A role
includes side, single, repeat, same-side follow-up, direct return on the
first shooter, or other opposing follow-up. Retain volleygrid tie weights.
For each victim set use passagevalue's forecast integrating C4 access,
plant and end. Verify all distributions against covetime.

Train an additional, regularized log-odds correction by timed role. Fit
the offset to the actual victim set and current features on training
rows only. The correction never uses actual held losses. Compare untimed
roles, timing alone, and soft labels from future TRAINING states. The
teacher cross-fits exact plant or 15s evaluation by groups of training
series. Each alternative modifies conditional odds, then averages over
all possible sets and roles. The balanced sensitivity reassigns win mass
only inside a victim set, keeping the original winner forecast fixed.

All data and weights are exploratory development. No observed future
action enters a held forecast. Branches are predictive and the within-set
contrast cannot identify the effect of making a trade.
"""

import argparse

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from anchorteach16 import next_state, teach
from breachgrid16 import SLOTS, grid
from breachvalue16 import changes
from commitjoint16 import data, fitlog
from commitstrict16 import compare
from covejoint16 import get
from covetime16 import value
from firstrike16 import J
from history16 import OUT, development, load_forecasts
from leanclock16 import weights
from passagegrid16 import read
from replymix16 import load
from scipy.sparse import csr_matrix
from scipy.special import expit, logit
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read as gun
from volleyjoint16 import STATE, encode

LOSS = np.r_[0, 1 + J, SLOTS.ravel()]
TAG = np.r_[0, 1 + np.arange(50) // 25, STATE.ravel()]
LATE = TAG + 10 * (TAG > 0)
CELLS = np.unique(np.r_[21 * LOSS + TAG, 21 * LOSS + LATE])
H, K = divmod(CELLS, 21)
N = len(CELLS)
HMAP = csr_matrix(np.eye(56)[H])
KMAP = csr_matrix(np.eye(21)[K])


def funnel(col):
    return csr_matrix(
        (np.ones(len(LOSS)), (np.arange(len(LOSS)), np.searchsorted(CELLS, 21 * LOSS + col))), shape=(len(LOSS), N)
    )


EARLY = funnel(TAG)
DELAY = funnel(LATE)


def path(s):
    return OUT / f"reefprice-{s}-local.npz"


def targets(t):
    y = encode(t)[0]
    early = t["lead"] < 64
    return np.c_[y[:, 0], y[:, 1:] * early[:, None], y[:, 1:] * (~early)[:, None]]


def collapse(s, r):
    first = get("reticledir", s, r, "support")
    q = get("triggerjoint", s, r, "pooled")[:, :50]
    ratio = first[:, :50] / q.clip(min=1e-70)
    steps = get("triggerjoint", s, r, "time")
    hazard = get("replyhazard", s, r, "bytime")

    def early(f):
        return f[:, :2].sum(1) / f.sum(1).clip(min=1e-70)

    one = early(steps * (1 - hazard))
    two = early(steps * hazard)
    z = load("replymix", s, r)
    law = np.empty((len(r), N))
    for st in range(0, len(r), 384):
        j = slice(st, st + 384)
        p = z["single"][j] * ratio[j]
        q = z["two"][j] * ratio[j, :, None]
        full = np.c_[first[j, 50], p, q.reshape(len(p), -1)]
        before = np.c_[first[j, 50], p * one[j], (q * two[j, :, None]).reshape(len(p), -1)]
        law[j] = before @ EARLY + (full - before) @ DELAY
    np.testing.assert_allclose(law @ HMAP, get("breachgrid", s, r, "pressure"), atol=1e-6)
    law /= law.sum(1, keepdims=True)
    assert law.min() >= -1e-14
    return law


def features():
    j = np.arange(21)
    code = np.where(j > 10, j - 10, j)
    role = (code + 1) // 2
    sign = np.where(code == 0, 0, np.where(code % 2, 1, -1))
    phase = np.where(code == 0, 0, np.where(j > 10, -1, 1))
    # Swap and trade are one-for-one. Contrast who fired first and
    # whether that same player dies next. Other doublets share a count.
    trade = role == 4
    repeat = role == 2
    swap = role >= 4
    two = role >= 2
    a = np.c_[swap * sign, trade * sign, repeat * sign, trade, repeat]
    b = np.c_[phase, phase * sign, phase * two, phase * swap * sign, phase * trade * sign]
    return dict(order=a, time=b, full=np.c_[a, b])


def correct(y, offset, w, x):
    beta = np.zeros(x.shape[1])
    reg = np.eye(len(beta)) * 32
    for _ in range(20):
        p = expit(x @ beta + offset)
        grad = x.T @ (w * (p - y)) + reg @ beta
        if abs(grad).max() < 1e-7:
            return beta
        beta -= np.linalg.solve(x.T @ (x * (w * p * (1 - p))[:, None]) + reg, grad)
    raise ValueError("role correction failed")


def learn(d, g, b, t, groups, use):
    y = t["win"]
    truth = targets(gun())
    i, k = np.nonzero(truth[:, 1:])
    k = k + 1
    w = truth[i, k]
    change = changes(g)
    design = np.c_[t["base"], change[np.arange(len(y)), b["code"]]]
    x = features()
    z = labels()
    np.testing.assert_array_equal(t["r"], z["r"])
    teacher = next_state(d, z, t)
    fold = pd.factorize(d.series.iloc[t["r"]], sort=True)[0] % 3
    out = {key: np.full((use.sum(), 21), np.nan) for key in [*x, "soft", "hybrid"]}
    for a, v in groups:
        assert not (a & v).any()
        m = fitlog(design[a], y[a])
        ii = a[i]
        u = i[ii]
        q = k[ii]
        raw = m.decision_function(design[u])
        label = teach(a, fold, teacher, z, y)
        for key in out:
            mat = x.get(key, x["full"])
            target = label if key == "soft" else (label + y) / 2 if key == "hybrid" else y
            out[key][v[use]] = mat @ correct(target[u], raw, w[ii], mat[q])
    return out


def balance(p, base, law):
    # Rescale deviations using available space toward 0 or 1.
    a = law @ HMAP
    mean = ((p * law) @ HMAP) / a.clip(min=1e-80)
    target = base.clip(0, 1)
    scale = np.where(mean < target, (1 - target) / (1 - mean).clip(min=1e-15), target / mean.clip(min=1e-15))
    out = target[:, H] + scale[:, H] * (p - mean[:, H])
    np.testing.assert_allclose((law * out) @ HMAP, a * base, atol=1e-7)
    return out


def build(s):
    d = development()[0]
    g = data()[0]
    t = read()
    b = grid()
    r = t["r"]
    for z in [g, b, gun()]:
        np.testing.assert_array_equal(z["r"], r)
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    loc = r[use]
    law = collapse(s, loc)
    base = value(t, b, g, groups, use, s)
    delta = learn(d, g, b, t, groups, use)
    margin = law @ KMAP
    role = {}

    def store(name, p):
        won = (law * p) @ KMAP
        role[name] = np.stack([margin - won, won], 2)
        assert role[name].min() > -1e-7

    store("base", base[:, H])
    np.testing.assert_allclose(role["base"], get("covetime", s, loc, "full"), atol=1e-6)
    raw = logit(base[:, H].clip(1e-10, 1 - 1e-10))
    for key, shift in delta.items():
        p = expit(raw + shift[:, K])
        store(key, p)
        if key == "full":
            store("balance", balance(p, base, law))
    np.savez(path(s), r=loc, law=law.astype("f"), pay=base, shift=delta["full"], **role)


def score():
    d = development()[0]
    t = gun()
    y = targets(t)
    truth = y[:, :, None] * np.eye(2)[d.win.to_numpy()[t["r"]].astype(int)][:, None, :]
    k, win = np.indices((21, 2)).reshape(2, -1)
    v = np.where(k > 10, k - 10, k)
    role = (v + 1) // 2
    convert = (v % 2) == win
    tasks = dict(
        joint=np.eye(42),
        win=win[:, None],
        trade=((role == 4) & ~convert)[:, None],
        other=((role == 5) & ~convert)[:, None],
        repeat=((role == 2) & convert)[:, None],
        late=((k > 10) & convert)[:, None],
        early=((k > 0) & (k <= 10) & convert)[:, None],
    )
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as z:
            r = z["r"]
            pred = {k: z[k].reshape(len(r), 42) for k in ["base", "order", "time", "full", "balance", "soft", "hybrid"]}
        frame = d.iloc[r]
        f = truth[np.searchsorted(t["r"], r)].reshape(len(r), 42)
        for task, F in tasks.items():
            actual = f @ F
            w = weights(frame) if task == "win" else np.ones(len(r)) / len(r)
            estimates = {k: p @ F for k, p in pred.items()}
            err = {k: ((p - actual) ** 2).sum(1) for k, p in estimates.items()}
            for key, ref in [(k, "base") for k in pred if k != "base"] + [("full", "order"), ("full", "time")]:
                if task == "win" and key == "balance":
                    continue
                if s != "strict" and task not in ["win", "joint", "trade"]:
                    continue
                gain = err[ref] - err[key]
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        model=key,
                        ref=ref,
                        n=len(frame),
                        base=w @ err[ref],
                        brier=w @ err[key],
                        gain=w @ gain,
                        forecast=w @ estimates[key][:, 0],
                        observed=w @ actual[:, 0],
                        **compare(frame, gain, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reefprice.csv", index=False)
    print(
        df.query("split=='strict' and task in ['win','trade']")[
            ["task", "model", "ref", "base", "brier", "gain", "series_low", "series_high"]
        ]
        .round(8)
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
