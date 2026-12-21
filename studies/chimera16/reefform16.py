"""Carry player performance from completed rounds into the next fight.

Online development sensitivity only. Each demo starts empty. Accumulate
first-opposing-gun-kill results in disjoint five-second preplant windows
at the end of each round. Include no result from the current round.
Align players at each freeze via reefgrid. Compare signed frag counts,
net frags above expected, and a direction residual given the actual
pair in earlier rounds. Estimates pool both sides of a halftime swap.
An observed tie gets fractional credit. All forecast features used to
form historical residuals are from the same outer fit excluding this
entire demo. Never update parameters from held series.

Use a fixed quadratic prior on log odds (precision 12). For direction
accumulate observed minus expected and the pair probability variance.
For counts use one quarter unit of information per encounter. Use the
rating difference to tilt direction while preserving each pair's mass,
then average the existing second-kill and C4 outcomes. Also test the
surviving players' mean rating difference as a direct odds correction.
Wrong rotates ratings inside teams, team averages all five and personal
subtracts the team mean. Wins carry forward earlier round results minus
the preplant model at the first observed pause. No estimate of a
player's underlying talent or claim that a previous kill causes another.
"""

import argparse

import numpy as np
import pandas as pd
from breachgrid16 import SLOTS
from commitjoint16 import data
from commitstrict16 import compare
from covejoint16 import get
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development
from leanclock16 import weights
from reefgrid16 import read as roster
from replymix16 import load
from scipy.special import expit, logit
from strandfit16 import SPLITS
from volleygrid16 import read


def path(s):
    return OUT / f"reefform-{s}-local.npz"


def past(f, perm, v):
    # Only previously completed rounds of the current demo contribute.
    result = np.zeros_like(v, dtype=float)
    count = 0
    for ix in f.groupby(["series", "demo"]).indices.values():
        total = np.zeros(v.shape[1:])
        for rd in sorted(np.unique(f["round"].to_numpy()[ix])):
            j = ix[f["round"].to_numpy()[ix] == rd]
            p = perm[j[0]]
            assert (perm[j] == p).all()
            result[j] = total[p]
            total[p] += v[j].sum(0)
            count += len(j)
    assert count == len(f)
    return result


def rates(f, perm, first, truth, win):
    a, b = sides(first[:, :50])
    y, z = sides(truth)
    q = a / (a + b).clip(min=1e-60)
    seen = y + z
    assert not seen[(a + b) == 0].any()
    diff = np.eye(10)[I] - np.eye(10)[J]
    incidence = seen @ abs(diff[:25])
    scores = (y - seen * q) @ diff[:25]
    variance = (seen * q * (1 - q)) @ abs(diff[:25])
    signed = truth @ diff
    expected = first[:, :50] @ diff
    start = ~f.duplicated(["series", "demo", "round"]).to_numpy()
    sign = np.where(np.arange(10) < 5, 1, -1)
    excess = (start * (f.win.to_numpy() - win))[:, None] * sign
    risk = (start * win * (1 - win))[:, None] * np.ones(10)
    x = np.stack([scores, variance, signed, expected, incidence, excess, risk], axis=2)
    prev = past(f, perm, x)
    assert not prev[f["round"].to_numpy() == 1].any()
    # Confirm simultaneous forecasts are insensitive to labels
    # revealed in their own round by altering the last round only.
    last = f.groupby(["series", "demo"])["round"].transform("max").to_numpy() == f["round"].to_numpy()
    x[last] = 0
    np.testing.assert_array_equal(past(f, perm, x), prev)
    score, var, kd, avg, total, delta, exposure = np.moveaxis(prev, 2, 0)
    return dict(
        direction=score / (12 + var),
        net=(kd - avg) / (12 + 0.25 * total),
        raw=kd / (12 + 0.25 * total),
        wins=0.5 * delta / (12 + exposure),
    )


def price(s, r, first):
    pay = get("reefprice", s, r, "pay")
    z = load("replymix", s, r)
    stop = z["single"]
    p = z["two"]
    price = np.empty_like(first)
    for st in range(0, len(r), 384):
        j = slice(st, st + 384)
        prob = p[j]
        amount = stop[j] * pay[j, 1 + J] + np.einsum("ijk,ijk->ij", prob, pay[j][:, SLOTS])
        price[j, :50] = amount / (stop[j] + prob.sum(2, dtype=float)).clip(min=1e-60)
    price[:, 50] = pay[:, 0]
    return price


def build(s):
    d = development()[0]
    t = read()
    g = data()[0]
    np.testing.assert_array_equal(t["r"], g["r"])
    with np.load(OUT / f"reticledir-{s}-local.npz") as f:
        r = f["r"]
        first = f["support"]
    frame = d.iloc[r].reset_index(drop=True)
    # Each test demo is present in full across its preplant timeline.
    keys = d.groupby(["series", "demo"]).ngroup().to_numpy()
    np.testing.assert_array_equal(t["r"][np.isin(keys[t["r"]], keys[r])], r)
    ix = np.searchsorted(t["r"], r)
    live = g["live"][ix]
    perm = roster()[r]
    truth = t["edge"][ix]
    win = get("passagevalue", s, r, "full")
    given = price(s, r, first)
    np.testing.assert_allclose((first * given).sum(1), win, atol=1e-6)
    strength = rates(frame, perm, first, truth, win)
    primary = strength["direction"]
    avg = primary.reshape(-1, 2, 5).mean(2).repeat(5, axis=1)
    strength.update(team=avg, personal=primary - avg, wrong=np.take_along_axis(primary, g["peer"][ix], axis=1))
    a, b = sides(first[:, :50])
    q = a / (a + b).clip(min=1e-80)
    side = np.where(np.arange(10) < 5, 1, -1)
    weight = live / live.reshape(-1, 2, 5).sum(2).repeat(5, axis=1) * side
    out = dict(base=first, expect=win)
    for key, prior in strength.items():
        shift = prior[:, I[:25]] - prior[:, J[:25]]
        tilt = np.exp(shift)
        direction = q * tilt / (1 - q + q * tilt)
        new = direction * (a + b)
        back = (a + b - new).reshape(-1, 5, 5).swapaxes(1, 2).reshape(-1, 25)
        p = np.c_[new, back, first[:, 50]]
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-8)
        assert p.min() > -1e-12
        out[key] = p
        out[key + "_branch"] = (p * given).sum(1)
        out[key + "_live"] = expit(logit(win) + (weight * prior).sum(1))
    np.savez(path(s), r=r, **out)


def score():
    d = development()[0]
    t = read()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z.pop("r")
        frame = d.iloc[r]
        y = t["edge"][np.searchsorted(t["r"], r)]
        truth = np.c_[y, 1 - y.sum(1)]
        active = y.sum(1) > 0
        names = [k for k in z if k not in ["base", "expect"] and "_" not in k]
        for scope, m in dict(
            all=r >= 0, late=frame["round"].to_numpy() > 12, mid=frame["round"].between(5, 12).to_numpy()
        ).items():
            if scope != "all" and s != "strict":
                continue
            for task in ["edge", "side", "duel", "branch", "live"]:
                keep = m & active if task == "duel" else m
                f = frame[keep]
                w = weights(f) if task in ("branch", "live") else np.ones(len(f)) / len(f)
                err = {}
                for name in ["base", *names]:
                    p = z[name]
                    if task == "edge":
                        loss = ((p - truth) ** 2).sum(1)
                    elif task == "side":
                        loss = (p[:, :25].sum(1) - truth[:, :25].sum(1)) ** 2
                    elif task == "duel":
                        a, b = sides(p[:, :50])
                        yy, zz = sides(y)
                        q = a / (a + b).clip(min=1e-80)
                        loss = (yy * (1 - q) ** 2 + zz * q**2).sum(1)
                    else:
                        val = z["expect" if name == "base" else name + "_" + task]
                        loss = (val - frame.win.to_numpy()) ** 2
                    err[name] = loss[keep]
                pairs = [(k, "base") for k in names] + [("direction", k) for k in ["wrong", "team"]]
                for k, ref in pairs:
                    if scope != "all" and k not in ("direction", "wins"):
                        continue
                    gain = err[ref] - err[k]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=k,
                            ref=ref,
                            n=len(f),
                            base=w @ err[ref],
                            brier=w @ err[k],
                            gain=w @ gain,
                            **compare(f, gain, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "reefform.csv", index=False)
    print(
        df.query("split=='strict' and scope=='all' and task in ['duel','live']")[
            ["task", "model", "ref", "base", "brier", "gain", "series_low", "series_high"]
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
