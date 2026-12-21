"""Conditional round odds for each possible opening gun duel.

Reverse the braid calculation. For each possible group of zero to two
gun victims, average its roster payoff over the conditional distribution
of *all* losses. Collapse the second-shot distribution to a value for
each possible first directed gun kill or no kill. Reweight these 51
values at identical player states. Check against the original forward
pass. No realized future event enters a held forecast.

Prices are associations conditional on a possible event. The alternatives
are not simulated interventions. The no-kill outcome allows other deaths.
"""

import argparse

import numpy as np
import pandas as pd
from braidblend16 import path as reference
from braidset16 import CODE, GROUP, GUN, A, B, M
from braidtail16 import read
from braidwin16 import design
from commitstrict16 import compare
from edgejoint16 import combine
from edgepick16 import sides
from history16 import OUT, development, load_forecasts
from order16 import weights
from replymix16 import load
from scipy.special import expit
from strandcount16 import data
from strandfit16 import SPLITS, bank
from strandgrid16 import grid, targets
from strandvalue16 import actors, surface
from volleyfirst16 import folds
from weavefit16 import distribution
from weavegrid16 import CELL, SETS

WHICH = np.searchsorted(GUN, CODE)


def path(split):
    return OUT / f"focalprice-{split}-local.npz"


def parts(p):
    a, b = sides(p[:, :50])
    incidence = (a + b).sum(1)
    assert (incidence > 0).all()
    return incidence, (a + b) / incidence[:, None], a / (a + b).clip(min=1e-60)


def forecast(law, values):
    return (law * values).sum(1)


def build(split):
    d, z = data()
    g = grid()
    z = design(g, z)
    use, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    pre = z["pre"]
    r = np.flatnonzero(use & pre)
    tails = read(split)
    np.testing.assert_array_equal(r, tails["r"])
    live = g["live"]
    f = bank(split)
    identity = actors(g)
    label = targets() > 0
    result = np.zeros((len(r), 56))
    for step, (tr, te) in enumerate(groups):
        a, b = tr & pre, te & pre
        logits, price = surface(z, identity, label, a, b, True, True)
        ids = np.flatnonzero(b)
        for start in range(0, len(ids), 256):
            sl = slice(start, start + 256)
            u = ids[sl]
            idx = np.searchsorted(r, u)
            np.testing.assert_array_equal(r[idx], u)
            p = distribution(f["joint"][u], f["terms"][u], live[u])
            value = expit(logits[sl][:, CELL] + price[sl] @ SETS.T)
            den = (M @ p.T).T
            rewards = (M @ (value * p).T).T
            mean = np.divide(rewards, den, out=np.zeros_like(den), where=den > 0)
            contribution = mean * tails["residual"][idx][:, GROUP[A], B]
            result[idx] = np.add.reduceat(contribution, np.flatnonzero(np.r_[True, np.diff(A) > 0]), axis=1)
        if step % 20 == 0:
            print(split, step, flush=True)
    attack = load("triggerjoint", split, r)["pooled"]
    pressure = load("reticledir", split, r)["support"]
    mix = load("replymix", split, r)
    values = np.zeros_like(pressure)
    once = values.copy()
    for start in range(0, len(r), 384):
        u = slice(start, start + 384)
        cost = result[u][:, WHICH]
        single = mix["single"][u]
        two = mix["two"][u].astype(float)
        total = single + two.sum(2)
        np.testing.assert_allclose(total, attack[u, :50], atol=1e-6)
        worth = single * cost[:, 1:51] + (two * cost[:, 51:].reshape(-1, 50, 40)).sum(2)
        values[u, :50] = worth / total.clip(min=1e-70)
        values[u, 50] = cost[:, 0]
        once[u] = np.c_[cost[:, 1:51], cost[:, 0]]
    with np.load(reference(split)) as f:
        for k, q in [("pressure", pressure), ("attack", attack)]:
            assert (values[q > 0] > 0).all()
            np.testing.assert_allclose(forecast(q, values), f[k][r], atol=2e-7, rtol=0)
        wide = f["wide"][r]
    np.savez(path(split), r=r, values=values, once=once, wide=wide, pressure=pressure, attack=attack)


def readout(split):
    with np.load(path(split)) as f:
        return dict(f)


def score():
    d = development()[0]
    g = grid()
    rows = []
    for split in SPLITS:
        z = readout(split)
        r = z["r"]
        v = z["values"]
        masks = dict(all=r >= 0, ray=~g["hidden"][r])
        if split == "strict":
            masks.update(hidden=g["hidden"][r], sight=g["aim"][r, :, 1].any(1))
        p = z["pressure"]
        h, pair, who = parts(p)
        reverse = combine(h, pair, 1 - who)
        full = forecast(p, v)
        out = dict(
            pressure=full,
            attack=forecast(z["attack"], v),
            direct=z["wide"],
            none=v[:, 50],
            symmetric=forecast(combine(h, pair, np.full_like(who, 0.5)), v),
            reverse=forecast(reverse, v),
            one=forecast(p, z["once"]),
        )
        for scope, m in masks.items():
            frame = d.iloc[r[m]]
            w = weights(frame)
            y = frame.win.to_numpy()
            for ref, q in out.items():
                if ref == "pressure":
                    continue
                a = (q[m] - y) ** 2
                b = (full[m] - y) ** 2
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        ref=ref,
                        n=m.sum(),
                        base=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        move=w @ abs(full[m] - q[m]),
                        **compare(frame, a - b, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "focalprice.csv", index=False)
    print(df.query("split=='strict' and scope in ['all','ray']").iloc[:, :8].round(6).to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    opts = a.parse_args()
    if opts.split:
        build(opts.split)
    else:
        if not opts.score:
            for name in SPLITS:
                build(name)
        score()
