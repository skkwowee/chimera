"""Recover residual count laws for each possible first two gun deaths.

Preplant development only. Each fold removes the same test groups as
strandvalue. A residual can occur before or after a firearm death.
Cache the count laws and roster payoffs, checking both reconstructions
against the earlier held-out forecasts. Inputs are local study caches.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from strandcount16 import STRATA, data, ladder
from strandgrid16 import grid, targets
from strandvalue16 import SPLITS, actors, mass, surface
from strandvalue16 import path as baseline
from volleyfirst16 import folds

REVERSE = [0, 2, 1, 5, 4, 3]


def path(split):
    return OUT / f"braidtail-{split}-local.npz"


def build(split):
    d, z = data()
    pre = z["pre"]
    use, groups = folds(d, np.arange(len(d)), len(load_forecasts()[0]), split)
    r = np.flatnonzero(use & pre)
    with np.load(baseline(split)) as f:
        np.testing.assert_array_equal(f["use"], use)
        ref = f["held"][r]
    v = actors(grid())
    label = targets() > 0
    mass(z, use, split)
    start = z["mass"][use[pre]]
    assert np.array_equal(STRATA[:, ::-1], STRATA[REVERSE])
    fn = ladder(z, "extra")
    tails = np.zeros((len(d), 2, 6, 6))
    base = np.zeros((len(d), 36))
    price = np.zeros((len(d), 10))
    seen = np.zeros(len(d), bool)
    for i, (a, b) in enumerate(groups):
        b = b & pre
        assert not (a & b).any() and not seen[b].any()
        seen[b] = True
        tails[b] = fn(a, b)
        base[b], price[b] = surface(z, v, label, a & pre, b, True, True)
        if i % 25 == 0:
            print(split, i, flush=True)
    np.testing.assert_array_equal(seen, use & pre)
    tails = tails[r]
    ct = tails[:, 1, REVERSE]
    joint = tails[:, 0, :, :, None] * ct[:, :, None, :]
    extended = (joint * start[:, :, None, None]).sum(1).reshape(-1, 36)
    np.testing.assert_allclose(ref, extended, atol=1e-8)
    np.testing.assert_allclose(joint.sum((2, 3)), 1, atol=1e-9)
    assert (joint >= 0).all()
    np.savez(path(split), r=r, start=start, tails=tails, base=base[r], price=price[r])


def read(split):
    with np.load(path(split)) as f:
        u = dict(f)
    t = u.pop("tails")
    u["residual"] = (t[:, 0, :, :, None] * t[:, 1, REVERSE, None, :]).reshape(-1, 6, 36)
    u["counts"] = (u["start"][:, :, None] * u["residual"]).sum(1)
    return u


def score():
    out = []
    d = development()[0]
    for split in SPLITS:
        g = read(split)
        r = g["r"]
        lost = (targets()[r] > 0).sum(1)
        for j, (t, ct) in enumerate(STRATA):
            k = np.indices((6, 6)).sum(0).ravel()
            p = g["start"][:, j]
            q = g["residual"][:, j]
            np.testing.assert_allclose(q[:, k < t + ct], 0)
            out.append(
                dict(
                    split=split,
                    n=len(r),
                    series=d.series.iloc[r].nunique(),
                    gun_t=t,
                    gun_ct=ct,
                    expected=p.sum(),
                    extra_event=p @ q[:, k > t + ct].sum(1),
                    extra_losses=p @ (q @ (k - t - ct)),
                    observed_total=lost.sum(),
                )
            )
    df = pd.DataFrame(out)
    df.to_csv(OUT / "braidtail.csv", index=False)
    print(df.query("split=='strict'").round(5).to_string(index=False))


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
