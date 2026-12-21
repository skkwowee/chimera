"""Quiet personal firearm damage risk in two seconds, development only.

Compare coarse, fine and misassigned potential sound activity. Train
on quiet pauses only. Sample a fixed eighth of negatives and every
positive during fitting. Remove the case-control intercept shift for
inference and score all eligible player-pauses. Features use only self,
anonymous radius proxies, teammates' telemetry and static map probes.
Alternate controls rotating teammate cues never enter review forecasts.
"""

import argparse

import numpy as np
import pandas as pd
from crestview16 import targets
from history16 import OUT, development, load_forecasts
from leanwarn16 import first
from pressmatch16 import compare
from scipy.special import expit
from shorerace16 import fit
from shoreview16 import assemble
from strandfit16 import SPLITS
from volleyfirst16 import folds


def path(s):
    return OUT / f"shorequiet-{s}-local.npz"


def prepare():
    d, h = development()[:2]
    t, x, forms = assemble(d, h)
    good = t["quiet"]
    take = np.flatnonzero(good)
    r = t["r"][take]
    i = t["i"][take]
    lag = targets(t)["hurt"][take]
    y = (lag > 0) & (lag <= 128)
    # Select only the rows and features that can vary in a quiet moment.
    base = forms["team"]
    aux = {k: np.setdiff1d(forms[k], base) for k in ["raw", "discount", "wrong", "lag", "counts", "react"]}
    use = np.unique(np.concatenate([base, *aux.values()]))
    remap = np.full(x.shape[1], -1)
    remap[use] = np.arange(len(use))
    z = np.ascontiguousarray(x[np.ix_(take, use)], dtype="f")
    assert np.all(z[:, remap[base[0]]] == 1)
    z[:, remap[base[0]]] = 6
    out = {k: remap[forms[k]] for k in ["team", *aux]}
    assert all((v >= 0).all() for v in out.values())
    np.savez(OUT / "shorequiet-design-local.npz", r=r, i=i, y=y, take=take, z=z, **out)


def build(s):
    d = development()[0]
    with np.load(OUT / "shorequiet-design-local.npz") as f:
        data = dict(f)
    r, i, y, take, z = [data.pop(k) for k in ["r", "i", "y", "take", "z"]]
    n = len(load_forecasts()[0])
    anchor, ix = np.unique(r, return_inverse=True)
    use, groups = folds(d, anchor, n, s)
    selected = use[ix]
    keep = y | (np.random.default_rng(1664).random(len(r)) < 0.125)
    pred = {k: np.zeros(len(r)) for k in data}
    seen = np.zeros(len(r), bool)
    # Fit on case-control rows in each training fold. Compress constants.
    for j, (a, b) in enumerate(groups):
        tr = np.flatnonzero(a[ix] & keep)
        te = np.flatnonzero(b[ix])
        assert not seen[te].any() and not a[ix[te]].any()
        seen[te] = True
        design = z[tr].astype(float)
        active = np.any(design != 0, axis=0)
        test = z[te]
        for k, cols in data.items():
            cols = cols[active[cols]]
            matrix = np.ascontiguousarray(design[:, cols])
            coef = fit(matrix, y[tr].astype(float), 10)
            pred[k][te] = expit(test[:, cols] @ coef - np.log(8))
        if j % 10 == 0:
            print(s, j, flush=True)
    np.testing.assert_array_equal(seen, selected)
    np.savez(
        path(s),
        r=r[selected],
        take=take[selected],
        y=y[selected],
        i=i[selected],
        **{k: v[selected] for k, v in pred.items()},
    )


def score():
    d = development()[0]
    with np.load(OUT / "shoreview-local.npz") as f:
        t = dict(f)
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            data = dict(f)
        r, take, y, i = [data.pop(k) for k in ["r", "take", "y", "i"]]
        assert t["quiet"][take].all()
        np.testing.assert_array_equal(t["r"][take], r)
        np.testing.assert_array_equal(t["i"][take], i)
        sec = d.seconds.to_numpy()[r]
        if s == "strict":
            data["linear"] = t["hurt_discount"][take]
            data["original"] = t["hurt_clock"][take]
        once = first(r >= 0, 10 * seq[r] + i, sec)
        for scope, m in dict(
            all=np.arange(len(r)),
            first=once,
            step=np.flatnonzero(t["step"][take]),
            extra_pulse=np.flatnonzero(t["fine_unexplained"][take]),
        ).items():
            if s != "strict" and scope != "all":
                continue
            frame = d.iloc[r[m]]
            w = np.full(len(frame), 1 / len(frame))
            for k in data:
                if k == "discount":
                    continue
                p, q = data[k][m], data["discount"][m]
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=k,
                        obs=y[m].mean(),
                        estimate=q.mean(),
                        old=p.mean(),
                        **compare(frame, y[m], p, q, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "shorequiet.csv", index=False)
    print(
        df.query("scope=='all' and (split=='strict' or ref in ['raw','team'])")
        .iloc[:, :10]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--split", choices=SPLITS)
    a.add_argument("--score", action="store_true")
    a.add_argument("--prepare", action="store_true")
    opt = a.parse_args()
    if opt.prepare:
        prepare()
    elif opt.split:
        build(opt.split)
    else:
        if not opt.score:
            prepare()
            for s in SPLITS:
                build(s)
        score()
