"""Five-second site presence for every living slot at every preplant pause.

Fix the site using current T presence and C4 travel. A positive label
requires a living observed player within 900 route units of that site
at the five-second endpoint, including after a plant. Every early end
or missing sample counts as no recorded presence. Separate staying and
arriving diagnostics. Static position, kit, instantaneous pressure,
movement before cutoff and estimated demo cues are spectator features.
No future pose or actual death enters a predictor. Distance is a nav
proxy and proximity does not establish sight or control.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from strandfit16 import SPLITS
from strandgrid16 import targets
from volleyfirst16 import folds


def path(s):
    return OUT / f"tidezone-{s}-local.npz"


def labels(g, t):
    r = g["r"]
    at = t["after"]
    with np.load(OUT / "pressgrid-local.npz") as z:
        dist = z["dist"][:, :, -1, :, 0]
        np.testing.assert_allclose(dist[r, t["site"]], g["route"][:, 0])
        current = (dist[r, t["site"]] <= 900) & g["live"]
        area = (dist[at.clip(min=0), t["site"]] <= 900) & t["survives"]
    dead = targets()[r] > 0
    np.testing.assert_array_equal(t["survives"], (at >= 0)[:, None] & g["live"] & ~dead)
    assert not (area & dead).any()
    return area, current, dead


def design(g):
    r = g["r"]
    n = len(r)
    z = g["route"][:, 0]
    other = g["route"][:, 1]
    q, k = np.where(g["live"])
    peer = g["peer"][q, k]
    side = k // 5
    dist = z[q, k]
    inside = dist <= 900
    x = (dist - 900) / 450
    radius = np.exp(-abs(x))
    near = expit(-x * 2)
    cur = expit(-x * 7)
    c = g["carrier"]
    live = g["live"]

    def pair(a):
        return a.reshape(n, 2, 5).sum(2)[q]

    mass = pair(live * expit((900 - z) / 275))
    count = pair(live)
    focus = (np.exp(-z / 1200) * c).sum(1)[q]
    clock = g["clock"][q] / 100
    gear = g["gear"][q, k]
    hp = g["health"][q, k]
    cover = np.load(OUT / "breachlane-local.npz")["x"][:, 0]
    danger = cover[q, k][:, [4, 5, 6, 8, 10]]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        status = f["state"].reshape(n, 10, 5, -1)
        ready = status[q, k, :, 16].max(1)
        fight = status[q, k, :][:, :, [9, 10, 13, 15, 24]].max(1)
    knots = np.arange(-1.8, 3.1, 0.45)
    spline = expit((knots - x[:, None]) * 7)

    def smooth(v):
        return spline * v[:, None]

    shared = np.c_[
        np.ones(len(q)),
        side,
        clock,
        clock**3,
        g["confidence"][q],
        count,
        mass,
        focus,
        c[q, k],
        c[q].any(1),
        hp,
        gear,
        ready,
        near,
        cur,
        inside,
        radius,
        (dist / 3000).clip(max=1.2),
        np.exp(-other[q, k] / 900),
        danger,
        fight,
        spline,
        smooth(side),
        smooth(c[q, k]),
        smooth(focus),
    ]
    speed = g["stride"]

    def motion(j, old=False):
        a = g["step"][q, 0, 0 if old else -1, j]
        b = g["step"][q, 1, 0 if old else -1, j]
        vel = speed[q, -3 if old else -1, j]
        return np.c_[
            a,
            b,
            a - b,
            vel,
            (a > 0.5),
            (a < -0.5),
            smooth(a),
            smooth(vel),
            smooth((a > 0.5) * vel),
            a * side,
            vel * side,
        ]

    def heading(j, old=False):
        v = g["align"][q, 0, j, 2 if old else 0]
        return np.c_[v, smooth(v), v * side, g["align"][q, 1, j, 2 if old else 0]]

    def cues(j, old=False):
        cue = g["signals"][q, 0 if old else 1, j]
        drift = g["step"][q, 0, -1, k]
        return np.c_[cue, cue * near[:, None], cue * drift[:, None], cue * side[:, None], cue * radius[:, None]]

    blocks = dict(
        static=shared,
        move=motion(k),
        aim=heading(k),
        cue=cues(k),
        shift=motion(peer),
        turn=heading(peer),
        fake=cues(peer),
        old=motion(k, True),
        past=heading(k, True),
        lag=cues(k, True),
    )
    ids = {}
    offset = 0
    for key, v in blocks.items():
        ids[key] = np.arange(offset, offset + v.shape[1])
        offset += v.shape[1]

    def group(*keys):
        return np.concatenate([ids["static"], *[ids[k] for k in keys]])

    forms = dict(
        static=group(),
        move=group("move"),
        aim=group("move", "aim"),
        full=group("move", "aim", "cue"),
        wrong=group("shift", "turn", "fake"),
        peer=group("move", "aim", "fake"),
        prior=group("old", "past", "lag"),
        late=group("move", "aim", "lag"),
    )
    return q, k, np.column_stack(list(blocks.values())), forms


def build(s):
    d = development()[0]
    g, t = data()
    area, current, dead = labels(g, t)
    r = g["r"]
    q, k, x, forms = design(g)
    y = area[q, k].astype(float)
    use, groups = folds(d, r, len(load_forecasts()[0]), s)
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    who = np.unique(code, return_index=True)[1]
    block = [np.flatnonzero(code[q] == code[i]) for i in who]
    keep = ~dead[q, k]

    def stats(m):
        gram = []
        goal = []
        for a in block:
            ids = a[m[a]]
            z = x[ids]
            gram.append(z.T @ z)
            goal.append(z.T @ y[ids])
        return np.stack(gram), np.stack(goal)

    pred = {}
    for conditional in (False, True):
        gram, goal = stats(keep if conditional else q >= 0)
        tests = forms if conditional else dict(direct=forms["full"], plain=forms["static"])
        seen = np.zeros(len(q), bool)
        for a, b in groups:
            j = a[who]
            assert np.array_equal(np.unique(code[a]), code[who[j]])
            assert a.sum() == np.isin(code, code[who[j]]).sum()
            te = np.flatnonzero(b[q])
            assert not seen[te].any()
            seen[te] = True
            A = gram[j].sum(0)
            v = goal[j].sum(0)
            for key, cols in tests.items():
                reg = np.eye(len(cols)) * 12
                reg[0, 0] = 0
                beta = np.linalg.solve(A[np.ix_(cols, cols)] + reg, v[cols])
                val = x[np.ix_(te, cols)] @ beta
                out = pred.setdefault(key, np.zeros_like(area, dtype=float))
                out[q[te], k[te]] = val.clip(0, 1)
        np.testing.assert_array_equal(seen, use[q])
    with np.load(OUT / f"braidrate-{s}-local.npz") as f:
        np.testing.assert_array_equal(r[use], f["r"])
        risk = f["pressure_risk"]
    np.savez(path(s), r=r[use], risk=risk, **{key: v[use] for key, v in pred.items()})


def score():
    d = development()[0]
    g, t = data()
    y, now, dead = labels(g, t)
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as f:
            z = dict(f)
        r = z.pop("r")
        a = np.searchsorted(g["r"], r)
        survival = 1 - z.pop("risk")
        for k in list(z):
            if k not in ("direct", "plain"):
                z[k] *= survival
        valid = g["live"][a]
        for scope, m in dict(
            all=valid,
            remain=now[a],
            arrive=valid & ~now[a],
            T=valid & (np.arange(10) < 5),
            CT=valid & (np.arange(10) >= 5),
            observed=valid & ~t["missing"][a, None],
        ).items():
            if scope != "all" and s != "strict":
                continue
            i, j = np.where(m)
            f = d.iloc[r[i]]
            w = np.full(len(f), 1 / len(f))
            target = y[a[i], j]
            for ref in z:
                if ref == "full":
                    continue
                p = z[ref][i, j]
                v = z["full"][i, j]
                old = (target - p) ** 2
                new = (target - v) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        ref=ref,
                        n=len(f),
                        truth=target.mean(),
                        pred=v.mean(),
                        base=w @ old,
                        score=w @ new,
                        gain=w @ (old - new),
                        **compare(f, old - new, w),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tidezone.csv", index=False)
    print(df.query("scope=='all' and (split=='strict' or ref=='direct')").iloc[:, :9].round(7).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if not args.score:
        for s in [args.split] if args.split else SPLITS:
            build(s)
    if not args.split:
        score()
