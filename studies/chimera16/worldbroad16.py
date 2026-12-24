"""Preplant kill clocks, competing replies and side advantage. Development only."""

import argparse

import numpy as np
import pandas as pd
from estuaryrole16 import core
from fordrole16 import features, read
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from volleyfirst16 import folds
from worldduel16 import compare, fit


def panel():
    d = development()[0]
    t = core()
    z = read()
    r = t["r"]
    np.testing.assert_array_equal(z["r"], r)
    now = t["x"][:, -1]
    live = now[:, :, 5] > 0
    with np.load(OUT / "breachgrid-local.npz") as f:
        j = pd.Index(f["r"]).get_indexer(r)
        assert (j >= 0).all()
        keep = f["delay"][j] * 64 > t["lag"]
    np.testing.assert_array_equal(~keep, now[:, :, 13].any(1))
    assert not t["miss"][:, -1].any()
    groups = d.groupby(["series", "demo", "round"])
    g = groups.ngroup().to_numpy()[r]
    meta = groups.first().reset_index()
    n = len(r)
    u, s, v = z["u"], z["i"], z["j"]
    lookup = np.full((n, 10, 10), -1)
    lookup[u, s, v] = np.arange(len(u))
    rev = lookup[u, v, s]
    np.testing.assert_array_equal(rev[rev], np.arange(len(u)))
    raw = features(t, z)["static"]
    # Exclude the preselected helper and its opponent flag.
    simple = np.delete(raw, [4, 5], axis=1)
    paths = z["paths"]

    def add(k):
        a = np.maximum(paths[:, k, :2].max((1, 2)), paths[:, 2:, :2, 0].max((1, 2)))
        return np.c_[simple, a, a[rev]]

    x = add(0)

    def side(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    count = side(live)
    ctx = np.c_[
        np.ones(n),
        t["s"] < 5,
        t["clock"] / 115,
        count,
        count[:, 0] * count[:, 1],
        side(now[:, :, 5]) / 100,
        side(now[:, :, 6]) / 100,
        side(now[:, :, 7]) / 4500,
        now[:, :, 15].sum(1),
    ]
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    net = np.zeros((n, 2))
    label = np.zeros((len(u), 3), bool)
    lag = np.full(n, 999)
    for h, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, a, b, gun, kind, dmg = log[lo:hi].T
        dt = stamp - t["tick"][h]
        active = (dt > 0) & (dt <= 320) & (b >= 0)
        died = active & (kind == 1)
        net[h] = np.where(b[died] < 5, -1, 1) @ (dt[died, None] <= np.array([128, 320]))
        legal = active & (a >= 0) & (gun == 1) & (a // 5 != b // 5)
        death = legal & (kind == 1)
        lag[h] = dt[death].min(initial=999)
        first = death & (dt == lag[h])
        if first.sum() == 1:
            pos = lookup[h, a[first], b[first]].item()
            assert pos >= 0
            label[pos, :2] = [lag[h] <= 128, True]
        hurt = legal & (kind == 0) & (dmg > 0) & (dt < lag[h]) & (dt <= 64)
        hit = hurt & (dt == dt[hurt].min(initial=999))
        ids = np.unique(lookup[h, a[hit], b[hit]])
        assert (ids >= 0).all()
        if len(ids) == 1:
            label[ids, 2] = True
    np.testing.assert_array_equal(np.bincount(u, label[:, 0], minlength=n), z["kill"] <= 128)
    nine = keep & (live.sum(1) == 9) & (t["lag"] <= 192)
    print(
        "reads rounds nine labels", keep.sum(), len(np.unique(g[keep])), nine.sum(), label[keep[u]].sum(0), flush=True
    )
    return d, meta, r, g, u, s, v, rev, keep, nine, simple, x, add(1), ctx, net, label, lag, t["s"]


def main(split):
    d, meta, r, g, u, s, v, rev, keep, nine, simple, x, back, ctx, net, label, lag, opener = panel()
    use, blocks = folds(d, r, len(load_forecasts()[0]), split)
    tr, te = map(np.stack, zip(*blocks, strict=True))
    np.testing.assert_array_equal(te.sum(0), use)
    tr = tr & keep
    use = use & keep
    assert not (tr & te).any()
    fold = te.argmax(0)
    n = len(g)
    w = tr / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
    win = d.win.to_numpy()[r]

    def group(p):
        return np.bincount(u, p, minlength=n)

    def race(features, target, weight=w):
        p = np.zeros(len(u))
        for start in range(0, len(tr), 5):
            block = slice(start, start + 5)
            co = fit(features, target, u, weight[block], True, pen=32)
            for coef, mask in zip(co, te[block], strict=True):
                a = mask[u]
                rate = np.exp(features[a] @ coef)
                p[a] = rate / (1 + np.bincount(u[a], rate, minlength=n)[u[a]])
        assert np.isfinite(p).all()
        return p

    def coef(a):
        return fit(a, win * 0.998 + 0.001, np.arange(n), w, True, pen=30)[fold]

    direct = expit((coef(ctx) * ctx).sum(1))
    rows = []
    sign = np.where(s < 5, 1.0, -1.0)
    short, long, hit = label.T
    early = race(x, short)
    late = race(x, long & ~short, w * (lag > 128))
    p5 = early + (1 - group(early)[u]) * late
    print("stages", flush=True)
    for sec, tgt, ps in [(2, short, dict(swing=early)), (5, long, dict(staged=p5)), (1, hit, {})]:
        if sec != 2:
            ps["swing"] = race(x, tgt)
        ps["static"] = race(simple, tgt)
        ps["reverse"] = race(back, tgt)
        ps["equal"] = (ps["swing"] + ps["swing"][rev]) * 0.5
        tests = [("swing", k) for k in ["static", "reverse", "equal"]]
        if sec == 5:
            tests.append(("staged", "swing"))
        outcome = group(tgt * sign)
        b = coef(np.c_[ctx, outcome])
        raw = (ctx * b[:, :-1]).sum(1)
        losses = {}
        winner = {"direct": ((direct - win) ** 2)[:, None]}
        for name, p in ps.items():
            err = p - tgt
            diff = group(sign * p)
            mass = group(p)
            forecast = (
                (1 - mass) * expit(raw)
                + (mass + diff) * 0.5 * expit(raw + b[:, -1])
                + (mass - diff) * 0.5 * expit(raw - b[:, -1])
            )
            winner[name] = ((forecast - win) ** 2)[:, None]
            losses[name] = np.c_[
                group(err**2) + group(err) ** 2,
                group(err * sign) ** 2,
                group(err * (v == opener[u])) ** 2,
                (net - diff[:, None]) ** 2,
            ]
        for scope, mask in [("all", use), ("nine", use & nine)]:
            compare(
                rows,
                meta,
                g,
                mask,
                sec * 64,
                scope,
                split,
                losses,
                tests,
                ["pair", "direction", "on_killer", "net2", "net5"],
            )
            compare(
                rows,
                meta,
                g,
                mask,
                sec * 64,
                scope,
                split,
                winner,
                tests + [(k, "direct") for k in ps if k in ("swing", "staged")],
                ["win"],
            )
        print(split, sec, flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"worldbroad16_{split}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["strict", "maps", "teams"], default="teams")
    main(**vars(p.parse_args()))
