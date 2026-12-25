"""Observed demo emissions at ticks 1-16 as directional cues. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldturngate16 import read


def signals(d, t, r):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    cue = np.zeros((len(r), 10, 2), bool)
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, a, _, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][h]
        ok = (dt > 0) & (dt <= 16) & (a >= 0)
        cue[h, a[ok & (kind == 2) & (gun == 1)], 0] = True
        cue[h, a[ok & (kind == 3)], 1] = True
    with np.load(OUT / "demosound-local.npz") as f:
        avail = f["available"][r]
    return cue, avail


def main():
    d, meta, r, g, u, s, v, rev, keep, _, _, x, _, ctx, _, _, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    old = t["x"][:, -1]
    now = read(d, t, 2)
    keep &= ((old[:, :, 5] > 0) == (now[:, :, 5] > 0)).all(1) & ~now[:, :, 13].any(1)
    mid = read(d, t, 1)
    assert OFF[-3] == -8
    prior = t["x"][:, -3]
    keep &= ~t["miss"][:, -3] & ((old[:, :, 5] > 0) == (mid[:, :, 5] > 0)).all(1)
    hurt = hits(d, r, t, u, s, v)
    dt = outcomes(d, r, t, u, s, v)
    assert (dt[keep[u]] > 16).all()

    def group(p):
        return np.bincount(u, p, minlength=n)

    stamp = np.full(n, 999)
    np.minimum.at(stamp, u, dt)
    first = (dt == stamp[u]) & (dt <= 128)
    first &= group(first)[u] == 1
    attack = v == opener[u]
    trade = group(attack * (dt <= 128))
    sign = np.where(s < 5, 1.0, -1.0)
    y = d.win.to_numpy()[r]
    ctx = np.c_[ctx, now[:, :, 5].reshape(n, 2, 5).sum(2) / 100]
    data = angles(old, now, mid, prior, u, s, v, rev, x, hurt)
    line, wall, fog, ready = rays(d, r, t, old, mid, now, u, s, v)
    new = line[:, 2] & ~line[:, 0]
    steady = line[:, 2] & line[:, 0]
    blocked = ~line[:, 2]

    def add(z, visible):
        return np.c_[z, visible[:, 1:], visible[rev, 2], ready, visible[:, 2] * ready]

    dry = add(data["full"], wall)
    cue, avail = signals(d, t, r)
    keep &= avail
    peer = rotate(old[:, :, 5] > 0)

    def cues(i, j):
        return np.c_[cue[u, i, 0], cue[u, j, 0], cue[u, i, 1], cue[u, j, 1]]

    obs = cues(s, v)
    wrong = cues(peer[u, s], peer[u, v])
    print("shots steps", cue[keep].any(1).sum(0), flush=True)
    designs = dict(dry=dry, gun=np.c_[dry, obs[:, :2]], both=np.c_[dry, obs], wrong=np.c_[dry, wrong])
    buckets = [new, steady, blocked, wall[:, 2] & fog[:, 2]]
    print("pairs,first", [(int(z[keep[u]].sum()), int((first & z & keep[u]).sum())) for z in buckets], flush=True)
    print("windows first trades", keep.sum(), first[keep[u]].sum(), trade[keep].sum(), flush=True)
    rows = []
    alerts = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        b = fit(np.c_[ctx, group(first * sign)], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        raw = (ctx * b[:, :-1]).sum(1)
        losses = {}
        for name, a in designs.items():
            p = race(a, first, u, w, fold)
            mass = group(p)
            diff = group(p * sign)
            pred = (
                (1 - mass) * expit(raw)
                + 0.5 * (mass + diff) * expit(raw + b[:, -1])
                + 0.5 * (mass - diff) * expit(raw - b[:, -1])
            )
            risk = group(p * attack)
            err = p - first
            losses[name] = np.c_[
                group(err**2) + group(err) ** 2, group(err * sign) ** 2, (risk - trade) ** 2, (pred - y) ** 2
            ]
            losses[name] = np.c_[losses[name], *[group(err**2 * z) for z in buckets]]
            flag = use & (risk >= 0.5)
            ok = flag & (trade > 0)
            alerts.append(
                dict(
                    split=split,
                    model=name,
                    reads=use.sum(),
                    events=trade[use].sum(),
                    alerts=flag.sum(),
                    expected=risk[flag].sum(),
                    true=ok.sum(),
                    false=(flag & ~ok).sum(),
                    median_s=np.median(group(dt * (dt <= 128) * attack)[ok] - 16) / 64,
                )
            )
            print(split, name, flush=True)
        tests = [("both", k) for k in ["dry", "gun", "wrong"]] + [("gun", "dry")]
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "all",
            split,
            losses,
            tests,
            ["pair", "direction", "trade", "win", "new", "steady", "blocked", "smoke"],
        )
    pd.DataFrame(rows).to_csv(OUT / "worldemission16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldemission16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
