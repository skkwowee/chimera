"""Allied coverage of the same target at tick 16. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldturngate16 import read


def support(old, now, u, s, v, rev, wall, ready, cue, aim, dry):
    live = old[:, :, 5] > 0
    peer = rotate(live)
    idx = np.full((len(old), 10, 10), -1)
    idx[u, s, v] = np.arange(len(u))
    other = idx[u, s, peer[u, v]]
    np.testing.assert_array_equal(np.sort(other), np.arange(len(u)))
    # Candidate allies share the shooter's side but exclude the shooter.
    teammates = np.arange(5)[None, :] + 5 * (s[:, None] // 5)
    a = idx[u[:, None], teammates, v[:, None]]
    eligible = (a >= 0) & (teammates != s[:, None])
    a = a.clip(min=0)
    gap = now[u, s, :3] - now[u, v, :3]
    near = np.exp(-np.linalg.norm(gap, axis=1) / 650)
    move = now[u, s, :3] - old[u, s, :3]
    closing = -(move * gap).sum(1) / np.linalg.norm(gap, axis=1).clip(1) / 60
    access = wall[:, 2] * ready
    sight = access * aim

    def agg(z):
        return (z[a] * eligible).sum(1)

    def both(z):
        return np.c_[z, z[rev]]

    shot = cue[u, s, 0]
    steps = cue[u, s, 1]
    counts = np.c_[eligible.sum(1), agg(near), agg(shot), agg(steps)]
    group = np.c_[agg(access), agg(sight), agg(near * closing), agg(sight * shot)]
    # Keep the shooter's teammates, but assess their lines to another live target.
    common = np.c_[dry, both(counts)]
    return dict(
        dry=dry,
        context=common,
        cover=np.c_[common, both(group)],
        wrong=np.c_[common, both(group[other])],
        lines=np.c_[common, both(group[:, :2])],
    )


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
    designs = support(old, now, u, s, v, rev, wall, ready, cue, data["full"][:, -2], dry)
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
            # Separate the identity of the victim from the order within the duel.
            by_victim = np.bincount(10 * u + v, err, minlength=10 * n).reshape(n, 10)
            losses[name] = np.c_[
                losses[name], (by_victim**2).sum(1), group((err + err[rev]) ** 2) * 0.5 + group(err) ** 2
            ]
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
        tests = [("cover", k) for k in ["dry", "context", "wrong", "lines"]] + [
            ("lines", "context"),
            ("context", "dry"),
        ]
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
            ["pair", "direction", "trade", "win", "new", "steady", "blocked", "smoke", "victim", "unordered"],
        )
    pd.DataFrame(rows).to_csv(OUT / "worldsupportgate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldsupportgate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
