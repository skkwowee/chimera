"""Separate geometric access, smoke chord depth and aim. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from startcover16 import clouds
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldturngate16 import read


def depth(bank, u, src, dst):
    scale = np.array([144.0, 144.0, 100.0])
    edge = (dst - src) / scale
    length = np.linalg.norm(edge, axis=1).clip(min=1e-9)
    unit = edge / length[:, None]
    longest = np.zeros(len(u))
    for k in range(bank.shape[1]):
        ids = np.flatnonzero(np.isfinite(bank[u, k, 0]))
        offset = (bank[u[ids], k] - src[ids]) / scale
        center = (offset * unit[ids]).sum(1)
        radius = np.sqrt((1 - (offset**2).sum(1) + center**2).clip(min=0))
        chord = np.minimum(center + radius, length[ids]) - np.maximum(center - radius, 0)
        longest[ids] = np.maximum(longest[ids], np.where(radius > 0, chord, 0))
    assert longest.max() < 2.000001
    return longest / 2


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
    bank = clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25))
    src = now[u, s, :3].copy()
    src[:, 2] += 64 - 18 * now[u, s, 11]
    body = now[u, v, :3].copy()
    body[:, 2] += 45 - 14 * now[u, v, 11]
    torso = depth(bank, u, src, body)
    head = depth(bank, u, src, src[rev])
    np.testing.assert_array_equal((torso > 0)[keep[u]], fog[keep[u], 2])
    soft = np.minimum(torso, head)
    aligned = data["full"][:, -2]
    angle = np.c_[wall[:, 2] * aligned, wall[rev, 2] * aligned[rev], wall[:, 2] * aligned * aligned[rev]]
    attenuation = np.c_[soft, soft * wall[:, 2], soft * aligned * wall[:, 2]]
    designs = dict(
        dry=dry,
        binary=np.c_[dry, fog[:, 2], fog[:, 2] * wall[:, 2]],
        aim=np.c_[dry, angle],
        soft=np.c_[dry, angle, attenuation],
    )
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
        tests = [("soft", k) for k in ["dry", "binary", "aim"]] + [("binary", "dry"), ("aim", "dry")]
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
    pd.DataFrame(rows).to_csv(OUT / "worlddepth16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worlddepth16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
