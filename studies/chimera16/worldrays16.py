"""Updated spectator lines of sight and aim at +16 ticks. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from fordrole16 import read as original
from gapliveview16 import flash_estimate
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldturngate16 import read


def rays(d, r, t, old, mid, now, u, s, v):
    frames = np.stack([old[:, :, :15], mid, now], axis=1)
    eye = frames[..., :3].copy()
    eye[..., 2] += 64 - 18 * frames[..., 11]
    body = frames[..., :3].copy()
    body[..., 2] += 45 - 14 * frames[..., 11]
    wall = np.zeros((len(u), 3), bool)
    fog = np.zeros_like(wall)
    meta = d.iloc[r].reset_index(drop=True)
    for name, ids in meta.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / f"tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = np.flatnonzero(np.isin(u, ids))
        h = u[a]
        for k in range(3):
            src = eye[h, k, s[a]]
            wall[a, k] = clear(scene, src, eye[h, k, v[a]]) | clear(scene, src, body[h, k, v[a]])
        del mesh, scene, tri
    for k in range(3):
        smoke = clouds(meta.assign(seconds=t["clock"] + k / 8))
        fog[:, k] = obscured(smoke, u, eye[u, k, s], body[u, k, v])
    line = wall & ~fog
    np.testing.assert_array_equal(line[:, 0], original()["current"][u, s, v])
    raw = np.concatenate([t["x"][:, :-1, :, 14], frames[..., 14]], axis=1)
    flash = flash_estimate(raw, -np.r_[OFF, 8, 16])[:, -1]
    return line, wall, fog, flash[u, s] < 0.1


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

    designs = dict(
        base=data["full"], dry=add(data["full"], wall), screen=add(data["full"], line), frozen=add(data["damage"], line)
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
        tests = [("screen", k) for k in ["base", "dry", "frozen"]]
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
    pd.DataFrame(rows).to_csv(OUT / "worldrays16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldrays16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
