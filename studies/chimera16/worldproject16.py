"""Extrapolate sightlines at tick 16. Future poses only score the geometry diagnostic. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


def project(d, r, old, now, future, u, s, v, separate=False):
    # Compare movement with frozen positions, reverse motion and teammate motion.
    pos = now[:, :, :3]
    step = pos - old[:, :, :3]
    step = step / np.maximum(1, np.linalg.norm(step, axis=2, keepdims=True) / 70)
    peer = rotate(old[:, :, 5] > 0)
    poses = [pos, pos + step, pos - step, pos + step[np.arange(len(pos))[:, None], peer], future[:, :, :3]]
    if separate:
        poses.extend([pos, pos])
    wall = np.zeros((len(u), len(poses)), bool)
    for name, ids in d.iloc[r].reset_index(drop=True).groupby("map").indices.items():
        tri = np.fromfile(Path.home() / f".awpy/tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a = np.flatnonzero(np.isin(u, ids))
        h = u[a]
        for k, p in enumerate(poses):
            frame = future if k == 4 else now
            eye = p.copy()
            eye[:, :, 2] += 64 - 18 * frame[:, :, 11]
            body = p.copy()
            body[:, :, 2] += 45 - 14 * frame[:, :, 11]
            src = eye[h, s[a]]
            if k == 5:
                src = src + step[h, s[a]]
            elif k == 6:
                eye += step
                body += step
            wall[a, k] = clear(scene, src, eye[h, v[a]]) | clear(scene, src, body[h, v[a]])
        del mesh, scene, tri
    return wall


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
    future = read(d, t, 3)
    projected = project(d, r, old, now, future, u, s, v)
    np.testing.assert_array_equal(projected[:, 0], wall[:, 2])
    base = designs["context"]
    designs = {"context": base}
    diagnostics = []
    valid = keep[u] & (future[u, s, 5] > 0) & (future[u, v, 5] > 0) & ~wall[:, 2] & (t["remaining"][u] >= 32)
    for k, name in enumerate(["forward", "back", "peer"], 1):
        z = projected[:, k]
        opened = z & ~wall[:, 2]
        aimed = z * ready * data["full"][:, -2]
        allies = np.bincount(10 * u + v, aimed, minlength=n * 10)[10 * u + v] - aimed
        local = np.c_[z, opened, aimed]
        designs[name] = np.c_[base, local, local[rev]]
        designs[name + "_support"] = np.c_[designs[name], allies, allies[rev]]
        truth = projected[:, 4] & valid
        diagnostics.append(
            dict(
                model=name,
                blocked=valid.sum(),
                actual=truth.sum(),
                calls=(opened & valid).sum(),
                hits=(truth & opened).sum(),
                first_open=(first & opened & keep[u]).sum(),
                first_blocked=(first & ~wall[:, 2] & keep[u]).sum(),
            )
        )
    print(diagnostics, flush=True)
    designs = {k: designs[k] for k in ("context", "forward", "peer", "forward_support")}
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
        forecasts = {name: race(a, first, u, w, fold) for name, a in designs.items()}

        def combine(timing, identity, direction, forecasts=forecasts):
            h = forecasts[timing]
            i = forecasts[identity]
            a = forecasts[direction]
            # Factor P(first directed kill) into event mass, pair share, then direction.
            z = group(h)[u] * (i + i[rev]) / group(i)[u] * a / (a + a[rev])
            np.testing.assert_allclose(group(z), group(h))
            return z

        for key, parts in {"mass": "fcc", "identity": "cfc", "order": "ccf", "encounter": "ffc"}.items():
            forecasts[key] = combine(*["forward" if k == "f" else "context" for k in parts])
        for name, p in forecasts.items():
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
        tests = [("forward", a) for a in ("context", "peer")] + [
            ("forward_support", a) for a in ("forward", "context", "peer")
        ]
        tests.extend([(k, "context") for k in ("mass", "identity", "order", "encounter")] + [("forward", "encounter")])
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
    pd.DataFrame(diagnostics).to_csv(OUT / "worldproject16_rays.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "worldproject16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldproject16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
