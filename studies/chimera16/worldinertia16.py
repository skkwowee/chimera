"""Incremental aim over angular extrapolation and observed gun damage. Development only."""

import numpy as np
import pandas as pd
from deltarole16 import OFF
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldmany16 import outcomes, race
from worldturngate16 import features, read


def hits(d, r, t, u, s, v):
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    z = np.zeros((len(r), 10, 10))
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, a, b, gun, kind, dmg = log[lo:hi].T
        dt = stamp - t["tick"][h]
        ok = (dt > 0) & (dt <= 16) & (kind == 0) & (a >= 0) & (b >= 0) & (gun == 1) & (a // 5 != b // 5) & (dmg > 0)
        np.add.at(z[h], (a[ok], b[ok]), dmg[ok])
    return z[u, s, v]


def angles(old, now, mid, prior, u, s, v, rev, x, hurt):
    base = features(old, now, u, s, v, rev, x)

    def aim(ang):
        pose = now.copy()
        pose[:, :, 3:5] = ang
        return features(old, pose, u, s, v, rev, x)["shooter"][:, -3:]

    def delta(a, b):
        return (a - b + 180) % 360 - 180

    def clip(a):
        a[:, :, 1] = a[:, :, 1].clip(-89, 89)
        return a

    origin = old[:, :, 3:5]
    half = mid[:, :, 3:5]
    end = now[:, :, 3:5]
    prior_proj = aim(clip(origin + 2 * delta(origin, prior[:, :, 3:5])))
    inertia = clip(half + delta(half, origin))
    residual = delta(end, inertia)
    peer = rotate(old[:, :, 5] > 0)
    wrong = aim(clip(inertia + residual[np.arange(len(old))[:, None], peer]))
    trajectory = np.c_[base["move"], prior_proj, aim(half), aim(inertia)]
    latest = base["shooter"][:, -3:]
    gun = np.c_[hurt > 0, hurt / 100, hurt[rev] > 0, hurt[rev] / 100]
    return dict(
        inertia=trajectory,
        update=np.c_[trajectory, latest],
        damage=np.c_[trajectory, gun],
        full=np.c_[trajectory, gun, latest],
        wrong=np.c_[trajectory, gun, wrong],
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
    designs = angles(old, now, mid, prior, u, s, v, rev, x, hurt)
    quiet = group(hurt) == 0
    print("quiet", sum(keep & quiet))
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
        tests = [("full", k) for k in ["inertia", "damage", "update", "wrong"]] + [("update", "inertia")]
        for scope, mask in [("all", use), ("quiet", use & quiet), ("hit", use & ~quiet)]:
            compare(rows, meta, g, mask, 16, scope, split, losses, tests, ["pair", "direction", "trade", "win"])
    pd.DataFrame(rows).to_csv(OUT / "worldinertia16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldinertia16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
