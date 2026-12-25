"""All-player aim updates at +16 ticks, development survivor windows only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldmany16 import outcomes, race
from worldticks16 import OFF, ROOT


def read(d, t, k):
    r = t["r"]
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    now = np.zeros((len(r), 10, 15), "f")
    for name in np.unique(names):
        ids = np.flatnonzero(names == name)
        with np.load(ROOT / (name.replace("/", "_") + ".npz")) as f:
            np.testing.assert_array_equal(f["r"], r[ids])
            np.testing.assert_array_equal(f["times"][:, k], t["tick"][ids] + OFF[k])
            now[ids] = f["x"][:, k]
    return now


def features(old, now, u, s, v, rev, x):
    live = old[:, :, 5] > 0
    peer = rotate(live)
    ix = np.arange(len(now))[:, None]
    pos = now[:, :, :3].copy()
    pos[:, :, 2] += 45 - 14 * now[:, :, 11]
    gap = pos[u, v] - pos[u, s]
    gap[:, 2] -= 19 - 4 * now[u, s, 11]
    dist = np.linalg.norm(gap, axis=1).clip(1)
    delta = now[:, :, 3:5] - old[:, :, 3:5]

    def aim(ang):
        yaw, pitch = np.deg2rad(ang[u, s]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        angle = np.rad2deg(np.arccos(((view * gap).sum(1) / dist).clip(-1, 1)))
        return np.c_[angle / 100, np.exp(-angle / 15), np.exp(-angle / 3)]

    def both(z):
        return np.c_[z, z[rev]]

    diff = now[:, :, :3] - old[:, :, :3]
    status = np.c_[
        now[u, s, 5] / 100,
        now[u, s, 6] / 100,
        now[u, s, 8] > 0,
        now[u, s, 9],
        now[u, s, 11],
        np.clip(now[u, s, 14], 0, 1),
    ]
    base = np.c_[x, both(status)]
    frozen = aim(old[:, :, 3:5])
    move = np.c_[
        base,
        np.exp(-dist / 650),
        both(np.c_[np.linalg.norm(diff[u, s], axis=1) / 60, (diff[u, s] * gap).sum(1) / dist / 60, frozen]),
    ]
    actual = aim(now[:, :, 3:5])
    wrong = aim(old[:, :, 3:5] + delta[ix, peer])
    return dict(
        base=base,
        move=move,
        turn=np.c_[move, both(actual)],
        wrong=np.c_[move, both(wrong)],
        shooter=np.c_[move, actual],
        target=np.c_[move, actual[rev]],
    )


def main():
    d, meta, r, g, u, s, v, rev, keep, _, _, x, _, ctx, _, _, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    old = t["x"][:, -1]
    now = read(d, t, 2)
    keep &= ((old[:, :, 5] > 0) == (now[:, :, 5] > 0)).all(1) & ~now[:, :, 13].any(1)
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
    designs = features(old, now, u, s, v, rev, x)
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
        tests = [("turn", k) for k in designs if k != "turn"] + [("move", "base")]
        compare(rows, meta, g, use, 16, "all", split, losses, tests, ["pair", "direction", "trade", "win"])
    pd.DataFrame(rows).to_csv(OUT / "worldturngate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldturngate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
