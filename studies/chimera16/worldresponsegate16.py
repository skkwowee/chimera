"""Ordered replies after a quarter-second update. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import continuation, paths
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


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
    _, wall, _, ready = rays(d, r, t, old, mid, now, u, s, v)

    def add(z, visible):
        return np.c_[z, visible[:, 1:], visible[rev, 2], ready, visible[:, 2] * ready]

    dry = add(data["full"], wall)
    cue, avail = signals(d, t, r)
    keep &= avail
    designs = support(old, now, u, s, v, rev, wall, ready, cue, data["full"][:, -2], dry)
    i, j, role, second = paths(u, s, v, dt, first)
    reply = role[:, 1]
    answered = group(np.bincount(i, first[i] * second[j] * reply, minlength=len(u)))
    # Which surviving player could return fire on the hypothetical shooter?
    same = role[:, 0]
    align = data["full"][:, -2]
    access = wall[:, 2] * ready
    radius = np.linalg.norm(now[u[i], v[i], :3] - now[u[j], s[j], :3], axis=1)
    close = np.exp(-radius / 500)
    rel = np.c_[role, reply * close, reply * access[j], reply * align[j], same * align[j], same * access[j]]
    print("second, replies", group(second)[keep].sum(), answered[keep].sum(), flush=True)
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
        p = race(designs["context"], first, u, w, fold)
        z = fit(np.c_[ctx, group((first | second) * sign)], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        value = expit((ctx * z[:, :-1]).sum(1)[:, None] + z[:, [-1]] * np.arange(-2, 3))
        for name, extra in [("first", None), ("mask", role[:, :0]), ("roles", role), ("response", rel)]:
            if extra is None:
                q = np.zeros_like(p)
                rr = np.zeros(n)
                mass = group(p)
                diff = group(p * sign)
                pred = (
                    (1 - mass) * expit(raw)
                    + 0.5 * (mass + diff) * expit(raw + b[:, -1])
                    + 0.5 * (mass - diff) * expit(raw - b[:, -1])
                )
            else:
                q, dist, rr = continuation(designs["context"], u, i, j, extra, first, second, w, fold, p, sign, reply)
                pred = (dist * value).sum(1)
            risk = group((p + q) * attack)
            err = p + q - (dt <= 128)
            loss2 = group((q - second) ** 2) + group(q - second) ** 2
            victim = np.bincount(u * 10 + v, err, minlength=10 * n).reshape(n, 10)
            assert risk.max() <= 1 + 1e-8
            losses[name] = np.c_[
                loss2,
                (answered - rr) ** 2,
                (victim**2).sum(1),
                group(err * sign) ** 2,
                (risk - trade) ** 2,
                (pred - y) ** 2,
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
        tests = [("response", k) for k in ["first", "mask", "roles"]] + [("mask", "first")]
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
            ["second_pair", "reply", "victim", "gun_net", "trade", "win"],
        )
    pd.DataFrame(rows).to_csv(OUT / "worldresponsegate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldresponsegate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
