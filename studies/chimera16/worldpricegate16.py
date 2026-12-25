"""Separate second-kill probability and side contributions. Development only. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import paths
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
    edge = designs["context"]

    def pool(side):
        sel = sign == side
        count = np.bincount(u[sel])
        mean = np.zeros((n, edge.shape[1] - 1))
        peak = np.full_like(mean, -np.inf)
        np.add.at(mean, u[sel], edge[sel, 1:])
        np.maximum.at(peak, u[sel], edge[sel, 1:])
        return np.c_[mean / count[:, None], peak]

    pooled = np.c_[ctx, pool(1), pool(-1)]
    assert np.isfinite(pooled).all()
    linked = first[i] & second[j]
    parts = {
        "repeat": role[:, 0],
        "trade": role[:, 1],
        "other_same": role[:, 2] & ~role[:, 0],
        "other_opposite": ~role[:, 2] & ~role[:, 1],
    }
    assert (sum(parts.values()) == 1).all()
    print({k: int((linked & v0 & keep[u[i]]).sum()) for k, v0 in parts.items()}, flush=True)
    one = group(first * sign)
    two = one + group(second * sign)
    train = first[i]
    h, grp = np.unique(i[train], return_inverse=True)
    rows = []
    ref = pd.read_csv(OUT / "worldresponsegate16.csv")
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        p = race(edge, first, u, w, fold)
        coef = np.vstack(
            [fit(edge[j[train]], second[j[train]], grp, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)]
        )
        rate = np.exp((edge * coef[fold[u]]).sum(1))[j]
        stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
        joint = stop[i] * rate

        def mass(a, p=p):
            return np.bincount(i, a, minlength=len(p))

        cont = mass(joint * role[:, 2])
        event = mass(joint)
        np.testing.assert_allclose(stop + event, p)
        share = (w @ (abs(two) == 2)) / (w @ group(second))
        null = 1 - group(p)

        def dist(a, b, p=p, null=null):
            z = np.column_stack(
                [
                    group(b * (sign < 0)),
                    group((p - a) * (sign < 0)),
                    null + group(a - b),
                    group((p - a) * (sign > 0)),
                    group(b * (sign > 0)),
                ]
            )
            assert z.min() > -1e-8
            np.testing.assert_allclose(z.sum(1), 1)
            return z

        zero = np.zeros_like(p)
        pathscores = dict(
            mask=dist(event, cont),
            flat=dist(event, event * 0.5),
            prior=dist(event, event * share[fold[u]]),
            stop=dist(zero, zero),
        )
        for k, part in parts.items():
            prob = mass(joint * part)
            pathscores[k] = dist(event - prob, cont - mass(joint * part * role[:, 2]))

        def value(base, ytrain, w=w, fold=fold):
            a = np.c_[base, ytrain]
            b = np.vstack([fit(a, y * 0.998 + 0.001, ix, w[k : k + 6], True, pen=30) for k in range(0, len(w), 6)])[
                fold
            ]
            return expit((base * b[:, :-1]).sum(1)[:, None] + b[:, [-1]] * np.arange(-2, 3))

        val = value(ctx, two)
        pred = {k: (val * z).sum(1) for k, z in pathscores.items()}
        pred["first"] = (value(ctx, one) * pathscores["stop"]).sum(1)
        pred["direct"] = value(ctx, np.zeros(n))[:, 2]
        pred["pool"] = value(pooled, np.zeros(n))[:, 2]
        pred["pool_mask"] = (value(pooled, two) * pathscores["mask"]).sum(1)
        # Give role-specific winner effects a common net-count baseline.
        # Column order follows parts. Signed role flags point toward the first killer's side.
        obs = np.column_stack([group(mass(linked & part)) for part in parts.values()])
        np.testing.assert_array_equal(obs.sum(1), group(second))
        buckets = np.column_stack([mass(joint * part) for part in parts.values()])
        np.testing.assert_allclose(buckets.sum(1), event)
        adjusted = buckets.copy()
        for k, l in [(0, 2), (1, 3)]:
            fraction = (w @ obs[:, k]) / (w @ (obs[:, k] + obs[:, l]))
            total = buckets[:, k] + buckets[:, l]
            adjusted[:, k] = total * fraction[fold[u]]
            adjusted[:, l] = total - adjusted[:, k]
        coef = fit(np.c_[ctx, two, one[:, None] * obs], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        raw = (ctx * coef[:, : ctx.shape[1]]).sum(1)
        beta = coef[:, ctx.shape[1]]
        change = coef[:, -4:] + beta[:, None] * np.array([2, 0, 2, 0])
        for label, mix in [("role", buckets), ("role_prior", adjusted)]:
            estimate = null * expit(raw) + group(stop * expit(raw[u] + beta[u] * sign))
            estimate += group((mix * expit(raw[u, None] + sign[:, None] * change[u])).sum(1))
            assert ((estimate >= 0) & (estimate <= 1)).all()
            pred[label] = estimate
        losses = {k: ((q - y) ** 2)[:, None] for k, q in pred.items()}
        tests = [("mask", k) for k in pred if k not in ["mask", "pool_mask"]] + [
            ("pool_mask", "pool"),
            ("flat", "stop"),
            ("stop", "first"),
            ("role", "role_prior"),
        ]
        compare(rows, meta, g, use, 16, "all", split, losses, tests, ["win"])
        net = {k: ((z @ np.arange(-2, 3) - group(sign * (dt <= 128))) ** 2)[:, None] for k, z in pathscores.items()}
        compare(rows, meta, g, use, 16, "all", split, net, [("mask", k) for k in net if k != "mask"], ["gun_net"])
        before = ref.query("split==@split and design=='mask_vs_first' and endpoint=='win'")
        actual = pd.DataFrame(rows).query("split==@split and design=='mask_vs_first' and endpoint=='win'")
        np.testing.assert_allclose(actual[["one", "two"]], before[["one", "two"]], atol=1e-8)
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldpricegate16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
