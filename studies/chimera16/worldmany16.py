"""All two-second gun deaths by victim and attacker. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel


def outcomes(d, r, t, u, s, v):
    n = len(r)
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    ticks = np.full((n, 10, 10), 999)
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, stamp, a, b, gun, kind, _ = log[lo:hi].T
        dt = stamp - t["tick"][h]
        ok = (dt > 0) & (dt <= 128) & (kind == 1) & (a >= 0) & (b >= 0) & (gun == 1) & (a // 5 != b // 5)
        assert len(np.unique(b[ok])) == ok.sum()
        ticks[h, a[ok], b[ok]] = dt[ok]
    assert (ticks < 999).sum() == (ticks[u, s, v] < 999).sum()
    return ticks[u, s, v]


def race(x, y, h, w, fold):
    keys, idx = np.unique(h, return_inverse=True)
    order = idx.argsort(kind="stable")
    group = idx[order]
    p = np.zeros(len(h))
    for start in range(0, len(w), 6):
        co = fit(x[order], y[order], group, w[start : start + 6], True, pen=32)
        for i, b in enumerate(co, start):
            a = fold[idx] == i
            z = np.exp(x[a] @ b)
            p[a] = z / (1 + np.bincount(idx[a], z, minlength=len(keys))[idx[a]])
    assert np.isfinite(p).all()
    return p


def main():
    d, meta, r, g, u, s, v, _, keep, nine, simple, x, _, ctx, net, label, _, opener = panel()
    t = core()
    n = len(r)
    ix = np.arange(n)
    dt = outcomes(d, r, t, u, s, v)
    hit = dt <= 128
    assert not (label[:, 0] & ~hit).any()
    attack = v == opener[u]
    sign = np.where(s < 5, 1.0, -1.0)

    def total(p):
        return np.bincount(u, p, minlength=n)

    def victim(p):
        return np.bincount(u * 10 + v, p, minlength=n * 10).reshape(n, 10)

    trade = total(hit * attack)
    lead = total(hit * attack * dt)
    y = d.win.to_numpy()[r]
    live = t["x"][:, -1, :, 5] > 0
    lookup = np.full((n, 10, 10), -1)
    lookup[u, s, v] = np.arange(len(u))
    peer = lookup[u, rotate(live)[u, s], v]
    np.testing.assert_array_equal(np.sort(peer), np.arange(len(u)))
    target = 10 * u + v
    obs = np.unique(target) // 10
    assert np.array_equal(np.unique(u[attack]), ix)
    print(
        "deaths trades first multi",
        hit[keep[u]].sum(),
        trade[keep].sum(),
        total(label[:, 0] * attack)[keep].sum(),
        (total(hit)[keep] > 1).sum(),
        flush=True,
    )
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

        def price(a, w=w, fold=fold):
            base = np.c_[ctx, a]
            b = fit(base, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            return (ctx * b[:, :-1]).sum(1), b[:, -1]

        raw, beta = price(total(hit * sign))
        raw1, beta1 = price(total(label[:, 0] * sign))
        direct = expit((fit(ctx, y * 0.998 + 0.001, ix, w, True, pen=30)[fold] * ctx).sum(1))
        first = race(x, label[:, 0], u, w, fold)
        per = w[:, obs] / np.bincount(obs)[obs]
        many = race(x, hit, target, per, fold[obs])
        static = race(simple, hit, target, per, fold[obs])
        models = dict(first=first, many=many, static=static, wrong=many[peer], blend=(first + many) * 0.5)
        losses = {}
        probs = {}
        winners = {"direct": ((direct - y) ** 2)[:, None]}
        for name, p in models.items():
            risk = total(p * attack)
            err = p - hit
            loss = (risk - trade) ** 2
            losses[name] = np.c_[
                loss, loss + total(attack * err**2), ((victim(err)) ** 2).sum(1), (net[:, 0] - total(p * sign)) ** 2
            ]
            if name == "blend":
                pred = 0.5 * (probs["first"] + probs["many"])
            elif name == "first":
                mass = total(p)
                diff = total(p * sign)
                pred = (
                    (1 - mass) * expit(raw1)
                    + 0.5 * (mass + diff) * expit(raw1 + beta1)
                    + 0.5 * (mass - diff) * expit(raw1 - beta1)
                )
            else:
                # Approximate the joint death distribution by independent victim outcomes.
                dist = np.zeros((n, 11))
                dist[:, 5] = 1
                for j, q in enumerate(victim(p).T):
                    dist = dist * (1 - q[:, None]) + np.roll(dist, 1 if j >= 5 else -1, axis=1) * q[:, None]
                np.testing.assert_allclose(dist.sum(1), 1)
                pred = (dist * expit(raw[:, None] + beta[:, None] * np.arange(-5, 6))).sum(1)
            probs[name] = pred
            winners[name] = ((pred - y) ** 2)[:, None]
            for threshold in [0, 0.25, 0.5]:
                a = use & (risk >= threshold)
                ok = a & (trade > 0)
                top = np.zeros(n)
                np.maximum.at(top, u, p * attack)
                correct = total((p == top[u]) * attack * hit)
                alerts.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        events=trade[use].sum(),
                        alerts=a.sum(),
                        expected=risk[a].sum(),
                        true=ok.sum(),
                        false=(a & ~ok).sum(),
                        named=correct[a].sum(),
                        median_s=np.median(lead[ok]) / 64 if ok.any() else np.nan,
                    )
                )
        tests = [("many", k) for k in ["first", "static", "wrong"]]
        tests.extend([("blend", "first"), ("blend", "many")])
        for name, mask in [("all", use), ("nine", use & nine)]:
            compare(rows, meta, g, mask, 128, name, split, losses, tests, ["trade", "identity", "deaths", "net"])
            compare(
                rows,
                meta,
                g,
                mask,
                128,
                name,
                split,
                winners,
                tests[:2] + tests[-2:] + [("many", "direct"), ("first", "direct")],
                ["win"],
            )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldmany16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldmany16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
