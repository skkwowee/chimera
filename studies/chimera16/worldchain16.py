"""Marginalize two successive directed gun kills over surviving actors. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldmany16 import outcomes, race


def paths(u, s, v, dt, first):
    # Enumerate possible second edges within a clock, excluding the dead player.
    count = np.bincount(u)
    left = np.repeat(np.arange(len(u)), count[u])
    sizes = count[u]
    right = (count.cumsum() - count)[u[left]] + np.arange(len(left)) - np.repeat(sizes.cumsum() - sizes, sizes)
    assert (u[left] == u[right]).all()
    valid = (s[right] != v[left]) & (v[right] != v[left])
    i, j = left[valid], right[valid]
    role = np.column_stack((s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5))
    candidate = np.where(~first, dt, 999)
    stamp = np.full(len(count), 999)
    np.minimum.at(stamp, u, candidate)
    second = (dt == stamp[u]) & (dt < 999) & ~first
    second &= (np.bincount(u, second) == 1)[u] & (np.bincount(u, first) == 1)[u]
    assert second.sum() == (first[i] & second[j]).sum()
    return i, j, role, second


def continuation(x, u, i, j, role, first, second, w, fold, p, sign, reply):
    train = first[i]
    h, group = np.unique(i[train], return_inverse=True)
    a = np.c_[x[j[train]], role[train]]
    coef = np.vstack([fit(a, second[j[train]], group, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)])
    rows = coef[fold[u]]
    edge = (x * rows[:, : x.shape[1]]).sum(1)
    logits = edge[j]
    for k, values in enumerate(role.T):
        logits += values * rows[i, x.shape[1] + k]
    z = np.exp(logits)
    stop = p / (1 + np.bincount(i, z, minlength=len(p)))
    joint = stop[i] * z
    marginal = np.bincount(j, joint, minlength=len(p))

    def mass(a):
        return np.bincount(u, a, minlength=w.shape[1])

    np.testing.assert_allclose(mass(stop + marginal), mass(p))
    dist = np.zeros((w.shape[1], 5))
    dist[:, 2] = 1 - mass(p)
    np.add.at(dist, (u, 2 + sign.astype(int)), stop)
    np.add.at(dist, (u[i], 2 + (sign[i] + sign[j]).astype(int)), joint)
    np.testing.assert_allclose(dist.sum(1), 1)
    np.testing.assert_allclose(dist @ np.arange(-2, 3), mass((p + marginal) * sign), atol=1e-10)
    return marginal, dist, np.bincount(u[i], joint * reply, minlength=w.shape[1])


def main():
    d, meta, r, g, u, s, v, _, keep, nine, _, x, _, ctx, net, label, _, opener = panel()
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
    firstobs = label[:, 0]
    i, j, role, second = paths(u, s, v, dt, firstobs)
    retaliated = total(np.bincount(i, firstobs[i] * second[j] * role[:, 1], minlength=len(u)))
    print("second, retaliation", second[keep[u]].sum(), retaliated[keep].sum(), flush=True)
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
        raw2, beta2 = price(total((firstobs | second) * sign))
        steps = {}
        for k, features in [("chain", role), ("mask", role[:, :0])]:
            steps[k] = continuation(x, u, i, j, features, firstobs, second, w, fold, first, sign, role[:, 1])
        models = dict(
            first=first,
            many=many,
            chain=first + steps["chain"][0],
            mask=first + steps["mask"][0],
            blend=(first + many) * 0.5,
        )
        losses = {}
        probs = {}
        winners = {"direct": ((direct - y) ** 2)[:, None]}
        for name, p in models.items():
            risk = total(p * attack)
            assert victim(p).max() <= 1 + 1e-9
            err = p - hit
            loss = (risk - trade) ** 2
            losses[name] = np.c_[
                loss, loss + total(attack * err**2), ((victim(err)) ** 2).sum(1), (net[:, 0] - total(p * sign)) ** 2
            ]
            if name in steps:
                pred = (steps[name][1] * expit(raw2[:, None] + beta2[:, None] * np.arange(-2, 3))).sum(1)
            elif name == "blend":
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
                for slot, q in enumerate(victim(p).T):
                    dist = dist * (1 - q[:, None]) + np.roll(dist, 1 if slot >= 5 else -1, axis=1) * q[:, None]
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
        tests = [("chain", k) for k in ["first", "mask", "many", "blend"]]
        for name, mask in [("all", use), ("nine", use & nine)]:
            compare(rows, meta, g, mask, 128, name, split, losses, tests, ["trade", "identity", "deaths", "net"])
            timing = {
                k: np.c_[
                    (total(q) - total(second)) ** 2,
                    (rr - retaliated) ** 2,
                    total((q - second) ** 2) + (total(q) - total(second)) ** 2,
                ]
                for k, (q, _, rr) in steps.items()
            }
            compare(
                rows, meta, g, mask, 128, name, split, timing, [("chain", "mask")], ["second", "reply", "second_pair"]
            )
            compare(rows, meta, g, mask, 128, name, split, winners, tests + [("chain", "direct")], ["win"])
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldchain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldchain16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
