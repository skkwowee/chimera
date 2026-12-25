"""Integrate predicted first-kill timing into second-kill probability. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import continuation, paths
from worldmany16 import outcomes, race


def rollout(x, u, i, j, reply, first, second, early, w, fold, p, sign):
    n = w.shape[1]
    h = np.flatnonzero(first)
    target = early[h]
    b = fit(x[h], target, np.arange(len(h)), w[:, u[h]], True, pen=32)
    gate = expit((x * b[fold[u]]).sum(1))
    const = (w[:, u[h]] @ target) / w[:, u[h]].sum(1)
    take = first[i]
    keys, group = np.unique(i[take], return_inverse=True)
    a = np.c_[x[j[take]], early[i[take]]]
    co = np.vstack([fit(a, second[j[take]], group, w[k : k + 6, u[keys]], True, pen=32) for k in range(0, len(w), 6)])
    params = co[fold[u]]
    late = np.exp((x * params[:, :-1]).sum(1))[j]
    factor = np.exp(params[:, -1])
    den = np.bincount(i, late, minlength=len(u))

    def mass(val):
        return np.bincount(u, val, minlength=n)

    steps = {}
    scores = {}
    for name, q in [("clock", gate), ("flat", const[fold[u]]), ("reverse", 1 - gate)]:
        stop0 = p * (1 - q) / (1 + den)
        stop1 = p * q / (1 + den * factor)
        joint = (stop0 + stop1 * factor)[i] * late
        marginal = np.bincount(j, joint, minlength=len(p))
        dist = np.zeros((n, 5))
        dist[:, 2] = 1 - mass(p)
        np.add.at(dist, (u, 2 + sign.astype(int)), stop0 + stop1)
        np.add.at(dist, (u[i], 2 + (sign[i] + sign[j]).astype(int)), joint)
        np.testing.assert_allclose(dist.sum(1), 1)
        np.testing.assert_allclose(dist @ np.arange(-2, 3), mass((p + marginal) * sign), atol=1e-10)
        steps[name] = (marginal, dist, np.bincount(u[i], joint * reply, minlength=n))
        scores[name] = np.c_[mass(first * (q - early) ** 2), (mass(p * q) - mass(first * early)) ** 2]
    return steps, scores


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
    early = dt <= 64
    for a in [early, ~early]:
        select = keep & (total(firstobs * a) > 0)
        print("early/late first,second", select.sum(), total(second)[select].sum(), flush=True)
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

        first = race(x, label[:, 0], u, w, fold)
        raw2, beta2 = price(total((firstobs | second) * sign))
        steps, scores = rollout(x, u, i, j, role[:, 1], firstobs, second, early, w, fold, first, sign)
        steps["mask"] = continuation(x, u, i, j, role[:, :0], firstobs, second, w, fold, first, sign, role[:, 1])
        models = {k: first + val[0] for k, val in steps.items()}
        losses = {}
        winners = {}
        for name, p in models.items():
            risk = total(p * attack)
            assert victim(p).max() <= 1 + 1e-9
            err = p - hit
            loss = (risk - trade) ** 2
            losses[name] = np.c_[
                loss, loss + total(attack * err**2), ((victim(err)) ** 2).sum(1), (net[:, 0] - total(p * sign)) ** 2
            ]
            pred = (steps[name][1] * expit(raw2[:, None] + beta2[:, None] * np.arange(-2, 3))).sum(1)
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
        tests = [("clock", k) for k in ["flat", "reverse", "mask"]]
        compare(
            rows,
            meta,
            g,
            use & (total(firstobs) > 0),
            128,
            "given_first",
            split,
            {k: a[:, :1] for k, a in scores.items()},
            tests[:2],
            ["conditional"],
        )
        direct = race(x, firstobs & early, u, w, fold)
        earlyloss = {k: a[:, 1:] for k, a in scores.items()}
        earlyloss["direct"] = ((total(direct) - total(firstobs * early)) ** 2)[:, None]
        compare(rows, meta, g, use, 64, "all", split, earlyloss, tests[:2] + [("clock", "direct")], ["early"])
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
            compare(rows, meta, g, mask, 128, name, split, timing, tests, ["second", "reply", "second_pair"])
            compare(rows, meta, g, mask, 128, name, split, winners, tests, ["win"])
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldclockgate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldclockgate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
