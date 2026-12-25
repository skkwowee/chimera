"""Projected openings at either stage of a two-kill race. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, fit
from worldmany16 import race
from worldproject16 import project
from worldrotategate16 import main as run


def main():
    rows = []
    alerts = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        # Reuse current pose in the optional future diagnostic slot. No future poses read.
        rays = project(d, r, old, now, now, u, s, v)
        np.testing.assert_array_equal(rays[:, 0], wall[:, 2])
        designs = {}
        for name, k in [("forward", 1), ("peer", 3)]:
            z = rays[:, k]
            local = np.c_[z, z & ~wall[:, 2], z * ready * aim]
            designs[name] = np.c_[edge, local, local[rev]]
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)

        def total(z):
            return np.bincount(u, z, minlength=n)

        attack = v == opener[u]
        trade = total((dt <= 128) & attack)
        lead = total(dt * (dt <= 128) * attack)
        two = total(second)
        reply = s[i] == v[j]

        def mass(z):
            return np.bincount(u[i], z, minlength=n)

        traded = mass(first[i] & second[j] & reply)

        def score(split, meta, g, use, w, fold, p, rate, prob, target, by_path, goal, y, winner, forecast, extra):
            losses = {}

            def evaluate(name, a, b):
                stop = a / (1 + np.bincount(i, b, minlength=len(a)))
                joint = stop[i] * b
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                if name == "base":
                    np.testing.assert_allclose(q, prob)
                win = forecast(extra, prob=q)
                if name == "base":
                    np.testing.assert_allclose(win, winner)
                est = (by_path * q[:, :, None]).sum(1)
                deaths = q @ sets
                risk = deaths[np.arange(n), opener]
                np.testing.assert_allclose(risk, total(a * attack) + mass(joint * attack[j]), atol=1e-9)
                err = est - goal
                second_pred = np.bincount(j, joint, minlength=len(u))
                losses[name] = np.c_[
                    total((a - first) ** 2) + total(a - first) ** 2,
                    total((second_pred - second) ** 2) + total(second_pred - second) ** 2,
                    (mass(joint) - two) ** 2,
                    (mass(joint * reply) - traded) ** 2,
                    (risk - trade) ** 2,
                    ((deaths - sets[target]) ** 2).sum(1),
                    (win - y) ** 2,
                    (err**2).sum(1) + err.sum(1) ** 2,
                    err.sum(1) ** 2,
                ]
                for cutoff in [0.35, 0.5, 0.65]:
                    flag = use & (risk >= cutoff)
                    ok = flag & (trade > 0)
                    alerts.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            events=trade[use].sum(),
                            calls=flag.sum(),
                            expected=risk[flag].sum(),
                            hits=ok.sum(),
                            errors=(flag & ~ok).sum(),
                            median_s=np.median(lead[ok] - 16) / 64,
                            half_s=(ok & (lead >= 48)).sum(),
                        )
                    )
                print(split, name, flush=True)

            evaluate("base", p, rate)
            evaluate("one", p, np.zeros_like(rate))
            for key, x in designs.items():
                a = race(x, first, u, w, fold)
                coef = np.vstack(
                    [
                        fit(x[j[train]], second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32)
                        for l in range(0, len(w), 6)
                    ]
                )
                b = np.exp((x * coef[fold[u]]).sum(1))[j]
                if key == "forward":
                    evaluate("one_forward", a, np.zeros_like(rate))
                    evaluate("first", a, rate)
                    # Is the next shooter the same, avenging a teammate, or on the same side?
                    roles = np.c_[s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5]
                    z = np.c_[x[j[train]], roles[train]]
                    co = np.vstack(
                        [fit(z, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
                    )
                    raw = (x * co[fold[u], :-3]).sum(1)[j]
                    for k in range(3):
                        raw += roles[:, k] * co[fold[u[i]], k - 3]
                    evaluate("role", a, np.exp(raw))
                    evaluate("second", p, b)
                evaluate(key, a, b)
            tests = [("forward", k) for k in ["base", "peer", "first", "second"]] + [
                ("first", "base"),
                ("second", "base"),
                ("base", "one"),
                ("forward", "one_forward"),
                ("role", "forward"),
                ("role", "base"),
            ]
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
                ["pair", "second_pair", "two", "reply", "trade", "survival", "win", "plant_site", "plant"],
            )

        return score

    run(chain=chain)
    pd.DataFrame(rows).to_csv(OUT / "worldprojectchain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldprojectchain16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
