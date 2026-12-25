"""Projected openings at either stage of a two-kill race. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldmany16 import race
from worldproject16 import project
from worldrotategate16 import main as run


def main():
    rows = []
    alerts = []
    warnings = []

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
            values = {}
            # The direct fit sees only the fixed site state and the current context.
            direct = forecast(extra[:, :, 3:8])
            values["direct"] = ((direct - y) ** 2)[:, None]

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
                values[name] = ((win - y) ** 2)[:, None]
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
                    # Learn duration conditional on the first edge, then integrate over its two bins.
                    early = dt <= 48
                    obs = np.flatnonzero(first)
                    wf = w[:, u[obs]]
                    co1 = fit(x[obs], early[obs], np.arange(len(obs)), wf, True, pen=32)
                    short = expit((x * co1[fold[u]]).sum(1))
                    prior = (wf @ early[obs]) / wf.sum(1)
                    clocks = {"clock": short, "prior": prior[fold[u]], "reversed": 1 - short}
                    clock_scores = {k: total(first * (v0 - early) ** 2)[:, None] for k, v0 in clocks.items()}
                    compare(
                        rows,
                        meta,
                        g,
                        use & (total(first) > 0),
                        16,
                        "observed_first",
                        split,
                        clock_scores,
                        [("clock", "prior"), ("clock", "reversed")],
                        ["early"],
                    )
                    # Unconditional early event, with and without identifying the pair.
                    timed = {}
                    for name, pr in {**clocks, "direct": None}.items():
                        q = race(x, first & early, u, w, fold) if pr is None else a * pr
                        target_early = first & early
                        actual = total(target_early)
                        risk = total(q)
                        timed[name] = np.c_[(risk - actual) ** 2, total((q - target_early) ** 2) + (risk - actual) ** 2]
                        for cutoff in [0.35, 0.5, 0.65]:
                            flag = use & (risk >= cutoff)
                            ok = flag & (actual > 0)
                            lead_time = total(dt * target_early) - 16
                            warnings.append(
                                dict(
                                    split=split,
                                    model=name,
                                    threshold=cutoff,
                                    reads=use.sum(),
                                    events=actual[use].sum(),
                                    calls=flag.sum(),
                                    expected=risk[flag].sum(),
                                    hits=ok.sum(),
                                    errors=(flag & ~ok).sum(),
                                    median_s=np.median(lead_time[ok]) / 64 if ok.any() else np.nan,
                                    quarter_s=(ok & (lead_time >= 16)).sum(),
                                )
                            )
                    compare(
                        rows,
                        meta,
                        g,
                        use,
                        16,
                        "forecast",
                        split,
                        timed,
                        [("clock", "prior"), ("clock", "reversed"), ("clock", "direct")],
                        ["early", "early_pair"],
                    )
                    # Center the early indicator so regularization is symmetric.
                    z = np.c_[x[j[train]], early[i[train]] * 2.0 - 1.0]
                    co2 = np.vstack(
                        [fit(z, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
                    )
                    raw2 = (x * co2[fold[u], :-1]).sum(1)[j]
                    delta = co2[fold[u[i]], -1]
                    rates = [np.exp(raw2 + delta), np.exp(raw2 - delta)]
                    scale = [1 / (1 + np.bincount(i, rr, minlength=len(a))) for rr in rates]
                    for name, pr in clocks.items():
                        stop0 = pr * scale[0]
                        stop1 = (1 - pr) * scale[1]
                        # Convert the mixture back to continuation odds relative to stopping.
                        mix = (stop0[i] * rates[0] + stop1[i] * rates[1]) / (stop0 + stop1)[i]
                        np.testing.assert_allclose(1 / (1 + np.bincount(i, mix, minlength=len(a))), stop0 + stop1)
                        evaluate(name, a, mix)
                evaluate(key, a, b)
            tests = [("forward", k) for k in ["base", "peer", "first", "second"]] + [
                ("first", "base"),
                ("second", "base"),
                ("base", "one"),
                ("forward", "one_forward"),
                ("role", "forward"),
                ("role", "base"),
            ]
            tests.extend([("clock", k) for k in ["forward", "prior", "reversed", "base"]])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "heads",
                split,
                values,
                [(k, "direct") for k in ["clock", "base", "forward"]],
                ["win"],
            )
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
    pd.DataFrame(warnings).to_csv(OUT / "worldprojectchain16_timing.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldprojectchain16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldprojectchain16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
