"""Integrate predicted responder timing into lethal trade probabilities. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldanswer16 import main as run
from worldbroad16 import OUT, compare, fit


def main():
    rows = []
    calls = []

    def study(
        u,
        v,
        i,
        j,
        first,
        second,
        dt,
        reply,
        truth,
        train,
        ids,
        grp,
        designs,
        kill_tick,
        answer_tick,
        ties,
        sets,
        lookup,
    ):
        n = len(ties)
        left, right = i[reply], j[reply]
        r = u[left]

        def group(z):
            return np.bincount(left, z, minlength=len(u))

        def total(z):
            return np.bincount(u, z, minlength=n)

        def aggregate(z):
            return np.bincount(i, z, minlength=len(u))

        lethal = first[left] & second[right]
        outcome = total(group(lethal))
        lead = total(group(lethal * (dt[right] - 16))) / 64
        fast = answer_tick - kill_tick <= 32

        def score(split, meta, g, use, w, fold, p, rate, after, y, winner, forecast, extra):
            test = use & ~ties
            assert not (test & (outcome > 0) & (answer_tick > 128)).any()
            base = rate[reply] / (1 + aggregate(rate)[left])
            frac = rate[reply] / group(rate[reply])[left]
            losses = {}
            identities = {}

            def evaluate(name, pr):
                share = pr / group(pr)[left]
                identities[name] = total(group((share - lethal) ** 2 * first[left]))[:, None]
                remain = 1 - group(pr)
                stop = p * remain / (1 + aggregate(rate * (~reply)))
                joint = stop[i] * rate
                joint[reply] = p[left] * pr
                q = np.zeros((n, len(sets)))
                q[:, 0] = 1 - total(p)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                assert q.min() > -1e-8
                np.testing.assert_allclose(q.sum(1), 1)
                win = forecast(extra, prob=q)
                if name == "base" or name.endswith("_fixed"):
                    np.testing.assert_allclose(win, winner)
                risk = total(group(joint[reply]))
                pred = np.bincount(j, joint, minlength=len(u))
                losses[name] = np.c_[
                    (risk - outcome) ** 2,
                    total(group((joint[reply] - lethal) ** 2)) + (risk - outcome) ** 2,
                    total((pred - second) ** 2) + total(pred - second) ** 2,
                    (win - y) ** 2,
                ]
                for threshold in [0.05, 0.1, 0.2]:
                    flag = test & (risk >= threshold)
                    hit = flag & (outcome > 0)
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=threshold,
                            reads=test.sum(),
                            events=outcome[test].sum(),
                            same=(test[r] & truth & lethal).sum(),
                            fast=(test & fast & (answer_tick <= 128)).sum(),
                            fast_trade=(test & fast & (outcome > 0)).sum(),
                            calls=flag.sum(),
                            expected=risk[flag].sum(),
                            hits=hit.sum(),
                            errors=(flag & ~hit).sum(),
                            median_s=np.median(lead[hit]) if hit.any() else np.nan,
                            half_s=(hit & (lead >= 0.5)).sum(),
                        )
                    )

            evaluate("base", base)
            for key, x in designs.items():

                def choice(label, x=x):
                    co = fit(x[train], label[train], grp, w[:, u[ids]], True, pen=32)
                    raw = np.exp((x * co[fold[r]]).sum(1))
                    return raw / (1 + group(raw)[left])

                def binary(label, mask, features=x):
                    co = fit(features[mask], label[mask], np.arange(mask.sum()), w[:, r[mask]], True, pen=32)
                    return expit((features * co[fold[r]]).sum(1))

                z = choice(truth)
                direct = choice(lethal)
                conv = outcome[r] > 0
                speed = binary(fast[r], truth)
                a = np.c_[x, np.where(fast[r], 1.0, -1.0)]
                b = fit(a[truth], conv[truth], np.arange(truth.sum()), w[:, r[truth]], True, pen=32)
                raw = (x * b[fold[r], :-1]).sum(1)
                shift = b[fold[r], -1]
                timed = speed * expit(raw + shift) + (1 - speed) * expit(raw - shift)
                evaluate(key + "_direct", direct)
                # Preserve the baseline trade probability and change only the shooter.
                for suffix, value in [("_answer_fixed", z), ("_convert_fixed", z * timed), ("_direct_fixed", direct)]:
                    evaluate(key + suffix, group(base)[left] * value / group(value)[left])
                evaluate(key + "_plain", frac * group(z * binary(conv, truth))[left])
                evaluate(key + "_timed", frac * group(z * timed)[left])
            tests = [
                ("match_timed", k)
                for k in ["base", "match_direct", "match_plain", "peer_timed", "distance_timed", "alone_timed"]
            ] + [("match_direct", "base"), ("alone_timed", "base"), ("alone_timed", "alone_direct")]
            tests += [
                ("match_answer_fixed", k)
                for k in [
                    "base",
                    "peer_answer_fixed",
                    "distance_answer_fixed",
                    "match_convert_fixed",
                    "match_direct_fixed",
                    "alone_answer_fixed",
                ]
            ]
            compare(
                rows,
                meta,
                g,
                test & (outcome > 0) & (total(group(np.ones(len(left))) * first) > 1),
                16,
                "given_trade",
                split,
                identities,
                tests[-6:],
                ["shooter"],
            )
            compare(rows, meta, g, test, 16, "trade", split, losses, tests, ["reply", "path", "second", "winner"])
            print(split, flush=True)

        return score

    run(study)
    pd.DataFrame(rows).to_csv(OUT / "worldcash16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldcash16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
