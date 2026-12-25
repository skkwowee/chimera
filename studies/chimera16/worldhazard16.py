"""Forecast each shooter's first hit at least half a second ahead. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, fit
from worldpriority16 import main as run


def main(partition=None):
    rows = []
    calls = []

    def timing(u, s, v, hit, stamp, legal, designs, shot, access, projected, i, j, lookup):
        n = u.max() + 1
        key = u * 10 + s
        order = np.argsort(key, kind="stable")
        ids, start, grp = np.unique(key[order], return_index=True, return_inverse=True)
        h = ids // 10

        def total(z):
            return np.bincount(u, z, minlength=n)

        def obs(z):
            return np.bincount(key, z, minlength=n * 10).reshape(n, 10)

        def group(z):
            return obs(z)[u, s]

        early = hit & (stamp < 48)
        late = hit & (stamp >= 48)
        noearly = group(early) == 0
        fresh = ~shot & ~access

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            losses = {}
            wins = {"site": ((winner - y) ** 2)[:, None]}

            def train(x, label, mask=legal):
                weights = w[:, h] * mask[order[start]]
                coef = np.vstack(
                    [fit(x[order], label[order], grp, weights[k : k + 4], True, pen=32) for k in range(0, len(w), 4)]
                )
                rate0 = np.exp((x * coef[fold[u]]).sum(1))
                return rate0 / (1 + group(rate0))

            if partition is not None:
                return partition(
                    split,
                    meta,
                    g,
                    use,
                    w,
                    fold,
                    train,
                    u,
                    s,
                    v,
                    hit,
                    stamp,
                    legal,
                    designs,
                    shot,
                    access,
                    projected,
                    group,
                    noearly,
                )

            def evaluate(name, before, after):
                allhits = before + after
                assert allhits.min() >= 0 and group(allhits).max() < 1.000001

                def loss(err):
                    z = err * legal
                    return total(z**2) + (obs(z) ** 2).sum(1)

                losses[name] = np.c_[
                    loss(after - late),
                    loss(before - early),
                    loss(allhits - hit),
                    loss((after - late) * fresh),
                    loss((after - late) * (~access & projected)),
                ]
                a = group(p) * allhits / group(allhits)
                np.testing.assert_allclose(obs(p), obs(a), atol=1e-8)
                stop = a / (1 + np.bincount(i, rate, minlength=len(u)))
                joint = stop[i] * rate
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                wins[name] = ((forecast(extra, prob=q) - y) ** 2)[:, None]
                for tag, mask in [("all", np.ones(len(u), bool)), ("fresh", fresh)]:
                    risk = after * mask
                    peak = np.zeros(n)
                    np.maximum.at(peak, u, risk)
                    pick = np.full(n, len(u))
                    np.minimum.at(pick, u, np.where(risk == peak[u], np.arange(len(u)), len(u)))
                    for threshold in [0.05, 0.1, 0.2, 0.35]:
                        flag = use & (peak >= threshold)
                        chosen = pick[flag]
                        good = chosen[late[chosen]]
                        lead = (stamp[good] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                subset=tag,
                                threshold=threshold,
                                reads=use.sum(),
                                events=(use & (total(late & mask) > 0)).sum(),
                                calls=len(chosen),
                                hits=len(good),
                                errors=len(chosen) - len(good),
                                early=early[chosen].sum(),
                                expected=peak[flag].sum(),
                                median_s=np.median(lead) if len(good) else np.nan,
                                second_s=(lead >= 1).sum(),
                            )
                        )

            for name in ["rank", "static"]:
                x = designs[name]
                before = train(x, early)
                after = train(x, late, legal & noearly) * (1 - group(before))
                evaluate(name, before, after)
                if name == "rank":
                    direct = train(x, late)
                    # Independently fit late risk, use the conditional early share among non-late outcomes.
                    prior = train(x, early, legal & (group(late) == 0))
                    evaluate("reverse", prior * (1 - group(direct)), direct)
                    anyhit = train(x, hit)
                    wt = w[:, u] * legal
                    fraction = ((wt @ late) / (wt @ hit))[fold[u]]
                    evaluate("constant", anyhit * (1 - fraction), anyhit * fraction)
            tests = [("rank", k) for k in ["reverse", "constant", "static"]] + [("reverse", "constant")]
            compare(
                rows, meta, g, use, 16, "damage", split, losses, tests, ["late", "early", "all", "fresh", "opening"]
            )
            compare(rows, meta, g, use, 16, "winner", split, wins, tests + [("rank", "site")], ["winner"])
            print(split, flush=True)

        return score

    run(timing)
    if partition is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldhazard16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldhazard16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
