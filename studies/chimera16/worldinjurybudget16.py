"""Nested calibration of named, timely replay alerts. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldinjurywait16 import OUT, data, evaluate, joint, run, study


def calibrate(score, stamp, group, ok, budgets):
    # Sweep scores downward. At every threshold the first crossing owns its round.
    order = np.lexsort((stamp, -score))
    first = {}
    good = bad = 0
    best = {k: (0, 0, 1.01) for k in budgets}
    for pos, q in enumerate(order):
        if score[q] <= 0:
            break
        g = group[q]
        old = first.get(g)
        if old is None or stamp[q] < stamp[old]:
            if old is not None:
                good -= int(ok[old])
                bad -= int(not ok[old])
            first[g] = q
            good += int(ok[q])
            bad += int(not ok[q])
        if pos + 1 < len(order) and score[order[pos + 1]] == score[q]:
            continue
        for k, limit in budgets.items():
            if bad <= limit:
                best[k] = max(best[k], (good, -bad, score[q]))
        if len(first) > max(budgets.values()) + ok.sum():
            break
    return {k: v[2] for k, v in best.items()}


def budget(d, t, u, i, actor, trade, delay, valid, initial, full):
    n = len(d)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
    nr = rounds.max() + 1
    groupids = ids[np.unique(rounds, return_index=True)[1]]
    totals = np.bincount(groupids)

    def forecast(blocks):
        result = {}
        for lag, feature, eligible in [(0, initial, np.ones(n, bool)), (8, full, valid)]:
            take = eligible[u]
            masks = [(tr * eligible * wt / wt[tr & eligible].mean(), te) for tr, te in blocks]
            for target, lead in [("any", 0), ("early", 16)]:
                y = np.where(delay >= lag + lead, actor, 10)
                p = joint(feature[take], u[take], i[take], y, masks)[:, :10]
                assert not p[~eligible].any()
                result[target, lag] = p
        return result

    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)

        outer = forecast(masks)
        budgets = (1, 3, 5)
        records = {}
        for tr, te in masks:
            inner = []
            for f in range(3):
                hold = ids % 3 == f
                inner.append((tr & ~hold, hold))
            # Extra predictions outside tr are discarded. All fitting and cutoff
            # selection exclude outer test series and any required team exclusions.
            assert all(not np.isin(ids[train0], ids[test0 | te]).any() for train0, test0 in inner)
            oof = forecast(inner)
            limits = {k: k * len(np.unique(rounds[tr])) // 100 for k in budgets}
            for target in ("any", "early"):
                for policy, clocks in [("immediate", [0]), ("wait", [8]), ("both", [0, 8])]:
                    idx = np.tile(np.arange(n), len(clocks))
                    lag = np.repeat(clocks, n)
                    stamp = t[idx] + lag
                    group = rounds[idx]
                    p = np.vstack([np.where(te[:, None], outer[target, h], oof[target, h]) for h in clocks])
                    score = p.max(1)
                    named = p.argmax(1) == actor[idx]
                    lead = delay[idx] - lag
                    ok = named & (lead >= 16)
                    use = tr[idx]
                    cuts = calibrate(score[use], stamp[use], group[use], ok[use], limits)
                    for k, cut in cuts.items():
                        eligible = np.flatnonzero(te[idx] & (score >= cut))
                        order = eligible[np.lexsort((-score[eligible], stamp[eligible], group[eligible]))]
                        take = order[np.unique(group[order], return_index=True)[1]]
                        result = records.setdefault((target, policy, k), np.zeros((nr, 6)))
                        assert not result[group[take], 0].any()
                        result[group[take]] = np.column_stack(
                            [
                                np.ones(len(take)),
                                trade[idx[take]],
                                named[take],
                                ok[take],
                                named[take] & (lead[take] >= 32),
                                score[take],
                            ]
                        )
        for (target, policy, k), out in records.items():
            count, hits, named, good, half, expected = out.sum(0)
            calls.append(
                dict(
                    split=split,
                    target=target,
                    policy=policy,
                    budget=k,
                    rounds=nr,
                    possible=len(np.unique(rounds[trade & (delay >= 16)])),
                    calls=count,
                    trades=hits,
                    named=named,
                    timely=good,
                    half=half,
                    miss=count - hits,
                    wrong=hits - named,
                    late=named - good,
                    failed_100=100 * (count - good) / nr,
                    expected_target=expected,
                )
            )
            ref = records["any", "immediate", k]
            for tag, diff in [
                ("timely", out[:, 3] - ref[:, 3]),
                ("failed", out[:, 0] - out[:, 3] - ref[:, 0] + ref[:, 3]),
            ]:
                sums = np.bincount(groupids, weights=diff)
                low, high = np.quantile(100 * sums[sample].sum(1) / totals[sample].sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        target=target,
                        policy=policy,
                        budget=k,
                        metric=tag,
                        delta_100=100 * diff.mean(),
                        low=low,
                        high=high,
                    )
                )
    for tag, values in dict(scores=rows, calls=calls).items():
        pd.DataFrame(values).to_csv(OUT / f"worldinjurybudget16_{tag}.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    data(
        extension=partial(
            evaluate, extension=partial(run, extension=partial(study, extension=budget)), with_log="helpers"
        )
    )
