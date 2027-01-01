"""Forecast opening pair at 16–64 ticks directly or via conditional timing."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import OUT, choice, context, first, fit, observations, threshold
from worldrelaycrossing16 import false_cut


def run():
    d, (base, selected, bank), lag, pair, _ = observations(range_grid=True, field=context)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    original = pair & (lag >= 16) & (lag <= 192)
    assert (original <= (selected == y)).all()
    print(
        "valid, early/tied, quiet, recovered", sum(y < 25), sum(y == 25), sum(y == 26), sum((selected == y) & ~original)
    )
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    short = np.where(lag > 64, 26, y)
    target = np.minimum(short, 25)
    print("qualifying", sum(target < 25), len(np.unique(r[target < 25])))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        records = {}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            g = s[ids] % 4
            masks = [(train, test)] + [(train & (g != h), train & (g == h)) for h in np.unique(g[train])]
            assert all(not np.isin(s[ids][a], s[ids][b]).any() for a, b in masks)
            x = bank["forward"][ids]
            wide = choice(x, y[ids], w[ids], masks)[:, :25]
            direct = choice(x, short[ids], w[ids], masks)[:, :25]
            z = np.delete(x[:, :25], -2, axis=2)
            valid = y[ids] < 25
            soon = lag[ids] <= 64
            _, beta = fit(
                z[np.arange(len(ids)), y[ids].clip(max=24)],
                soon,
                None,
                s[ids],
                masks=[(a & valid, b) for a, b in masks],
                sample_weight=w[ids],
                coefficients=True,
            )
            timing = 1 / (1 + np.exp(-np.einsum("npc,nc->np", z, beta)))
            rate = np.zeros((len(ids), 1))
            for a, b in masks:
                rate[b] = np.average(soon[a & valid], weights=w[ids][a & valid])
            for model, prob in dict(direct=direct, factored=wide * timing, constant=wide * rate).items():
                score = prob.max(1)
                pick = prob.argmax(1)
                correct = pick == target[ids]
                full = np.c_[prob, 1 - prob.sum(1)]
                assert (full >= 0).all()
                truth = target[ids]
                loss = ((full - np.eye(26)[truth]) ** 2).sum(1)
                joint = -np.log(full[np.arange(len(ids)), truth])
                when = -np.log(np.where(truth < 25, prob.sum(1), full[:, 25]))
                for policy, cut in [
                    ("sixth", threshold(r[tr], score[train], 6)),
                    ("false5", false_cut(r[tr], t[tr], score[train], correct[train])),
                ]:
                    c = first(r[te], t[te], score[test], cut)
                    key = (model, policy)
                    if key not in records:
                        records[key] = np.full((len(y), 6), np.nan)
                    records[key][te] = np.c_[c, correct[test], score[test], loss[test], joint[test], when[test]]
        for (name, policy), data in records.items():
            assert np.isfinite(data).all()
            c, correct, score, loss, joint, when = data.T
            ref = records["direct", policy]
            c = c.astype(bool)
            hit = c & correct.astype(bool)
            diff = hit.astype(int) - ref[:, 0] * ref[:, 1]
            bounds = {}
            for metric, change in [
                ("joint", joint - ref[:, 4]),
                ("time", when - ref[:, 5]),
                ("identity", joint - when - ref[:, 4] + ref[:, 5]),
            ]:
                bounds[metric + "_low"], bounds[metric + "_high"] = np.quantile(
                    boot(w * change) / boot(w), [0.025, 0.975]
                )
            lo, hi = np.quantile(boot(diff), [0.025, 0.975])
            low, high = np.quantile(boot(w * (loss - ref[:, 3])) / boot(w), [0.025, 0.975])
            assert c.sum() == len(np.unique(r[c]))
            rows.append(
                dict(
                    split=split,
                    model=name,
                    policy=policy,
                    brier=np.average(loss, weights=w),
                    low=low,
                    high=high,
                    time_loss=np.average(when, weights=w),
                    pair_loss=np.average(joint - when, weights=w),
                    calls=c.sum(),
                    possible=sum(c & (target < 25)),
                    hits=hit.sum(),
                    expected=score[c].sum(),
                    half=sum(hit & (lag >= 32)),
                    lead=np.median(lag[hit]),
                    false100=100 * sum(c & ~hit) / len(np.unique(r)),
                    gain_low=lo,
                    gain_high=hi,
                    **bounds,
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv(OUT / "worldrelayshortpair16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
