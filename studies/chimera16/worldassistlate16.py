"""Rank late first helper hits. Future shot timestamps are labels only. Development only."""

import numpy as np
import pandas as pd
from worldassistclock16 import OUT, joint, main


def evaluate(d, u, i, allowed, designs, y, wait, prior, discharge, *, variants=None, prefix="worldassistlate16"):
    n = len(d)
    row = np.arange(n)
    hit = y < 10
    assert np.array_equal(hit, wait <= 64)
    prev = hit & prior[row, y % 10]
    new = hit & ~prev & (discharge <= 64)
    missing = hit & ~prev & ~new
    assert (discharge[discharge < 99] <= wait[discharge < 99]).all()
    series = d.series.to_numpy()
    ids = np.unique(series, return_inverse=True)[1]
    count = np.bincount(ids)
    sample = np.random.default_rng(16).integers(len(count), size=(3000, len(count)))
    rows = []
    states = []
    for lead in (16, 32):
        late = hit & (wait >= lead)
        for name, sel in dict(prior=prev, new=new, missing=missing).items():
            states.append(
                dict(
                    lead=lead,
                    state=name,
                    events=sel.sum(),
                    late=(sel & late).sum(),
                    late_shot=(sel & (discharge >= lead) & (discharge <= 64)).sum(),
                )
            )
    print(states, flush=True)
    for split, fold in [("series", ids % 5), ("maps", np.unique(d["map"], return_inverse=True)[1])]:

        def predict(key, truth, fold=fold, **kwargs):
            p = joint(designs[key], u, i, truth, series, fold, **kwargs)
            np.testing.assert_allclose(p.sum(1), 1)
            return p

        if variants is None:
            any_p = predict("aim", y)[:, :10]
        for lead in (16, 32):
            late = hit & (wait >= lead)
            truth = np.where(late, y, 10)
            earlylate = np.where(hit, y + 10 * late, 20)
            direct = predict("aim", truth)[:, :10]
            if variants is not None:
                models = dict(direct=direct)
                models.update({key: predict(key, truth)[:, :10] for key in variants})
            else:
                models = dict(
                    anytime=any_p,
                    direct=direct,
                    joint=predict("aim", earlylate, competing=True)[:, 10:20],
                    swap=predict("swap", truth)[:, :10],
                    distance=predict("distance", truth)[:, :10],
                )
            refs = {}
            for name, p in models.items():
                pick = p.argmax(1)
                assert allowed[row, pick].all()
                prob = p[row, pick]
                for volume in (0.05, 0.1, 0.2):
                    calls = []
                    for f in np.unique(fold):
                        pool = row[fold == f]
                        calls.extend(pool[np.argsort(-prob[pool], kind="stable")[: round(len(pool) * volume)]])
                    c = np.asarray(calls)
                    correct = pick[c] == y[c]
                    good = np.zeros(n, bool)
                    good[c] = correct & late[c]
                    if name == next(iter(models)):
                        refs[volume] = good
                    sums = np.bincount(ids, weights=good.astype(int) - refs[volume])
                    lo, hi = np.quantile(sums[sample].sum(1) / count[sample].sum(1), [0.025, 0.975])
                    rows.append(
                        dict(
                            split=split,
                            lead=lead,
                            model=name,
                            volume=volume,
                            calls=len(c),
                            events=late.sum(),
                            correct=good.sum(),
                            prior=(good & prev).sum(),
                            new=(good & new).sum(),
                            missing=(good & missing).sum(),
                            new_late_shot=(good & new & (discharge >= lead)).sum(),
                            short=(correct & ~late[c]).sum(),
                            wrong=(~correct & hit[c]).sum(),
                            residual=(~hit[c]).sum(),
                            direct_expected=direct[c, pick[c]].sum(),
                            rank_expected=prob[c].sum(),
                            low=lo,
                            high=hi,
                        )
                    )
    df = pd.DataFrame(rows)
    print(df.query("volume==.1").to_string(index=False))
    for key, table in dict(scores=df, states=pd.DataFrame(states)).items():
        table.to_csv(OUT / f"{prefix}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(extension=evaluate)
