"""First switch call with a training-fold false-alarm budget. No model fitting."""

import numpy as np
import pandas as pd
from worldrelaytarget16 import OUT, observations, read
from worldrelaytrade16 import degrees


def run():
    d, m, x, i, j, aim, clear, fire, step, y, when, early = observations()
    z = read()
    old = z["x"][d.source_row.to_numpy(), np.flatnonzero(z["off"] == 0).item()]
    t = np.arange(len(d))
    angle = aim[t, i, :]
    visible = clear[t, i, :]
    current = angle * visible
    previous = np.exp(-degrees(old)[t, i, :] / 16)
    frozen = x.copy()
    frozen[:, :, 3:5] = old[:, :, 3:5]
    static = np.exp(-degrees(frozen)[t, i, :] / 16)
    fallback = np.where(m, angle, -1).argmax(1)
    best = np.where(m, current, -1).argmax(1)
    best = np.where(current[t, best] > 0, best, fallback)
    score = current[t, best] - current[t, j]

    def turn(old_aim):
        return ((angle[t, best] - old_aim[t, best]) + (old_aim[t, j] - angle[t, j])) / 2

    policy = {
        "current": score,
        "turn": score + turn(static),
        "reverse": score - turn(static),
        "motion": score + turn(previous),
    }
    series = np.unique(d.series, return_inverse=True)[1]
    groups = np.unique(d.key, return_inverse=True)[1]
    ids = t[~early]
    order = ids[np.lexsort((ids, d.clock.to_numpy()[ids]))]
    correct = best == y
    switch = (y >= 0) & (y != j) & ~early
    assert switch.sum() == 150
    rank = ids[np.argsort(-score[ids], kind="stable")]
    assert correct[rank[np.sort(np.unique(groups[rank], return_index=True)[1])[:100]]].sum() == 30
    teams = d.pair.str.split("|", regex=False)

    def first(rows, values, threshold):
        sel = rows[values[rows] >= threshold]
        return sel[np.unique(groups[sel], return_index=True)[1]]

    rows = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        folds = []
        for f in np.unique(fold[ids]):
            te = fold == f
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(series[tr], series[te]).any()
            folds.append((order[tr[order]], order[te[order]]))
        for horizon in [1, 16]:
            success = correct & (when >= horizon)
            opportunities = np.unique(groups[switch & (when >= horizon)]).size
            for name, values in policy.items():
                calls = []
                for tr, te in folds:
                    budget = np.unique(groups[tr]).size // 20
                    # Descend a fixed threshold grid until the first budget violation.
                    threshold = 2.01
                    for level in np.arange(200, -1, -2) / 100:
                        train = first(tr, values, level)
                        if (~success[train]).sum() > budget:
                            break
                        threshold = level
                    calls.extend(first(te, values, threshold))
                calls = np.asarray(calls, int)
                assert len(calls) == len(np.unique(groups[calls]))
                hits = calls[success[calls]]
                rounds = np.unique(groups[ids]).size
                rows.append(
                    dict(
                        split=split,
                        horizon=horizon,
                        model=name,
                        rounds=rounds,
                        positive_rounds=opportunities,
                        calls=len(calls),
                        hits=len(hits),
                        too_soon=sum(correct[calls] & ~success[calls]),
                        precision=len(hits) / max(1, len(calls)),
                        recall=len(hits) / opportunities,
                        false_per20=20 * (len(calls) - len(hits)) / rounds,
                        median_ticks=np.median(when[hits]) if hits.size else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaypolicy16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
