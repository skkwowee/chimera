"""Nested calibration and fixed spectator alert gates on all openings."""

import numpy as np
import pandas as pd
from worldrelayopentradercontact16 import OUT, choice, collapse, contact
from worldrelayopentraderrace16 import logistic


def logit(x):
    x = x.clip(1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def main():
    d, z, first, lag, target, truth, gap, early, timely, active, context = contact()
    row = np.arange(len(d))
    draws = np.random.default_rng(16)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        scores = {m: np.zeros(len(d)) for m in ("raw", "calibrated", "components")}
        best = np.zeros(len(d), int)
        for tr, te in masks:
            group = s % 3
            nested = [(tr & (group != g), tr & (group == g)) for g in np.unique(group[tr])] + [(tr, ~tr)]
            assert all(not np.intersect1d(s[a], s[b]).size for a, b in nested)
            survive = choice(z, early, nested)[:, 40]
            conditional = collapse(choice(z, timely, [(a & ~gap, b) for a, b in nested]))
            pair_id = conditional.argmax(1)
            correct = target[row, pair_id]
            best[te] = pair_id[te]
            confidence = conditional.max(1) * survive
            scores["raw"][te] = confidence[te]
            for key, feat in dict(
                calibrated=np.c_[np.ones(len(d)), logit(confidence)],
                components=np.c_[np.ones(len(d)), logit(survive), logit(conditional.max(1)), active[row, pair_id]],
            ).items():
                scores[key][te] = logistic(feat[:, None, :], correct[:, None], [(tr, np.ones_like(te))])[te, 0]
        good = target[row, best]
        for model, p in scores.items():
            for cut in [0, 0.25, 0.35, 0.45, 0.5, 0.6]:
                m = p >= cut
                hits = m & good
                den = np.bincount(s, m.astype(float))[sample].sum(1)
                num = np.bincount(s, hits.astype(float))[sample].sum(1)
                ci = np.quantile(num[den > 0] / den[den > 0], [0.025, 0.975]) if m.any() else [None, None]
                out.append(
                    dict(
                        split=name,
                        model=model,
                        cut=cut,
                        brier=((p - good) ** 2).mean(),
                        alerts=m.sum(),
                        series=len(np.unique(s[m])),
                        correct=hits.sum(),
                        early=gap[m].sum(),
                        wrong=target[m].sum() - hits.sum(),
                        absent=(m & ~gap & ~first.any(1)).sum(),
                        expected=p[m].sum(),
                        precision=good[m].mean() if m.any() else None,
                        lo=ci[0],
                        hi=ci[1],
                        zero=(den == 0).mean(),
                        coverage=hits.sum() / target.sum(),
                        median_ms=np.median(lag[hits]) * 1000 / 64 if hits.any() else None,
                    )
                )
    table = pd.DataFrame(out)
    print(table[(table.split == "series") | (table.cut == 0.35)].round(4).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradergate16_scores.csv", index=False)


if __name__ == "__main__":
    main()
