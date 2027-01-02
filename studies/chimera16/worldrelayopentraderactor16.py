"""Compare single-player and pair alerts on common forecast opportunities."""

import numpy as np
import pandas as pd
from worldrelayopentradercontact16 import OUT, choice, collapse, contact
from worldrelayopentraderrace16 import logistic


def logit(x):
    x = x.clip(1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def participants(pair):
    mat = pair.reshape(-1, 4, 5)
    marg = np.c_[mat.sum(2), mat.sum(1)]
    np.testing.assert_allclose(marg.sum(1), 2 * pair.sum(1))
    return marg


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

        actual = participants(target) > 0
        early_player = participants(collapse(early)) > 0
        opener = np.concatenate([z[:, :20, 1].reshape(-1, 4, 5).max(2), z[:, 20:, 1].reshape(-1, 4, 5).max(1)], axis=1)
        assert (opener.sum(1) == 1).all()
        named = np.zeros(len(d), int)
        duo = np.zeros(len(d), int)
        scores = {m: np.zeros(len(d)) for m in ("pair", "player", "calibrated", "timing")}
        for tr, te in masks:
            group = s % 3
            nested = [(tr & (group != g), tr & (group == g)) for g in np.unique(group[tr])] + [(tr, ~tr)]
            assert all(not np.intersect1d(s[a], s[b]).size for a, b in nested)
            survive = choice(z, early, nested)[:, 40]
            conditional = collapse(choice(z, timely, [(a & ~gap, b) for a, b in nested]))

            probs = conditional * survive[:, None]
            player = participants(probs)
            best = player.argmax(1)
            confidence = player.max(1)
            correct = actual[row, best]
            feat = np.c_[np.ones(len(d)), logit(confidence)]
            named[te] = best[te]
            duo[te] = probs[te].argmax(1)
            scores["calibrated"][te] = logistic(feat[:, None, :], correct[:, None], [(tr, np.ones_like(te))])[te, 0]
            scores["timing"][te] = probs[te].sum(1)
            scores["pair"][te] = probs[te].max(1)
            scores["player"][te] = confidence[te]
        good = actual[row, named]
        opener_good = actual[row, opener.argmax(1)]
        for policy, p in scores.items():
            for budget in [50, 100, 200]:
                m = np.zeros(len(d), bool)
                m[np.argsort(-p)[:budget]] = True
                hits = m & good
                possible = m & target.any(1)
                wrong = possible & ~good
                diff = m * (good.astype(float) - opener_good)
                denom = np.bincount(s, m.astype(float))[sample].sum(1)
                boot = np.bincount(s, diff)[sample].sum(1) / denom.clip(min=1)
                out.append(
                    dict(
                        split=name,
                        policy=policy,
                        budget=budget,
                        player=hits.sum(),
                        pair=target[m, duo[m]].sum(),
                        opener=(m & opener_good).sum(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        wrong=wrong.sum(),
                        early=(m & gap).sum(),
                        early_same=early_player[m, named[m]].sum(),
                        no_unique=(m & ~gap & ~first.any(1)).sum(),
                        expected=p[m].sum() if policy in ("player", "calibrated") else None,
                        coverage=hits.sum() / target.sum(),
                        median_ms=np.median(lag[hits]) * 1000 / 64,
                    )
                )
    table = pd.DataFrame(out)
    print(table[table.budget == 100].round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderactor16_scores.csv", index=False)


if __name__ == "__main__":
    main()
