"""Nested opening winner transfer from paired direction and occurrence."""

import numpy as np
import pandas as pd
from worldrelayopentraderpair16 import OUT, inputs, logistic, paired
from worldrelayopentraderstack16 import crossfit


def evaluate(horizon):
    d, side, state, direct, outcome = inputs(horizon)
    uniform, delta, swap = paired(d, side)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        event = np.isin(outcome, [1, 2, 3, 4])
        plus = np.isin(outcome, [1, 4])

        y = d.win.to_numpy() == side
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)
        predictions = {}
        joint = {}
        for tr, te in masks:
            folds = [(tr & (s % 3 != j), tr & (s % 3 == j)) for j in np.unique(s[tr] % 3)] + [(tr, ~tr)]
            assert all(not np.intersect1d(s[a], s[b]).size for a, b in folds)
            train = [(a & event, b) for a, b in folds]
            q = crossfit(direct, outcome, s, tr)[:, 1:5].sum(1)
            arms = dict(state=state, raw=np.c_[state, delta], pace=np.c_[state, q])
            for key, z in dict(
                basic=state, paired=np.c_[state, delta], swap=np.c_[state, swap], uniform=np.c_[state, uniform]
            ).items():
                direction = logistic(z[:, None, :], plus[:, None], train)[:, 0]
                balance = q * (2 * direction - 1)
                arms[key] = np.c_[state, q, balance]
                if key == "paired":
                    arms["balance"] = np.c_[state, balance]
                prob = np.where(event, q * np.where(plus, direction, 1 - direction), 1 - q)
                joint.setdefault(key, np.zeros(len(y)))[te] = -np.log(prob[te])
            for model, z in arms.items():
                pred = logistic(z[:, None, :], y[:, None], [(tr, np.ones_like(te))])[:, 0]
                predictions.setdefault(model, np.zeros(len(y)))[te] = pred[te]
        for model, p in predictions.items():
            assert ((p > 0) & (p < 1)).all()
            loss = (p - y) ** 2
            for ref in ["state", "pace", "basic", "swap", "raw"] if model == "paired" else ["state"]:
                diff = loss - (predictions[ref] - y) ** 2
                boot = np.bincount(s, diff)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                rows.append(
                    dict(
                        ticks=horizon,
                        split=name,
                        model=model,
                        ref=ref,
                        brier=loss.mean(),
                        delta=diff.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        logloss=-np.log(np.where(y, p, 1 - p)).mean(),
                        event_logloss=joint[model].mean() if model in joint else None,
                    )
                )
    return pd.DataFrame(rows)


def main():
    table = pd.concat([evaluate(h) for h in (64, 192)])
    print(table[(table.model == "paired") | (table.split == "series")].round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradertransfer16_scores.csv", index=False)


if __name__ == "__main__":
    main()
