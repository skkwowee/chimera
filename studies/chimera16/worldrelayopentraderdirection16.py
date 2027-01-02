"""Separate one- and three-second occurrence, direction and joint skill."""

import numpy as np
import pandas as pd
from worldrelayopentraderstack16 import OUT, crossfit, inputs


def losses(p, event, plus):
    mass = p[:, 1:5].sum(1)
    direction = (p[:, 1] + p[:, 4]) / mass
    occ = -np.log(np.where(event, mass, 1 - mass))
    side = np.where(event, -np.log(np.where(plus, direction, 1 - direction)), 0)
    joint = np.where(plus, p[:, 1] + p[:, 4], np.where(event, p[:, 2] + p[:, 3], 1 - mass))
    np.testing.assert_allclose(occ + side, -np.log(joint), atol=1e-8)
    return dict(occurrence=(occ, mass, event), direction=(side, direction, plus), joint=(occ + side, None, None))


def evaluate(horizon):
    d, side, state, direct, outcome = inputs(horizon)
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
        predictions = {m: np.zeros((len(s), 7)) for m in ("prior", "state", "full")}
        for tr, te in masks:
            predictions["prior"][te] = np.eye(7)[outcome[tr]].mean(0)
            for model, z in [("state", state), ("full", direct)]:
                predictions[model][te] = crossfit(z, outcome, s, tr)[te]
        metrics = {m: losses(p, event, plus) for m, p in predictions.items()}
        for m, parts in metrics.items():
            for part, (loss, p, y) in parts.items():
                use = event if part == "direction" else np.ones(len(s), bool)
                gain = metrics["state"][part][0] - loss
                boot = np.bincount(s, gain)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                rows.append(
                    dict(
                        ticks=horizon,
                        split=name,
                        model=m,
                        part=part,
                        n=use.sum(),
                        logloss=loss[use].mean(),
                        gain_per_opening=gain.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        brier=None if p is None else ((p - y) ** 2)[use].mean(),
                        accuracy=None if p is None else ((p >= 0.5) == y)[use].mean(),
                    )
                )
    return pd.DataFrame(rows)


def main():
    table = pd.concat([evaluate(h) for h in (64, 192)])
    print(table[table.model == "full"].round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderdirection16_scores.csv", index=False)


if __name__ == "__main__":
    main()
