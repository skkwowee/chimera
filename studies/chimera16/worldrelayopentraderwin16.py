"""Nested development forecasts of the opening victim team's round win."""

import numpy as np
import pandas as pd
from worldrelayopentradermotion16 import OUT, development, logistic, movement


def main():
    r, k, peers, x, base, forward, _, _, _, trade = movement()
    z = np.dstack([base, forward])
    side = peers[:, 0] < 5
    assert (side != (k < 5)).all()
    i = np.arange(len(r))[:, None]
    enemies = 5 * (k[:, None] // 5) + np.arange(5)
    state = [np.ones(len(r)), side]
    for team in (peers, enemies):
        live = x[i, team]
        assert (live[:, :, 5] > 0).all()
        state.extend(
            [
                live[:, :, 5].sum(1) / 100,
                live[:, :, 6].sum(1) / 100,
                live[:, :, 7].sum(1) / 5000,
                (live[:, :, 7] > 3000).sum(1),
            ]
        )
    state = np.column_stack(state)
    direct = np.c_[state, z.mean(1)[:, 1:], z.max(1)[:, 1:]]
    d = development()[0].iloc[r]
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

        y = d.win.to_numpy() == side
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)
        preds = {key: np.zeros(len(y)) for key in ("state", "direct", "trade", "combined")}
        for tr, te in masks:
            bins = s % 3
            inner = [(tr & (bins != j), tr & (bins == j)) for j in np.unique(bins[tr])]
            assert len(inner) >= 2
            p = logistic(z, trade, inner + [(tr, ~tr)])
            risk = np.c_[p.sum(1), p.max(1)]
            for model, feat in dict(
                state=state, direct=direct, trade=np.c_[state, risk], combined=np.c_[direct, risk]
            ).items():
                preds[model][te] = logistic(feat[:, None, :], y[:, None], [(tr, np.ones_like(te))])[te, 0]
        losses = {}
        for model, p in preds.items():
            assert ((p > 0) & (p < 1)).all()
            loss = (p - y) ** 2
            losses[model] = loss
            ref = "direct" if model == "combined" else "state"
            boot = np.bincount(s, loss - losses[ref])[draws].sum(1) / np.bincount(s)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    logloss=-np.where(y, np.log(p), np.log1p(-p)).mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    forecast=p.mean(),
                    observed=y.mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderwin16_scores.csv", index=False)


if __name__ == "__main__":
    main()
