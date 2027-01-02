"""Nested trader-specific risk of dying after an opening equalizer."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
from worldrelaypeeknoise16 import choice
from worldrelaypeektimerisk16 import conditional
from worldrelaypeektraderlife16 import OUT, inputs, models, states


def main():
    d, lead, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    win = d.win.to_numpy(copy=True)
    n = len(d)
    state, ended = states(d)
    assert not ended.any()
    target = np.where(lead <= 128, y, 40)
    np.testing.assert_array_equal(target < 40, state > 0)
    k = d.k.to_numpy()[:, None]
    side = i // 5 == k // 5
    r = np.arange(n)[:, None]
    edges = np.where(j == k)[1].reshape(n, 4)
    actors = i[r, edges]
    actual = edges == target[:, None]
    np.testing.assert_array_equal(actual.any(1), state >= 3)
    np.testing.assert_array_equal(((target[:, None] == np.arange(40)) & side).any(1), state == 1)
    _, bank = models(d, i, j, features["access"])
    z = bank["other"]
    # For each possible trader, measure incoming access from surviving opponents other than the opener.
    base = features["access"][:, :40]
    others = (j[:, None, :] == actors[:, :, None]) & (i[:, None, :] != k[:, :, None])
    assert (others.sum(2) == 4).all()
    threats = np.where(others[:, :, :, None], base[:, None, :, [4, 5, 7, 9, 17, 19]], 0).max(2)
    risk = np.concatenate([base[r, edges][:, :, [0, 4, 5, 6, 7, 8, 11, 12, 13]], threats], 2)
    died = state == 4
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    old = pd.read_csv(Path(__file__).parent / "development/worldrelayfivefour16_scores.csv")
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        result = {key: np.zeros(n) for key in ["direct", "transition", "survival", "swap"]}
        death = {key: np.zeros(n) for key in ["prior", "survival", "swap"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks = [(tr, ~tr)]
            for g in np.unique(s[tr] % 4):
                masks.append((tr & (s % 4 != g), tr & (s % 4 == g)))
            assert all(not np.isin(s[a], s[b]).any() for a, b in masks)
            p = choice(z, target, np.ones(n), masks)
            trade = p[r, edges]
            q = conditional(risk, np.broadcast_to(died[:, None], actual.shape), masks, actual)
            swapped = np.roll(q, 1, axis=1)
            death["prior"][te] = died[tr].sum() / actual[tr].sum()
            for key, v in [("survival", q), ("swap", swapped)]:
                death[key][te] = (actual * v).sum(1)[te]
            trans = np.c_[direct, (p[:, :40] * side).sum(1), trade.sum(1), p[:, 40]]
            for key, x in [
                ("direct", direct),
                ("transition", trans),
                ("survival", np.c_[trans, (trade * q).sum(1)]),
                ("swap", np.c_[trans, (trade * swapped).sum(1)]),
            ]:
                result[key][te] = fit(x, win, None, s, masks=masks)[te]
        np.testing.assert_allclose(
            ((result["direct"] - win) ** 2).mean(),
            old.query("split==@name and task=='winner' and model=='resources'").brier.iloc[0],
            atol=1e-7,
        )
        for task, preds, truth, mask, pairs in [
            ("death", death, died, state >= 3, [("survival", "prior"), ("survival", "swap")]),
            (
                "winner",
                result,
                win,
                np.ones(n, bool),
                [("transition", "direct"), ("survival", "direct"), ("survival", "transition"), ("survival", "swap")],
            ),
        ]:
            for model, ref in pairs:
                a, b = preds[model][mask], preds[ref][mask]
                t = truth[mask]
                diff = (a - t) ** 2 - (b - t) ** 2
                ids = s[mask]
                boot = np.bincount(ids, weights=diff, minlength=s.max() + 1)[draws].sum(1) / np.bincount(
                    ids, minlength=s.max() + 1
                )[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(t),
                        observed=t.mean(),
                        predicted=a.mean(),
                        brier=((a - t) ** 2).mean(),
                        baseline=((b - t) ** 2).mean(),
                        delta=diff.mean(),
                        low=np.quantile(boot, 0.025),
                        high=np.quantile(boot, 0.975),
                        logloss=np.where(t, -np.log(a), -np.log1p(-a)).mean(),
                    )
                )
        print(pd.DataFrame(rows).query("split==@name").to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeektraderstack16_scores.csv", index=False)


if __name__ == "__main__":
    main()
