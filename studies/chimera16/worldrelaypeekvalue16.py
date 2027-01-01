"""Marginalize directed deaths over opening-team victory states."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekcost16 import fit
from worldrelaypeeknoise16 import OUT, choice, inputs, models


def run():
    d, _, s, teams, pair, y, features, i, j, direct = inputs(resources=True)
    n = len(y)
    _, bank = models(d, i, j, features["access"])
    context = bank["context"]
    np.testing.assert_array_equal(np.delete(context, [-6, -5, -4, -3], axis=2), bank["own"])
    bank["distance"] = np.delete(context, [-5, -3], axis=2)
    win = d.win.to_numpy(copy=True)
    k = d.k.to_numpy()[:, None]
    extends = i // 5 == k // 5
    roles = np.where(extends, np.where(i == k, 1, 2), np.where(j == k, 3, 4))
    assert np.all((roles == 1).sum(1) == 4) and np.all((roles == 3).sum(1) == 4)
    mappings = dict(side=np.where(extends, 1, 2), role=roles)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    root = Path(__file__).parent / "development"
    old = pd.read_csv(root / "worldrelaypeeknoise16_scores.csv")
    prior = pd.read_csv(root / "worldrelayfivefour16_scores.csv")
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
        predictions = {
            key: choice(bank[key], y, np.ones(n), masks) for key in ["own", "distance", "context", "other", "swap"]
        }
        joint = {key: ((prob - np.eye(41)[y]) ** 2).sum(1) for key, prob in predictions.items()}
        baseline = fit(direct, win, None, s, masks=masks)
        loss = dict(direct=(baseline - win) ** 2)
        np.testing.assert_allclose(
            loss["direct"].mean(),
            prior.query("split==@split and task=='winner' and model=='resources'").brier.iloc[0],
            atol=1e-7,
        )
        np.testing.assert_allclose(
            joint["other"].mean(),
            old.query("split==@split and task=='joint' and model=='other' and ref=='context'").brier.iloc[0],
            atol=1e-7,
        )
        for mode, classes in mappings.items():
            mapping = np.eye(classes.max() + 1)[np.pad(classes, ((0, 0), (0, 1)))]
            observed = mapping[np.arange(n), y, 1:]
            # Fit using training rows only. Enumerate every state for every held row.
            _, beta = fit(np.c_[direct, observed], win, None, s, masks=masks, coefficients=True)
            width = direct.shape[1]
            logits = (direct * beta[:, :width]).sum(1)[:, None] + np.c_[np.zeros(n), beta[:, width:]]
            conditional = 1 / (1 + np.exp(-logits))
            if mode == "side":
                valid = y < 40
                p = fit(direct, valid, None, s, masks=masks)
                q = fit(direct, observed[:, 0], None, s, masks=[(a & valid, b) for a, b in masks])
                pooled = np.c_[1 - p, p * q, p * (1 - q)]
                loss["pooled"] = ((pooled * conditional).sum(1) - win) ** 2
            for key, prob in predictions.items():
                state = np.einsum("np,npc->nc", prob, mapping)
                np.testing.assert_allclose(state.sum(1), 1)
                np.testing.assert_allclose(state[:, 0], prob[:, 40])
                loss[mode + "_" + key] = ((state * conditional).sum(1) - win) ** 2
                if mode == "side" and key == "own":
                    loss["average_logit"] = (1 / (1 + np.exp(-(state * logits).sum(1))) - win) ** 2
        for task, scores, comparisons in [
            ("joint", joint, [("distance", "own"), ("context", "distance"), ("other", "context")]),
            (
                "winner",
                loss,
                [
                    ("side_other", "direct"),
                    ("role_other", "direct"),
                    ("role_other", "side_other"),
                    ("side_own", "direct"),
                    ("side_own", "pooled"),
                    ("side_own", "average_logit"),
                    ("side_distance", "side_own"),
                    ("side_context", "side_distance"),
                    ("side_other", "side_context"),
                    ("side_other", "side_swap"),
                    ("role_other", "role_swap"),
                ],
            ),
        ]:
            for key, ref in comparisons:
                delta = scores[key] - scores[ref]
                boot = np.bincount(s, weights=delta)[draws].sum(1) / np.bincount(s)[draws].sum(1)
                lo, hi = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=key,
                        ref=ref,
                        n=n,
                        brier=scores[key].mean(),
                        baseline=scores[ref].mean(),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    df = pd.DataFrame(rows)
    print(df.query("split=='series' or ref=='direct'").to_string(index=False))
    df.to_csv(OUT / "worldrelaypeekvalue16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
