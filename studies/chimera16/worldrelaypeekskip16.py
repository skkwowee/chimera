"""Nested linear first-damage forecasts with frozen and neural residual paths."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaypeekgradient16 import OUT, damage, fit, history, inputs, inventory, models, projections, train
from worldrelaypeeklate16 import choice

NAMES = ["direct", "aux", "joint", "fixed", "skip_aux", "skip_joint"]


def nested(z, hit, s, tr, te):
    # Fit only on outer training rows. Excluded rows are never passed to the winner model.
    masks = [(tr, ~tr)]
    for f in np.unique(s[tr] % 4):
        inner = tr & (s % 4 == f)
        train_mask = tr & ~inner
        assert not np.isin(s[train_mask], s[inner]).any()
        masks.append((train_mask, inner))
    assert not np.isin(s[tr], s[te]).any()
    p = choice(z, hit, np.ones(len(hit)), masks)
    assert (p > 0).all()
    return p


def run(*, detached=False):
    names = [NAMES[0], "stop", "isolate", *NAMES[3:]] if detached else NAMES
    prefix = "worldrelaypeekdetach16" if detached else "worldrelaypeekskip16"
    calibration = []
    d, _, s, teams, pair, _, features, i, j, direct = inputs(resources=True)
    win = d.win.to_numpy(copy=True)
    _, bank = models(d, i, j, features["access"])
    _, burst = history(d, i, j, inventory(d, i, j, bank["own"])["full"])
    z = projections(d, i, j, burst["count"])["path"]
    side = i // 5 == d.k.to_numpy()[:, None] // 5
    assert (side.sum(1) == 20).all()
    hit = damage(d, i, j)
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        pred = np.full((len(names), len(d)), np.nan)
        p = np.full((*pred.shape, 41), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            masks.append((tr, te))
            frozen = nested(z, hit, s, tr, te)
            pred[:, te], p[:, te] = train(direct, z, side, win, hit, tr, te, frozen=frozen, detached=detached)
            np.testing.assert_allclose(p[3, te], frozen[te], atol=1e-6)
        assert np.isfinite(pred).all()
        np.testing.assert_allclose(p.sum(2), 1, atol=1e-6)
        if detached:
            for name, w, q in zip(names, pred, p, strict=True):
                if name == "direct":
                    continue
                best = q[:, :40].max(1)
                ids = np.argsort(-best, kind="stable")[:50]
                correct = (q[ids, :40].argmax(1) == hit[ids]).sum()
                calibration.append(
                    dict(
                        split=split,
                        model=name,
                        winner_log=-np.mean(win * np.log(w) + (1 - win) * np.log1p(-w)),
                        mean_win=w.mean(),
                        observed=win.mean(),
                        damage_log=-np.log(q[np.arange(len(d)), hit]).mean(),
                        correct=correct,
                        false=50 - correct,
                        precision=correct / 50,
                        mean_prob=best[ids].mean(),
                    )
                )
        for task, loss in [
            ("winner", (pred - win) ** 2),
            ("damage", ((p - np.eye(41)[hit]) ** 2).sum(2)),
            ("identity_error", p[:, :, :40].argmax(2) != hit),
        ]:
            keep = hit < 40 if task == "identity_error" else np.ones(len(d), bool)
            err = dict(zip(names, loss.astype(float), strict=True))
            comparisons = [
                ("fixed", "joint"),
                ("skip_joint", "fixed"),
                ("skip_joint", "skip_aux"),
                ("skip_joint", "joint"),
            ]
            if task == "winner":
                err["ridge"] = (fit(direct, win, None, s, masks=masks) - win) ** 2
                comparisons.extend(
                    [("fixed", "direct"), ("fixed", "ridge"), ("skip_joint", "direct"), ("fixed", "aux")]
                )
            if task == "damage":
                old = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekpath16_scores.csv")
                reference = old.query(
                    "split==@split and label=='hit' and task=='joint' and model=='path' and ref=='end'"
                ).iloc[0]
                np.testing.assert_allclose(err["fixed"].mean(), reference.brier, atol=1e-7)
            if detached:
                comparisons = [
                    ("stop", "skip_joint"),
                    ("stop", "skip_aux"),
                    ("stop", "fixed"),
                    ("isolate", "stop"),
                    ("isolate", "fixed"),
                ]
                if task == "winner":
                    comparisons.extend([("stop", "direct"), ("isolate", "direct")])
                    previous = pd.read_csv(Path(__file__).parent / "development/worldrelaypeekskip16_scores.csv")
                    old = previous.query(
                        "split==@split and task=='winner' and model=='skip_joint' and ref=='direct'"
                    ).iloc[0]
                    np.testing.assert_allclose(
                        [err["skip_joint"].mean(), err["direct"].mean()], [old.loss, old.baseline], atol=1e-6
                    )
            for name, ref in comparisons:
                delta = err[name] - err[ref]
                boot = np.bincount(s, weights=delta * keep)[draws].sum(1) / np.bincount(s, weights=keep)[draws].sum(1)
                low, high = np.quantile(boot, [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        ref=ref,
                        n=keep.sum(),
                        loss=err[name][keep].mean(),
                        baseline=err[ref][keep].mean(),
                        delta=delta[keep].mean(),
                        low=low,
                        high=high,
                    )
                )
        print(pd.DataFrame(rows).query("split==@split").to_string(index=False))
    if detached:
        pd.DataFrame(calibration).to_csv(OUT / f"{prefix}_calls.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
