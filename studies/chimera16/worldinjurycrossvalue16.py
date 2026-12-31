"""Integrate forecast secondary damage and casualties into injured-side win probabilities."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjurycrossaim16 import data, evaluate
from worldinjuryheads16 import OUT, predict
from worldpreaim16 import fit


def value(d, bank, win, hits):
    x = bank["choice"]
    bits = 4 * (hits["flank"] <= 64) + 2 * (hits["injured_death"] <= 64) + (hits["shooter_death"] <= 64)
    state = np.eye(8)[bits]
    print("states", np.bincount(bits, minlength=8))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    rows = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(ids[te], ids[tr]).any()
            masks.append((tr, te))
        train, test = map(np.stack, zip(*masks, strict=True))
        assert (test.sum(0) == 1).all()
        print(split, len(masks), flush=True)
        estimates = predict(x, win, state, np.ones(len(d)), train * wt, test, details=True)
        assert np.isfinite(estimates).all() and ((estimates >= 0) & (estimates <= 1.000001)).all()
        pred = dict(
            zip(["direct", "aux", "joint", "independent", "hard", "mean", "secondary"], estimates[:, :7].T, strict=True)
        )
        pred["linear"] = fit(x, win, None, ids, masks=masks, sample_weight=wt)
        pred["linear_secondary"] = fit(x, bits >= 4, None, ids, masks=masks, sample_weight=wt)
        probs = estimates[:, 7:]
        np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
        net = np.arange(8) % 2 - (np.arange(8) // 2) % 2
        for name, events in [("hybrid", net[:, None]), ("separate", np.eye(8)[:, 1:])]:
            conditional = np.zeros(len(x))
            for tr, te in masks:
                observed = events[bits].copy()
                observed[te] = 0
                _, coef = fit(np.c_[x, observed], win, None, ids, masks=[(tr, te)], sample_weight=wt, coefficients=True)
                logits = (x[te] * coef[te, : x.shape[1]]).sum(1, keepdims=True) + coef[te, x.shape[1] :] @ events.T
                conditional[te] = (probs[te] * expit(logits)).sum(1)
            pred[name] = conditional
        for model, ref in [("joint", k) for k in ["direct", "aux", "independent", "hard", "mean", "linear"]] + [
            ("hybrid", "linear"),
            ("separate", "linear"),
            ("separate", "hybrid"),
            ("aux", "direct"),
            ("direct", "linear"),
            ("secondary", "linear_secondary"),
        ]:
            y = win if model != "secondary" else bits >= 4
            loss = (pred[model] - y) ** 2
            other = (pred[ref] - y) ** 2
            diff = loss - other
            sums = np.bincount(ids, weights=wt * diff)
            low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=model,
                    ref=ref,
                    n=len(d),
                    rounds=len(np.unique(rounds)),
                    brier=wt @ loss / wt.sum(),
                    reference=wt @ other / wt.sum(),
                    delta=wt @ diff / wt.sum(),
                    low=low,
                    high=high,
                    bias=wt @ (pred[model] - y) / wt.sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "worldinjurycrossvalue16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=value))
