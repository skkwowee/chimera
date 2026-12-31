"""Include terminal deaths and estimate their value with training-only conditional fits."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjurycrosstrade16 import OUT, data, evaluate, fit, linked, predict
from worldinjuryrisk16 import outcomes


def value(d, bank, win, hits, z, ix, a, b, t, log):
    x = bank["choice"]
    strict, _, old_trade, _ = linked(d, hits, z, ix, a, b, t, log)
    updated = outcomes(z, ix, t, np.zeros(len(d), int), a, b, log, include_end=True)
    deaths, _, trade, _ = linked(d, updated, z, ix, a, b, t, log)
    for key in hits:
        changed = hits[key] != updated[key]
        assert (hits[key][changed] == 999).all()
        np.testing.assert_array_equal(updated[key][changed], z["remaining"][ix][changed])
        print(key, int(changed.sum()))
    assert trade[old_trade].all()
    terminal = (z["remaining"][ix] <= 64) & (z["tick"][ix] + z["remaining"][ix] < z["plant"][ix])
    print("ended, won", terminal.sum(), win[terminal].sum())
    assert (terminal[deaths != strict]).all()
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
        pred = {"linear": fit(x, win, None, ids, masks=masks, sample_weight=wt)}
        losses = {}
        net = np.tile([0.0, 1.0, -1.0, 0.0], 2)
        for name, cas, flag in [("strict", strict, old_trade), ("inclusive", deaths, trade), ("end", deaths, terminal)]:
            bits = cas + 4 * flag
            result = predict(x, win, np.eye(8)[bits], np.ones(len(d)), train * wt, test, details=True)
            if name == "strict":
                pred["direct"] = result[:, 0]
            np.testing.assert_allclose(pred["direct"], result[:, 0], atol=1e-6)
            pred[name + "_aux"] = result[:, 1]
            pred[name + "_joint"] = result[:, 2]
            probs = result[:, 7:]
            np.testing.assert_allclose(probs.sum(1), 1, atol=1e-6)
            marginal = probs[:, :4] + probs[:, 4:]
            losses[name + "_state"] = ((marginal - np.eye(4)[deaths]) ** 2).sum(1)
            if name != "end":
                losses[name + "_trade"] = (probs[:, 7] - trade) ** 2
            # For trade forecasts only state 7 can be a linked trade.
            flag_feature = (np.arange(8) >= 4 if name == "end" else np.arange(8) == 7).astype(float)
            for suffix, events in [
                ("", net[:, None]),
                (
                    "_explicit",
                    np.c_[net, flag_feature, net * flag_feature] if name == "end" else np.c_[net, flag_feature],
                ),
            ]:
                score = np.zeros(len(d))
                for tr, te in masks:
                    observed = events[bits].copy()
                    observed[~tr] = 0
                    _, coef = fit(
                        np.c_[x, observed], win, None, ids, masks=[(tr, te)], sample_weight=wt, coefficients=True
                    )
                    logits = (x[te] * coef[te, : x.shape[1]]).sum(1, keepdims=True) + coef[te, x.shape[1] :] @ events.T
                    score[te] = (probs[te] * expit(logits)).sum(1)
                pred[name + suffix] = score
        losses.update({key: (p - win) ** 2 for key, p in pred.items()})
        pairs = (
            [("inclusive" + tag, "strict" + tag) for tag in ["", "_state", "_trade", "_aux", "_joint", "_explicit"]]
            + [(name, "linear") for name in ["strict", "inclusive", "inclusive_explicit", "end", "end_explicit"]]
            + [
                ("inclusive_joint", "direct"),
                ("inclusive_joint", "inclusive_aux"),
                ("inclusive_explicit", "inclusive"),
                ("end_explicit", "end"),
                ("end_explicit", "inclusive"),
                ("end_state", "inclusive_state"),
            ]
        )
        for model, ref in pairs:
            loss, other = losses[model], losses[ref]
            diff = loss - other
            sums = np.bincount(ids, weights=wt * diff)
            low, high = np.quantile(sums[sample].sum(1) / total[sample].sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    task="casualties"
                    if model.endswith("_state")
                    else ("trade" if model.endswith("_trade") else "winner"),
                    model=model,
                    ref=ref,
                    n=len(d),
                    rounds=rounds.max() + 1,
                    brier=wt @ loss / wt.sum(),
                    reference=wt @ other / wt.sum(),
                    delta=wt @ diff / wt.sum(),
                    low=low,
                    high=high,
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "worldinjuryendvalue16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=value, with_log=True))
