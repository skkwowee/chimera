"""Compare secondary damage, casualties alone and immediate linked trades. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldinjurycrossaim16 import data, evaluate
from worldinjuryheads16 import OUT, predict
from worldpreaim16 import fit


def linked(d, hits, z, ix, a, b, t, log):
    deaths = 2 * (hits["injured_death"] <= 64) + (hits["shooter_death"] <= 64)
    secondary = hits["flank"] <= 64
    trade = np.zeros(len(d), bool)
    actor = np.full(len(d), 10)
    for q in np.flatnonzero((deaths == 3) & (hits["injured_death"] < hits["shooter_death"])):
        key = z["r"][ix[q]]
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, src, dst, _, kind, _ = log[lo:hi].T
        dt = tick - t[q]
        i, j = hits["injured_death"][q], hits["shooter_death"][q]
        chain = np.flatnonzero((kind == 1) & (dt >= i) & (dt <= j))
        if len(chain) != 2:
            continue
        u, v = chain[np.argsort(dt[chain])]
        assert (dt[u], dt[v]) == (i, j) and (dst[u], dst[v]) == (b[q], a[q])
        trade[q] = src[u] == a[q] and 0 <= src[v] < 10 and src[v] != b[q] and src[v] // 5 == b[q] // 5
        if trade[q]:
            actor[q] = src[v]
    print("deaths, secondary, trades", np.bincount(deaths), secondary.sum(), trade.sum())
    assert trade.any() and (deaths[trade] == 3).all()
    return deaths, secondary, trade, actor


def value(d, bank, win, hits, z, ix, a, b, t, log):
    x = bank["choice"]
    deaths, secondary, trade, _ = linked(d, hits, z, ix, a, b, t, log)
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    wt = 1 / np.bincount(rounds)[rounds]
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    total = np.bincount(ids, weights=wt)
    names = d.pair.str.split("|", regex=False)
    rows = []
    calls = []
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
        net = np.array([0.0, 1.0, -1.0, 0.0])
        values = np.zeros((len(d), 4))
        for tr, te in masks:
            observed = net[deaths].copy()
            observed[te] = 0
            _, coef = fit(np.c_[x, observed], win, None, ids, masks=[(tr, te)], sample_weight=wt, coefficients=True)
            values[te] = expit((x[te] * coef[te, :-1]).sum(1, keepdims=True) + coef[te, -1:] * net)
        pred = {"linear": fit(x, win, None, ids, masks=masks, sample_weight=wt)}
        losses = {}
        for name, flag in [("casualty", secondary), ("secondary", secondary), ("trade", trade)]:
            state = np.eye(8)[deaths + 4 * flag]
            result = predict(x, win, state, np.ones(len(d)), train * wt, test, details=True, coarse=name == "casualty")
            if name == "casualty":
                pred["direct"] = result[:, 0]
            np.testing.assert_allclose(pred["direct"], result[:, 0], atol=1e-6)
            pred[name + "_aux"] = result[:, 1]
            pred[name + "_joint"] = result[:, 2]
            probs = result[:, 7:].reshape(len(d), 2, 4)
            marginal = probs.sum(1)
            np.testing.assert_allclose(marginal.sum(1), 1, atol=1e-6)
            pred[name] = (values * marginal).sum(1)
            losses[name + "_state"] = ((marginal - np.eye(4)[deaths]) ** 2).sum(1)
            if name == "trade":
                losses["linked"] = (probs[:, 1].sum(1) - trade) ** 2
                # Only a both-dead trade cell is possible. Keep the other mass in the corresponding nontrade cells.
                score = probs[:, 1, 3]
                losses["linked_valid"] = (score - trade) ** 2
                for cut in (0.05, 0.1, 0.2, 0.4):
                    eligible = np.flatnonzero(score >= cut)
                    order = eligible[np.lexsort((-score[eligible], t[eligible], rounds[eligible]))]
                    take = order[np.unique(rounds[order], return_index=True)[1]]
                    good = take[trade[take]]
                    calls.append(
                        dict(
                            split=split,
                            cut=cut,
                            calls=len(take),
                            correct=len(good),
                            false=len(take) - len(good),
                            expected=score[take].sum(),
                            positive_rounds=len(np.unique(rounds[trade])),
                            first_s=np.median(hits["injured_death"][good]) / 64 if len(good) else None,
                            trade_s=np.median(hits["shooter_death"][good]) / 64 if len(good) else None,
                            first_quarter=(hits["injured_death"][good] >= 16).sum(),
                        )
                    )
                rate = np.zeros(len(d))
                for tr, te in masks:
                    rate[te] = np.average(trade[tr], weights=wt[tr])
                losses["rate"] = (rate - trade) ** 2
        losses.update({k: (v - win) ** 2 for k, v in pred.items()})
        pairs = (
            [(k, "linear") for k in ("casualty", "secondary", "trade")]
            + [(k + s, "casualty" + s) for k in ("secondary", "trade") for s in ("", "_state", "_aux", "_joint")]
            + [
                ("trade_joint", "direct"),
                ("trade_joint", "trade_aux"),
                ("linked", "rate"),
                ("linked_valid", "rate"),
                ("linked_valid", "linked"),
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
                    model=model,
                    ref=ref,
                    n=len(d),
                    rounds=len(np.unique(rounds)),
                    brier=wt @ loss / wt.sum(),
                    reference=wt @ other / wt.sum(),
                    delta=wt @ diff / wt.sum(),
                    low=low,
                    high=high,
                    trades=trade.sum(),
                )
            )
    pd.DataFrame(calls).to_csv(OUT / "worldinjurycrosstrade16_calls.csv", index=False, float_format="%.10f")
    pd.DataFrame(rows).to_csv(OUT / "worldinjurycrosstrade16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    data(extension=partial(evaluate, extension=value, with_log=True))
