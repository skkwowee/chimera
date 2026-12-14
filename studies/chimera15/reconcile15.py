"""Condition player forecasts on the model's three-way team probabilities."""

from itertools import product

import numpy as np
import pandas as pd
from candidate15 import construct
from checkfine15 import partial
from matchedplayers15 import compare
from roster15 import evaluate
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def reconcile(players, active, target):
    patterns = np.array(list(product([0.0, 1.0], repeat=10)))
    category = np.sign(patterns[:, 5:].sum(1) - patterns[:, :5].sum(1)).astype(int) + 1
    group = np.eye(3)[category]
    p = players.astype(float)
    p /= p.sum(2, keepdims=True)
    result = p.copy()
    prior = []
    for start in range(0, len(p), 256):
        b = slice(start, start + 256)
        live = active[b]
        lost = np.where(live, p[b, :, 0], 0.0)
        likelihood = np.ones((len(lost), len(patterns)))
        for j in range(10):
            q = lost[:, j, None]
            likelihood *= np.where(patterns[:, j], q, 1 - q)
        mass = likelihood @ group
        np.testing.assert_allclose(mass.sum(1), 1, atol=1e-10)
        assert (mass > 0).all()
        adjusted = likelihood * (target[b] / mass)[:, category]
        np.testing.assert_allclose(adjusted @ group, target[b], atol=1e-10)
        after = adjusted @ patterns
        assert (after[~live] == 0).all()
        result[b, :, 0] = after
        result[b, :, 1:] *= ((1 - after) / (1 - p[b, :, 0]))[:, :, None]
        prior.append(mass)
    result[~active] = p[~active]
    np.testing.assert_allclose(result.sum(2), 1, atol=1e-9)
    return result, np.concatenate(prior)


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t, idx = targets(frame, h, r)
    active = h[: len(y), -1, :, 5] > 0
    linked = idx[: len(y)] >= 0
    truth = t[: len(y), :, 1]
    np.testing.assert_array_equal(truth >= 0, active & linked[:, None])
    forecast = update(construct(m["candidate"])["both"], partial()[:, :, [0, 2]].sum(2))[:, :3]
    forecast /= forecast.sum(1, keepdims=True)
    players = {}
    rows = []
    errors = {}
    for key, p in [
        ("partial", np.load(DEST / "fineplayer-players-partial.npy")),
        (
            "strong",
            np.mean(
                [np.load(DEST / f"{k}-players-strong.npy").astype(float) for k in ("permutation", "repeatpermutation")],
                axis=0,
            ),
        ),
    ]:
        corrected, prior = reconcile(p, active, forecast)
        original, _ = reconcile(p, active, prior)
        np.testing.assert_allclose(original, p, atol=1e-6)
        for name, prob, team in [(key, p, prior), (key + "_adjusted", corrected, forecast)]:
            players[name] = prob
            use = truth >= 0
            denom = use.sum(1).clip(min=1)
            status = ((prob[:, :, 0] - (truth == 0)) ** 2 * use).sum(1) / denom
            loss = (((prob - np.eye(5)[truth.clip(min=0)]) ** 2).sum(2) * use).sum(1) / denom
            w = weights(d[linked])
            teamloss = ((team[linked] - np.eye(3)[y[linked]]) ** 2).sum(1)
            errors[name] = loss[linked]
            rows.append(dict(recipe=name, status=w @ status[linked], player=w @ loss[linked], team=w @ teamloss))
    gains = []
    for ref in ("partial", "partial_adjusted", "strong"):
        for k, e in errors.items():
            diff = pd.Series(w * (errors[ref] - e)).groupby(d.series.to_numpy()[linked]).sum() * 16
            assert len(diff) == 16
            lo, hi = np.quantile(
                np.random.default_rng(1515).choice(diff.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975]
            )
            gains.append(dict(reference=ref, recipe=k, gain=diff.mean(), lower=lo, upper=hi, improved=(diff > 0).sum()))
    pd.DataFrame(gains).to_csv(DEST / "reconcile_gain.csv", index=False)
    table = pd.DataFrame(rows)
    roster = evaluate(players)
    pairs = []
    for k in list(players)[1:]:
        pairs.append(compare({"variant": players[k][y < 3], "control": players["partial"][y < 3]}).assign(recipe=k))
    for suffix, df in [("loss", table), ("roster", roster), ("pairs", pd.concat(pairs))]:
        df.to_csv(DEST / f"reconcile_{suffix}.csv", index=False)
    print(table.round(6))
    print(roster.query("task=='all' and subset=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
