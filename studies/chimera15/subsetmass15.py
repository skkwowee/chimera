"""Fit player assignments conditional on every possible pair of team counts."""

from itertools import product

import numpy as np
import pandas as pd
from candidate15 import construct
from onechange15 import inputs
from reconcile15 import reconcile
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sixscene15 import update
from swing15 import DEST, load_forecasts, partition, weights
from transitions15 import targets

MASK = np.array(list(product([0.0, 1.0], repeat=5)))
GROUP = MASK.sum(1).astype(int)
BLOCKS = [MASK[i == GROUP] for i in range(6)]


def fit(x, y, tr, te, blocks=BLOCKS, live=None):
    width = len(blocks) - 1
    a = x[tr].reshape(-1, width, x.shape[-1])
    target = y[tr].reshape(-1, width)
    present = np.ones_like(target, bool) if live is None else live[tr].reshape(-1, width)
    assert not (target & ~present).any()
    scale = a[present].std(0).clip(min=0.01)
    a = a / scale
    groups = []
    for count in range(1, width):
        use = (target.sum(1) == count) & (present.sum(1) > count)
        if use.any():
            invalid = (~present[use]).astype(float) @ blocks[count].T > 0
            groups.append((a[use], target[use], blocks[count], invalid))

    def objective(beta):
        cost = 5 * (beta @ beta)
        grad = 10 * beta
        for z, b, m, invalid in groups:
            score = z @ beta
            logits = score @ m.T
            logits[invalid] = -np.inf
            cost += logsumexp(logits, axis=1).sum() - (score * b).sum()
            grad += np.einsum("ij,ijk->k", softmax(logits, axis=1) @ m - b, z)
        return cost, grad

    res = minimize(objective, np.zeros(a.shape[-1]), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    assert res.success, res.message
    return ((x[te] / scale) @ res.x).reshape(-1, 2, 5)


def counts(p, team, prior, joint=False):
    a = p.reshape(-1, 2, 5)
    odds = np.log(a / (1 - a))
    subset = softmax(odds @ MASK.T, axis=-1)
    freq = subset @ np.eye(6)[GROUP]
    diff = np.sign(np.arange(6)[None, :] - np.arange(6)[:, None]) + 1
    pair = freq[:, 0, :, None] * freq[:, 1, None, :] * (team / prior)[:, diff]
    np.testing.assert_allclose(pair.reshape(-1, 36) @ np.eye(3)[diff.ravel()], team, atol=1e-8)
    if joint:
        return odds, pair
    return odds, np.stack([pair.sum(2), pair.sum(1)], axis=1)


def allocate(logits, prob):
    assigned = np.stack([softmax(logits @ m.T, axis=-1) @ m for m in BLOCKS], axis=2)
    np.testing.assert_allclose(assigned.sum(-1), np.broadcast_to(np.arange(6), assigned.shape[:-1]), atol=1e-9)
    result = (assigned * prob[..., None]).sum(2)
    np.testing.assert_allclose(result.sum(-1), prob @ np.arange(6), atol=1e-9)
    return result.reshape(-1, 10)


def data():
    from features14 import development

    dev, truth, models = load_forecasts()
    d, h, r, y = development()
    np.testing.assert_array_equal(y[: len(dev)], truth)
    t, link = targets(d, h, r)
    full = (h[:, -1, :, 5] > 0).all(1)
    ids = np.flatnonzero(full)
    testids = ids[ids < len(dev)]
    lost = (t[ids, :, 1] == 0).reshape(-1, 2, 5)
    linked = link[ids] >= 0
    state, move = inputs(h[ids], r[ids])
    splits = []
    for fold in range(8):
        train, test = partition(d, fold)
        tr = np.flatnonzero(np.isin(ids, train) & linked)
        assert np.isin(link[ids[tr]], train).all()
        splits.append((tr, np.flatnonzero(np.isin(ids, test))))
    np.testing.assert_array_equal(np.sort(np.concatenate([te for _, te in splits])), np.arange(len(testids)))
    endpoint = update(
        construct(models["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2)
    )[testids].astype(float)
    team = endpoint[:, :3].copy()
    team /= team.sum(1, keepdims=True)
    players = np.mean(
        [
            np.load(DEST / f"{k}-players-strong.npy")[testids].astype(float)
            for k in ("permutation", "repeatpermutation")
        ],
        0,
    )
    players /= players.sum(2, keepdims=True)
    reference, prior = reconcile(players, np.ones(players.shape[:2], bool), team)
    p = players[:, :, 0]
    return (
        dev,
        truth,
        testids,
        lost,
        state,
        move,
        splits,
        endpoint,
        team,
        prior,
        reference,
        p,
        link[testids] >= 0,
        t[testids, :, 1],
    )


def main():
    dev, _, testids, lost, state, move, splits, _, team, prior, reference, p, obs, labels = data()
    frame = dev.iloc[testids[obs]]
    w = weights(frame)
    target = labels[obs]
    assert (target >= 0).all()

    def loss(prob):
        q = prob[obs]
        return dict(
            status=((q[:, :, 0] - (target == 0)) ** 2).mean(1),
            player=((q - np.eye(5)[target]) ** 2).sum(2).mean(1),
            log=-np.log(np.take_along_axis(q, target[:, :, None], 2)).mean((1, 2)),
        )

    results = {"reference": loss(reference)}
    odds, prob = counts(p, team, prior)
    np.testing.assert_allclose(allocate(odds, prob), reference[:, :, 0], atol=1e-8)

    def actual_probability(logits):
        # Only for scoring. Each team's exact observed subset given the observed count.
        actual = (target == 0).reshape(-1, 2, 5)
        scores = logits[obs] @ MASK.T
        same = actual.sum(2, keepdims=True) == GROUP
        partition = logsumexp(np.where(same, scores, -np.inf), axis=2)
        return np.exp((logits[obs] * actual).sum(2) - partition)

    ref_prob = actual_probability(odds)
    results["reference"]["subset_log"] = -np.log(ref_prob).sum(1)

    def evaluate(mode, logits, share):
        adjusted = reference.copy()
        adjusted[:, :, 0] = (1 - share) * reference[:, :, 0] + share * allocate(logits, prob)
        adjusted[:, :, 1:] *= ((1 - adjusted[:, :, 0]) / (1 - reference[:, :, 0]))[:, :, None]
        assert (adjusted > 0).all()
        np.testing.assert_allclose(adjusted.sum(2), 1)
        results[mode] = loss(adjusted)
        mixture = (1 - share) * ref_prob + share * actual_probability(logits)
        results[mode]["subset_log"] = -np.log(mixture).sum(1)

    for k in (0.75, 0.9, 1.1, 1.25):
        evaluate(f"scale{k}", k * odds, 1)
    for mode in ("state", "speed", *(f"swap{i}" for i in range(1, 5))):
        x = state
        if mode != "state":
            k = 0 if mode == "speed" else int(mode[-1])
            z = np.roll(move[:, :, ::4].reshape(len(lost), 2, 5, 3), k, axis=2)
            x = np.concatenate([x, z.reshape(len(lost), 10, 3)], 2)
        logits = np.full_like(odds, np.nan)
        for tr, te in splits:
            logits[te] = fit(x, lost, tr, te)
        evaluate(mode, logits, 0.25)
        evaluate(mode + "half", logits, 0.5)
        if mode == "speed":
            for share in (0.1, 1):
                evaluate(f"speed{share}", logits, share)
    rows = []
    for metric in results["reference"]:
        scores = {k: v[metric] for k, v in results.items()}
        scores["rotated"] = np.mean([scores[f"swap{i}"] for i in range(1, 5)], 0)
        scores["rotatedhalf"] = np.mean([scores[f"swap{i}half"] for i in range(1, 5)], 0)
        comparisons = [("reference", k) for k in scores if k != "reference"]
        comparisons.extend([(k, "speed") for k in ("state", "rotated", "scale0.9", "scale1.1")])
        comparisons.extend([(k, "speedhalf") for k in ("statehalf", "rotatedhalf", "scale1.25", "speed")])
        for base, key in comparisons:
            by = pd.Series(w * (scores[base] - scores[key])).groupby(frame.series.to_numpy()).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    metric=metric,
                    control=base,
                    recipe=key,
                    predicted=len(testids),
                    linked=len(frame),
                    reference=w @ scores[base],
                    value=w @ scores[key],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                )
            )
    table = pd.DataFrame(rows)
    ref = pd.read_csv(DEST / "singlemass.csv").query("control=='reference'").set_index("metric")
    np.testing.assert_allclose(
        table.query("recipe=='speed' and control=='reference' and metric!='subset_log'").reference,
        ref.loc[["status", "player", "log"]].reference,
        atol=1e-10,
        rtol=0,
    )
    print(table.query("metric=='log' or recipe=='speed'").round(7).to_string(index=False))
    table.to_csv(DEST / "subsetmass.csv", index=False)


if __name__ == "__main__":
    main()
