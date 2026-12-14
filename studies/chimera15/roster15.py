"""Assign known sets of future states to both full rosters without reusing a label."""

import sys
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets

ORDER = np.array(list(permutations(range(5))))


def assign(prob, t):
    n = len(t)
    assert t.shape == (n, 5) and (t >= 0).all()
    p = np.log(prob.astype(float).clip(1e-12, 1))
    scores = np.zeros((n, len(ORDER)))
    duplicate = np.ones_like(scores, dtype=bool)
    for j in range(5):
        label = t[:, ORDER[:, j]]
        duplicate &= label == t[:, j, None]
        scores += p[np.arange(n)[:, None], j, label]
    ties = np.isclose(scores, scores.max(1, keepdims=True), atol=1e-10, rtol=0)
    chance = duplicate.mean(1)
    exact = ties[:, 0] * duplicate.sum(1) / ties.sum(1)
    bits = (scores[:, 0] - logsumexp(scores, axis=1) + np.log(len(ORDER))) / np.log(2)
    assert np.all(exact <= 1) and np.all(bits <= -np.log2(chance) + 1e-8)
    return np.stack([chance, exact, bits], 1)


def check():
    t = np.array([[0, 0, 0, 0, 0], [1, 2, 2, 2, 2], [0, 1, 2, 3, 4]])
    q = assign(np.full((3, 5, 5), 0.2), t)
    np.testing.assert_allclose(q[:, 0], [1, 0.2, 1 / 120])
    np.testing.assert_allclose(q[:, 0], q[:, 1])
    np.testing.assert_allclose(q[:, 2], 0, atol=1e-10)
    np.testing.assert_allclose(assign(np.eye(5)[t], t)[:, 1], 1)


def evaluate(models):
    from features14 import development

    d, y, _ = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    states, _ = targets(frame, h, r)
    active = states[: len(y), :, 1]
    rows = []
    for key, prob in models.items():
        assert prob.shape == (len(y), 10, 5)
        np.testing.assert_allclose(prob.sum(2), 1, atol=1e-6)
        for task, mask in [("all", (active >= 0).all(1)), ("movement", (active > 0).all(1))]:
            truth = active[mask]
            assert (y[mask] < 3).all()
            hits = (prob[mask].argmax(2) == truth).sum(1)
            x = assign(prob[mask, :5], truth[:, :5])
            z = assign(prob[mask, 5:], truth[:, 5:])
            total = x * z
            total[:, 2] = x[:, 2] + z[:, 2]
            subsets = {"all": np.ones(len(x), bool), "both_varied": (x[:, 0] < 1) & (z[:, 0] < 1)}
            if task == "all":
                subsets.update(changed=y[mask] != 1, stable=y[mask] == 1)
            for name, use in subsets.items():
                f = d[mask][use]
                w = weights(f)
                chance, hit, bits = w @ total[use]
                series = pd.Series((total[use, 1] - total[use, 0]) * w).groupby(f.series.to_numpy()).sum()
                rows.append(
                    dict(
                        recipe=key,
                        task=task,
                        subset=name,
                        windows=len(f),
                        series=len(series),
                        direct_count=w @ hits[use],
                        direct_exact=w @ (hits[use] == 10),
                        direct_eight=w @ (hits[use] >= 8),
                        chance=chance,
                        exact=hit,
                        bits=bits,
                        above_chance=(series > 0).sum(),
                    )
                )
    return pd.DataFrame(rows)


def main(keys):
    result = evaluate({k: np.load(DEST / f"fineplayer-players-{k}.npy") for k in keys})
    result.to_csv(DEST / "roster.csv", index=False)
    print(result.round(5).to_string(index=False))


if __name__ == "__main__":
    check()
    main(sys.argv[1:] or ["partial", "shuffle", "marginalstatus", "noaux"])
