"""Inspect confidence by predicted state and adjust only conditional movement probabilities."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkfine15 import partial
from reconcile15 import reconcile
from sixscene15 import update
from sklearn.metrics import average_precision_score
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets

STATES = ("inactive", "stationary", "closing", "widening", "other")


def scores(p, y, w):
    top = p.argmax(1)
    hit = top == y
    conf = p.max(1)
    bins = np.minimum((10 * conf).astype(int), 9)

    def gap(index):
        return np.abs(np.bincount(index, weights=w * (hit - conf))).sum()

    return dict(
        accuracy=w @ hit,
        confidence=w @ conf,
        gap=gap(bins),
        topgap=gap(10 * top + bins),
        brier=w @ np.square(p - np.eye(5)[y]).sum(1),
        logloss=-w @ np.log(p[np.arange(len(p)), y].clip(1e-12)),
    )


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(y, labels[: len(y)])
    t, idx = targets(frame, h, r)
    active = h[: len(y), -1, :, 5] > 0
    linked = idx[: len(y)] >= 0
    p = np.mean(
        [np.load(DEST / f"{k}-players-strong.npy").astype(float) for k in ("permutation", "repeatpermutation")], axis=0
    )
    target = update(construct(m["candidate"])["both"], partial()[:, :, [0, 2]].sum(2))[:, :3]
    adj, _ = reconcile(p, active, target / target.sum(1, keepdims=True))
    i, j = np.where(active[linked])
    truth = t[: len(y), :, 1][linked][i, j]
    assert (truth >= 0).all()
    prob = adj[linked][i, j]
    w = weights(d[linked])[i] / active[linked].sum(1)[i]
    np.testing.assert_allclose(w.sum(), 1)
    group = d[linked].series.to_numpy()[i]
    error = np.square(prob - np.eye(5)[truth]).sum(1)
    np.testing.assert_allclose(
        w @ error, pd.read_csv(DEST / "reconcile_loss.csv").query("recipe=='strong_adjusted'").player.item()
    )
    rows = []
    details = []
    confusion = []
    for temperature in (1.0, 0.85, 0.95, 1.05, 1.15):
        q = prob.copy()
        movement = q[:, 1:] ** (1 / temperature)
        q[:, 1:] = movement / movement.sum(1, keepdims=True) * (1 - q[:, :1])
        np.testing.assert_allclose(q.sum(1), 1)
        delta = error - np.square(q - np.eye(5)[truth]).sum(1)
        gains = pd.Series(delta * w).groupby(group).sum() * 16
        assert len(gains) == 16
        lo, hi = np.quantile(np.random.default_rng(1515).choice(gains.to_numpy(), (20000, 16)).mean(1), [0.025, 0.975])
        rows.append(
            dict(
                temperature=temperature,
                **scores(q, truth, w),
                gain=gains.mean(),
                improved=(gains > 1e-12).sum(),
                lower=lo,
                upper=hi,
            )
        )
        if temperature == 1:
            for k, state in enumerate(STATES):
                mask = q.argmax(1) == k
                hit = (truth == k) & mask
                actual = truth == k
                ranks = 1 + (q > q[:, k, None]).sum(1)
                for j, label in enumerate(STATES):
                    mass = w[actual & (q.argmax(1) == j)].sum()
                    confusion.append(dict(observed=state, predicted=label, mass=mass, fraction=mass / w[actual].sum()))
                wt = w[mask] / w[mask].sum()
                details.append(
                    dict(
                        state=state,
                        ap=average_precision_score(actual, q[:, k], sample_weight=w),
                        top_two=w[actual & (ranks <= 2)].sum() / w[actual].sum(),
                        instances=mask.sum(),
                        mass=w[mask].sum(),
                        prevalence=w[truth == k].sum(),
                        mean=w @ q[:, k],
                        recall=w[hit].sum() / w[truth == k].sum(),
                        **scores(q[mask], truth[mask], wt),
                    )
                )
    matrix = pd.DataFrame(confusion)
    np.testing.assert_allclose(matrix.groupby("observed").fraction.sum(), 1)
    matrix.to_csv(DEST / "playercal_confusion.csv", index=False)
    for name, table in [("grid", pd.DataFrame(rows)), ("states", pd.DataFrame(details))]:
        table.to_csv(DEST / f"playercal_{name}.csv", index=False)
        print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
