"""Compare recent behavior with matched teammate histories given current geometry."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from subsetmass15 import GROUP, MASK, allocate, counts, data, fit
from swing15 import DEST, weights


def blocks(h, r, active=None):
    now = h[:, -1]
    xyz = now[:, :, :3]
    dist = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=3)
    if active is not None:
        dist = np.where(active[:, None, :], dist, np.inf)
    side = np.arange(10) // 5
    same = side[:, None] == side[None, :]
    geom = []
    for mask in (same & ~np.eye(10, dtype=bool), ~same):
        d = np.sort(np.where(mask, dist, np.inf), axis=2)
        geom.extend(
            [
                np.log1p(np.where(np.isfinite(d[:, :, 0]), d[:, :, 0], 5000)),
                np.log1p(np.where(np.isfinite(d[:, :, 1]), d[:, :, 1], 5000)),
                np.exp(-d / 500).sum(2),
            ]
        )
    geometry = np.stack(geom, axis=2)
    hp = []
    turn = []
    position = []
    for lag in (2, 4, 10):
        prev = h[:, -1 - lag]
        hp.append((prev[:, :, 5] - now[:, :, 5]).clip(min=0))
        turn.extend([abs((now[:, :, 3] - prev[:, :, 3] + 180) % 360 - 180), abs(now[:, :, 4] - prev[:, :, 4])])
        position.extend([np.linalg.norm(xyz - prev[:, :, :3], axis=2), xyz[:, :, 2] - prev[:, :, 2]])
        position.extend(r[:, -1, :, j] - r[:, -1 - lag, :, j] for j in (0, 2))
    return geometry, {
        key: np.stack(value, axis=2) for key, value in [("health", hp), ("turn", turn), ("motion", position)]
    }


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

    from features14 import development

    _, h, r, _ = development()
    ids = np.flatnonzero((h[:, -1, :, 5] > 0).all(1))
    np.testing.assert_array_equal(ids[: len(testids)], testids)
    assert len(ids) == len(lost)
    geom, extra = blocks(h[ids].astype(float), r[ids].astype(float))
    base = np.concatenate([state, move[:, :, ::4]], 2)
    fixed = np.concatenate([base, geom], 2)
    extra["all"] = np.concatenate(list(extra.values()), 2)

    def test(name, x):
        assert np.isfinite(x).all()
        logits = np.full_like(odds, np.nan)
        for tr, te in splits:
            logits[te] = fit(x, lost, tr, te)
        evaluate(name, logits, 0.5)

    test("speed", base)
    test("geometry", fixed)
    for key, v in extra.items():
        for k in range(5):
            z = np.roll(v.reshape(len(ids), 2, 5, -1), k, axis=2).reshape(v.shape)
            test(key + str(k), np.concatenate([fixed, z], 2))
    rows = []
    for metric in results["reference"]:
        scores = {k: v[metric] for k, v in results.items()}
        pairs = [("speed", "geometry"), ("reference", "geometry")]
        for key in extra:
            scores[key + "rotated"] = np.mean([scores[key + str(k)] for k in range(1, 5)], 0)
            pairs.extend([(c, key + "0") for c in ("reference", "speed", "geometry", key + "rotated")])
        for base, key in pairs:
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

    ref = pd.read_csv(DEST / "subsetmass.csv").query("control=='reference' and recipe=='speedhalf'").set_index("metric")
    actual = table.query("control=='speed' and recipe=='geometry'").set_index("metric")
    np.testing.assert_allclose(actual.reference, ref.loc[actual.index].value, atol=1e-9, rtol=0)
    print(table.query("metric=='log'").round(7).to_string(index=False))
    table.to_csv(DEST / "subsetcontext.csv", index=False)


if __name__ == "__main__":
    main()
