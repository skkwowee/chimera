"""Tilt each predicted count distribution by the incremental likelihood ratio of player history."""

import numpy as np
import pandas as pd
from subsetcontext15 import blocks
from subsetmass15 import counts, data, fit
from swing15 import DEST, weights
from totalmass15 import BLOCK, D, K, redistribute


def tilt(pair, base, rich):
    ratio = rich.clip(min=1e-30) / base.clip(min=1e-30)
    result = pair * ratio
    for count in range(11):
        a = count == K
        result[:, a] *= pair[:, a].sum(1, keepdims=True) / result[:, a].sum(1, keepdims=True).clip(min=1e-100)
    np.testing.assert_allclose(
        result.reshape(-1, 36) @ np.eye(11)[K.ravel()], pair.reshape(-1, 36) @ np.eye(11)[K.ravel()], atol=1e-10
    )
    return result


def main():
    from features14 import development

    dev, y, ids, lost, state, move, splits, endpoint, team, prior, _, p, obs, labels = data()
    _, h, r, _ = development()
    active = np.flatnonzero((h[:, -1, :, 5] > 0).all(1))
    np.testing.assert_array_equal(active[: len(ids)], ids)
    geom, extra = blocks(h[active].astype(float), r[active].astype(float))
    _, pair = counts(p, team, prior, True)
    np.testing.assert_allclose(tilt(pair, pair, pair), pair, atol=1e-10)

    def proposal(x):
        out = np.full((len(ids), 2, 5), np.nan)
        for tr, te in splits:
            out[te] = fit(x, lost, tr, te, BLOCK)
        return redistribute(out, pair)

    speed = np.concatenate([state, move[:, :, ::4]], 2)
    fixed = np.concatenate([speed, geom], 2)
    geo = proposal(fixed)
    recipes = {
        "reference": pair,
        "geometry": 0.75 * pair + 0.25 * geo,
        "geometry_shift": tilt(pair, proposal(speed), geo),
    }
    for i in range(5):
        hp = np.roll(extra["health"].reshape(len(lost), 2, 5, 3), i, axis=2).reshape(len(lost), 10, 3)
        rich = proposal(np.concatenate([fixed, hp], 2))
        for name, new in [("mix", 0.75 * pair + 0.25 * rich), ("shift", tilt(pair, geo, rich))]:
            recipes[name + str(i)] = new
    losses = {}
    idx = (labels[obs] == 0).reshape(-1, 2, 5).sum(2)
    y = y[ids]
    changed = np.isin(y, [0, 2])
    for key, new in recipes.items():
        out = endpoint.copy()
        out[:, :3] = endpoint[:, :3].sum(1, keepdims=True) * (new.reshape(-1, 36) @ np.eye(3)[D.ravel()])
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
        losses[key] = dict(
            endpoint=((out - np.eye(5)[y]) ** 2).sum(1),
            direction=(out[changed, 2] / out[changed][:, [0, 2]].sum(1) - (y[changed] == 2)) ** 2,
            count=-np.log(new[obs][np.arange(len(idx)), idx[:, 0], idx[:, 1]]),
        )
    rows = []
    for task, mask in [("endpoint", np.ones(len(y), bool)), ("direction", changed), ("count", obs)]:
        scores = {key: value[task] for key, value in losses.items()}
        frame = dev.iloc[ids[mask]]
        w = weights(frame)
        pairs = [("reference", k) for k in ("geometry", "geometry_shift", "mix0", "shift0")] + [("geometry", "mix0")]
        for name in ("mix", "shift"):
            scores[name + "rotated"] = np.mean([scores[name + str(i)] for i in range(1, 5)], 0)
            pairs.append((name + "rotated", name + "0"))
        for base, key in pairs:
            by = pd.Series(w * (scores[base] - scores[key])).groupby(frame.series.to_numpy()).sum().to_numpy()
            assert len(by) == 16
            lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
            rows.append(
                dict(
                    task=task,
                    control=base,
                    recipe=key,
                    windows=len(frame),
                    reference=w @ scores[base],
                    value=w @ scores[key],
                    gain=by.sum(),
                    lower=lo,
                    upper=hi,
                    improved=(by > 0).sum(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(DEST / "contextshift.csv", index=False)


if __name__ == "__main__":
    main()
