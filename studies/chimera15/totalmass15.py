"""Preserve the distribution of total losses while allowing team direction to change."""

from itertools import product

import numpy as np
import pandas as pd
from scipy.special import logsumexp, softmax
from subsetmass15 import BLOCKS, counts, data, fit
from swing15 import DEST, weights

MASK = np.array(list(product([0.0, 1.0], repeat=10)))
BLOCK = [MASK[MASK.sum(1) == i] for i in range(11)]
K = np.arange(6)[:, None] + np.arange(6)[None, :]
D = np.sign(np.arange(6)[None, :] - np.arange(6)[:, None]) + 1


def redistribute(logits, pair):
    parts = np.stack([logsumexp(logits @ m.T, axis=2) for m in BLOCKS], 2)
    scores = parts[:, 0, :, None] + parts[:, 1, None, :]
    result = np.zeros_like(pair)
    for k in range(11):
        use = k == K
        result[:, use] = softmax(scores[:, use], axis=1) * pair[:, use].sum(1, keepdims=True)
    np.testing.assert_allclose(
        result.reshape(-1, 36) @ np.eye(11)[K.ravel()], pair.reshape(-1, 36) @ np.eye(11)[K.ravel()], atol=1e-10
    )
    return result


def check():
    rng = np.random.default_rng(1515)
    score = rng.normal(size=(3, 2, 5))
    pair = softmax(rng.normal(size=(3, 36)), axis=1).reshape(-1, 6, 6)
    brute = np.zeros_like(pair)
    for count, mask in enumerate(BLOCK):
        mass = pair[:, count == K].sum(1, keepdims=True)
        values = softmax(score.reshape(3, 10) @ mask.T, axis=1) * mass
        for j, (a, b) in enumerate(mask.reshape(-1, 2, 5).sum(2).astype(int)):
            brute[:, a, b] += values[:, j]
    np.testing.assert_allclose(brute, redistribute(score, pair), rtol=0, atol=1e-10)
    print("Verified against all 1024 patterns")


def main():
    dev, truth, ids, lost, state, move, splits, endpoint, team, prior, _, p, obs, labels = data()
    odds, pair = counts(p, team, prior, True)
    result = {"reference": endpoint}
    count_results = {"reference": pair}

    def add(key, logits):
        proposal = redistribute(logits, pair)
        new = 0.75 * pair + 0.25 * proposal
        count_results[key] = new
        outcome = new.reshape(-1, 36) @ np.eye(3)[D.ravel()]
        out = endpoint.copy()
        out[:, :3] = out[:, :3].sum(1, keepdims=True) * outcome
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-6)
        result[key] = out
        direction = out[:, [0, 2]] / out[:, [0, 2]].sum(1, keepdims=True)
        fixed = endpoint.copy()
        fixed[:, [0, 2]] = endpoint[:, [0, 2]].sum(1, keepdims=True) * direction
        result[key + "_direction"] = fixed

    add("prior", odds)
    for mode in ("state", "speed", *(f"swap{i}" for i in range(1, 5))):
        x = state
        if mode != "state":
            k = 0 if mode == "speed" else int(mode[-1])
            z = np.roll(move[:, :, ::4].reshape(len(lost), 2, 5, 3), k, axis=2)
            x = np.concatenate([x, z.reshape(len(lost), 10, 3)], 2)
        logits = np.full_like(odds, np.nan)
        for tr, te in splits:
            logits[te] = fit(x, lost, tr, te, BLOCK)
        add(mode, logits)
    rows = []
    y = truth[ids]
    for task, use in [("endpoint", np.ones(len(ids), bool)), ("direction", np.isin(y, [0, 2])), ("count", obs)]:
        frame = dev.iloc[ids[use]]
        w = weights(frame)
        if task == "count":
            idx = (labels[obs] == 0).reshape(-1, 2, 5).sum(2)
            loss = {k: -np.log(a[obs][np.arange(len(idx)), idx[:, 0], idx[:, 1]]) for k, a in count_results.items()}
        elif task == "direction":
            loss = {
                k: (a[use, 2] / a[use][:, [0, 2]].sum(1) - (y[use] == 2)) ** 2
                for k, a in result.items()
                if not k.endswith("_direction")
            }
        else:
            loss = {k: ((a - np.eye(5)[y]) ** 2).sum(1) for k, a in result.items()}
        for suffix in ["", "_direction"] if task == "endpoint" else [""]:
            loss["rotated" + suffix] = np.mean([loss[f"swap{i}" + suffix] for i in range(1, 5)], 0)
            for base, key in [("reference", k + suffix) for k in ("prior", "state", "speed", "rotated")] + [
                ("rotated" + suffix, "speed" + suffix),
                ("state" + suffix, "speed" + suffix),
            ]:
                by = pd.Series(w * (loss[base] - loss[key])).groupby(frame.series.to_numpy()).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        task=task,
                        control=base,
                        recipe=key,
                        windows=len(frame),
                        reference=w @ loss[base],
                        value=w @ loss[key],
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.query("control=='reference'").round(6).to_string(index=False))
    table.to_csv(DEST / "totalmass.csv", index=False)


if __name__ == "__main__":
    check()
    main()
