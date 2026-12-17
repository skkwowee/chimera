"""Refit the loss-sequence model while holding conditional winner values fixed."""

import numpy as np
from firstrike16 import I, J, design
from history16 import OUT, development, folds, load_forecasts
from order16 import context, sequence
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def recipes(h, state, full):
    k = state.shape[1]
    assert full.shape[1] == k + 28
    variants = {}
    for name, start, stop in (("spot", 4, 8), ("aim", 8, 20), ("contact", 20, 24), ("speed", 24, 28)):
        variants[name] = np.delete(full, slice(k + start, k + stop), axis=1)
    # Rotate each player's aim profile over live targets while preserving its distribution.
    valid, features = design(h)
    x = features["direct"]
    idx = peer_index(h[:, -1, :, 5] > 0)
    a = x[..., 10] * valid
    rotated = np.take_along_axis(a, I * 5 + idx[:, J] % 5, axis=1)
    np.testing.assert_array_equal(np.sort(rotated.reshape(-1, 10, 5), 2), np.sort(a.reshape(-1, 10, 5), 2))
    reverse = rotated[:, J * 5 + I % 5]
    altered = full.copy()
    for pos, v in ((12, rotated * x[..., 1]), (16, rotated * reverse)):
        scores = v.reshape(-1, 2, 25)
        altered[:, k + pos : k + pos + 4] = np.column_stack([scores.max(2), scores.mean(2)])
    variants["rotated"] = altered
    return variants


def main(builder=recipes, profile="orderparts"):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    label = sequence()
    state, full, valid = context(d, h)
    variants = builder(h, state, full)
    for split in ("teams", "maps"):
        results = {}
        for name, x in variants.items():
            p = np.full((n, 8), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                assert not np.intersect1d(tr, te).size
                model = LogisticRegression(C=1, max_iter=300).fit(x[tr], label[tr])
                z = np.zeros((len(te), 8))
                z[:, model.classes_] = model.predict_proba(x[te])
                z *= valid[te]
                p[te] = z / z.sum(1, keepdims=True)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-10)
            results[name] = p
            print(split, name, flush=True)
        np.savez(OUT / f"{profile}-{split}-local.npz", **results)


if __name__ == "__main__":
    main()
