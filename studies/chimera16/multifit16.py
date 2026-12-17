"""Test historical pair counts, target switching and convergence for future multi-target damage."""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from order16 import context
from reliability16 import score
from sklearn.linear_model import LogisticRegression

# isort: split
from firstweight15 import interval
from swing15 import weights


def inputs(d, h):
    _, full, _ = context(d, h)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:] > 0
    counts = []
    patterns = []
    for side in range(2):
        own = slice(5 * side, 5 * side + 5)
        other = slice(5 * (1 - side), 5 * (1 - side) + 5)
        hits = past[:, :, own, other]
        links = hits.any(1)
        count = links.sum((1, 2))
        counts.extend([count, count == 1, count == 2, count > 2])
        single = (count == 2) & (links.any(2).sum(1) == 1)
        converge = (count == 2) & (links.any(1).sum(1) == 1)
        assert not (single & converge).any()
        times = np.arange(4)[None, :, None]
        first = np.where(hits.any(2), times, 4).min(1)
        last = np.where(hits.any(2), times, -1).max(1)
        ordered = single & (np.where(last < 0, 4, last).min(1) < np.where(first == 4, -1, first).max(1))
        patterns.extend([single, converge, ordered])
    x = np.column_stack([full, *counts])
    return dict(full=full, counts=x, patterns=np.column_stack([x, *patterns]))


def main():
    dev, _, _ = load_forecasts()
    d, h, _, _ = development()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    recipes = inputs(d, h)
    alive = (h[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    valid = alive[:, ::-1] >= 2
    with np.load(OUT / "outcomes-local.npz") as cache:
        y = (cache["damage"] > 0).any(1).reshape(-1, 2, 5).sum(2)[:, ::-1] >= 2
    assert not (y & ~valid).any()
    np.testing.assert_array_equal(y[:n].sum(0), [741, 1079])
    w = weights(dev)
    rows = []
    for split in ("teams", "maps"):
        p = {key: np.full((n, 2), np.nan) for key in recipes}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not np.intersect1d(tr, te).size
            for side in range(2):
                train = tr[valid[tr, side]]
                for key, x in recipes.items():
                    model = LogisticRegression(C=1, max_iter=300).fit(x[train], y[train, side])
                    p[key][te, side] = model.predict_proba(x[te])[:, 1] * valid[te, side]
        for value in p.values():
            assert np.isfinite(value).all() and not value[~valid[:n]].any()
        for recipe, control in (("counts", "full"), ("patterns", "counts"), ("patterns", "full")):
            for tag, idx in (("T", [0]), ("CT", [1]), ("pooled", [0, 1])):
                target = y[:n, idx].astype(float)
                pred = p[recipe][:, idx]
                old = ((p[control][:, idx] - target) ** 2).mean(1)
                new = ((pred - target) ** 2).mean(1)
                metrics = score(pred.ravel(), target.ravel(), np.repeat(w / len(idx), len(idx)))
                np.testing.assert_allclose(w @ new, metrics["brier"], atol=1e-12)
                rows.append(
                    dict(
                        split=split,
                        side=tag,
                        recipe=recipe,
                        control=control,
                        windows=n,
                        hits=int(target.sum()),
                        reference=w @ old,
                        **metrics,
                        **interval(dev, w, old - new),
                    )
                )
    t = pd.DataFrame(rows)
    np.testing.assert_allclose(t.reference - t.brier, t.gain, atol=1e-12)
    print(
        t[
            [
                "split",
                "side",
                "recipe",
                "control",
                "reference",
                "brier",
                "auc",
                "ece",
                "gain",
                "lower",
                "upper",
                "improved",
            ]
        ]
        .round(7)
        .to_string(index=False)
    )
    t.to_csv(OUT / "multifit.csv", index=False)


if __name__ == "__main__":
    main()
