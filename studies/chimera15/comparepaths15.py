"""Paired development comparisons of direct and drift-corrected trajectory training."""

import numpy as np
import pandas as pd
from paths15 import SEEDS
from swing15 import DEST, load_forecasts, weights


def main():
    from candidate15 import construct
    from features14 import development
    from sixscene15 import update

    d, truth, m = load_forecasts()
    base = update(construct(m["candidate"])["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    _, h, _, _ = development()
    full = (h[: len(d), -1, :, 5] > 0).all(1)
    rows = []
    for name in ("paths", "routepaths"):
        raw = pd.read_csv(DEST / f"{name}_trajectory.csv")
        res = pd.read_csv(DEST / f"res{name}_trajectory.csv")
        keys = ["recipe", "seed", "fold"]
        merged = raw.merge(res, on=keys, validate="1:1")
        assert len(merged) == 96
        np.testing.assert_allclose(merged.persistence_x, merged.persistence_y)
        np.testing.assert_array_equal(merged.scenes_x, merged.scenes_y)
        for mode in sorted(merged.recipe.unique()):
            for group, mask in (("all", np.ones(len(d), bool)), ("ten", full)):
                # Difference from saved losses, with the paired probabilities checked against them.
                b = base[mask]
                w = weights(d[mask])

                def loss(prefix, mode, mask, group, b, w):
                    a = np.mean(
                        [np.load(DEST / f"{prefix}-{seed}-{mode}.npy")[0, mask] for seed in SEEDS], axis=0, dtype=float
                    )
                    q = b.copy()
                    q[:, :3] = 0.75 * b[:, :3] + 0.25 * b[:, :3].sum(1, keepdims=True) * a
                    score = ((q - np.eye(5)[truth[mask]]) ** 2).sum(1)
                    df = pd.read_csv(DEST / f"{prefix}_loss.csv")
                    match = df[(df.recipe == mode) & (df.control == "selected") & (df.group == group)]
                    np.testing.assert_allclose(w @ score, match.brier.item(), atol=1e-8)
                    return score

                delta = loss(name, mode, mask, group, b, w) - loss("res" + name, mode, mask, group, b, w)
                by = pd.Series(w * delta).groupby(d.series.to_numpy()[mask]).sum().to_numpy()
                assert len(by) == 16
                lo, hi = np.quantile(np.random.default_rng(1515).choice(by, (20000, 16)).sum(1), [0.025, 0.975])
                rows.append(
                    dict(
                        inputs=name,
                        recipe=mode,
                        group=group,
                        gain=by.sum(),
                        lower=lo,
                        upper=hi,
                        improved=(by > 0).sum(),
                    )
                )
    df = pd.DataFrame(rows)
    print(df.round(6).to_string(index=False))
    df.to_csv(DEST / "drift_team.csv", index=False)


if __name__ == "__main__":
    main()
