"""Measure five-outcome loss if the combined assignment model only updates direction."""

import numpy as np
import pandas as pd
from candidate15 import construct
from integrate15 import offset, summary
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    frame, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(y)], y)
    prior = m["candidate"]
    base = update(construct(prior)["both"], np.load(DEST / "refitfine-partial.npy")[:, :, [0, 2]].sum(2))
    mass = base[:, [0, 2]].sum(1)
    full = (h[: len(y), -1, :, 5] > 0).all(1)
    t = targets(frame, h, r)[0][: len(y), :, 1]
    ten = full & (t > 0).any(1) & np.isin(y, [0, 2])
    assert ten.sum() == 658
    audit = (
        pd.read_csv(DEST / "rotation_comparison.csv")
        .query("block=='six' and recipe=='combined' and control=='current'")
        .set_index("group")
    )
    q = np.load(DEST / "rotation-combined-0.npy").mean(0)
    direction = offset(0.75 * prior["direction"][:, 1].astype(float) + 0.25 * q, 0.15)
    for name, mask in [("all", np.isin(y, [0, 2])), ("ten", ten)]:
        brier = weights(d[mask]) @ (direction[mask] - (y[mask] == 2)) ** 2
        np.testing.assert_allclose(brier, audit.loc[name, "brier"], atol=1e-12)
    rows = []
    # Eligibility is determined only by the current roster. Include all round endings.
    for name, mask in [("all", np.ones(len(d), bool)), ("full", full)]:
        p = base.copy()
        p[mask, 0] = mass[mask] * (1 - direction[mask])
        p[mask, 2] = mass[mask] * direction[mask]
        np.testing.assert_allclose(p[:, 0] + p[:, 2], mass, atol=1e-12)
        np.testing.assert_array_equal(p[:, [1, 3, 4]], base[:, [1, 3, 4]])
        np.testing.assert_array_equal(p[~mask], base[~mask])
        rows.append(summary(d, y, {**prior, "endpoint": base}, p).assign(scope=name, eligible=mask.sum()))
    out = pd.concat(rows)
    print(out.round(7).to_string(index=False))
    out.to_csv(DEST / "rotation_impact.csv", index=False)


if __name__ == "__main__":
    main()
