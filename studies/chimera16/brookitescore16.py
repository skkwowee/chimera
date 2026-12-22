"""Brookite. Who enters view and who does damage after the pause?

Sum squared errors across the indicated edges plus an explicit null.
Primary is pair versus direct, first damaged opponent of the first
shooter within the quiet duo. Screen forecasts need no subsequent shot.
Same is a double event with fractional tie weights multiplied. Before
is trained with a shorter observation rule for visibility, so only the
unchanged gun outcomes are compared across those two models. Series
resampling holds forecasts fixed. Overlapping development reads only.
"""

import numpy as np
import pandas as pd
from anatasescore16 import brier, data, masks, read, record
from brookitenet16 import OUT, SPLIT, TEST, path, target


def evaluate(z, y, q):
    n = len(q)
    label = z["label"]
    weight = z["weights"]
    sight = q[:, :, 29:44].reshape(n, 2, 5, 3)
    pair = q[:, :, 44:49]
    same = q[:, :, 49:54]
    seen = sight.sum(-1)
    true = y.sum(-1)
    both = true * weight

    def full(a, b):
        return brier(a.reshape(n, -1), b.reshape(n, -1))

    out = dict(
        sight=full(seen, true),
        interval=full(sight, y),
        early=full(sight[..., 0], y[..., 0]),
        late=full(sight[..., 2], y[..., 2]),
        any_view=full(seen.sum((1, 2)), true.sum((1, 2))) / 2,
        time=brier(sight.sum((1, 2)), y.sum((1, 2))),
        listener=brier(seen.sum(2), true.sum(2)),
        opponent=brier(seen.sum(1), true.sum(1)),
        same=full(same, both),
        pair=full(pair, weight),
        fire=brier(q[:, :, 0], label[:, :, 0]),
        clean=brier(q[:, :, 3], label[:, :, 3]),
        warning=brier(q[:, :, 4], label[:, :, 4]),
        damage=brier(pair.sum(2), weight.sum(2)),
    )
    refs = {
        name: dict(pair=full(q[:, :, j : j + 5], weight), damage=brier(q[:, :, j : j + 5].sum(2), weight.sum(2)))
        for name, j in [("direct", 54), ("tree", 14), ("linear_head", 19)]
    }
    refs["independent"] = dict(same=full(seen * pair, both))
    return out, refs


def main():
    z = data()
    labels = target(z)
    scope = masks(z)
    small = {k: scope[k] for k in ("all", "first")}
    rows = []
    for s in SPLIT:
        current, refs = evaluate(z, labels["screen"], read(z, s, "screen", path))
        for k, values in refs.items():
            record(rows, z, s, "screen", k, current, values, small)
        before, other = evaluate(z, labels["before"], read(z, s, "before", path))
        record(rows, z, s, "before", "direct", before, other["direct"], small)
        record(
            rows,
            z,
            s,
            "screen",
            "before",
            current,
            {k: before[k] for k in ("pair", "damage", "fire", "clean", "warning")},
            small,
        )
        if s == "strict":
            for k in TEST:
                alt = evaluate(z, labels["screen"], read(z, s, k, path))[0]
                record(rows, z, s, "screen", k, current, alt, scope if k in ("still", "veil", "nodir") else small)
                if k == "flat":
                    a = read(z, s, k, path)
                    np.testing.assert_allclose(a[:, :, 44:49], a[:, :, 54:], atol=0.0002)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "brookitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and model=='screen' and ref=='direct' and task=='pair'").to_string(index=False))


if __name__ == "__main__":
    main()
