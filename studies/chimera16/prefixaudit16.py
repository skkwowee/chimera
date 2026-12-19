"""Compare cached decay vs flat updates on freeze_combined, development only.

Positive gains favor decay. Preserve original relative weights within each
map for equal-map scores, or within surviving observations for omissions.
No refits. Count wrong predictions clipped to zero likelihood before flooring.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    y = d.win.to_numpy()
    w = weights(d)
    allrows = np.ones(len(d), bool)
    mass = pd.Series(w).groupby(d["map"].to_numpy()).transform("sum").to_numpy()
    equal = w / mass / d["map"].nunique()
    np.testing.assert_allclose(equal.sum(), 1)
    check = pd.read_csv(OUT / "prefixmix.csv")
    rows = []
    for split in ("teams", "maps"):
        combined = np.load(OUT / f"phasepatch-{split}-local.npz")["combined"]
        freeze = np.load(OUT / f"freezescore-{split}-local.npz")
        ref = np.clip(combined + 0.5 * (freeze["freeze_weapons"] - freeze["both"]), 0, 1)
        base = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        fits = np.load(OUT / f"prefixfit-{split}-local.npz")
        values = []
        for fit in ("flat", "decay"):
            p = np.clip(ref + 0.5 * (fits[fit] - base), 0, 1)
            loss = (p - y) ** 2
            correct = np.where(y, p, 1 - p)
            expected = check.query("split==@split and reference=='combined' and freeze and fit==@fit").brier.iloc[0]
            np.testing.assert_allclose(w @ loss, expected, atol=1e-10, rtol=0)
            values.append(
                np.stack([loss, -np.log(correct.clip(min=1e-7)), -np.log(correct.clip(min=1e-4)), correct == 0])
            )
        flat, decay = values
        gain = flat - decay
        slices = [("overall", "all", allrows, w), ("equal_map", "all", allrows, equal)]
        for key in ("map", "series"):
            groups = d[key].to_numpy()
            contributions = pd.Series(gain[0] * w).groupby(groups).sum()
            for k in contributions.index:
                slices.append((key, str(k), groups == k, w))
                slices.append(("omit_" + key, str(k), groups != k, w))
            best = contributions.nlargest(2).index
            slices.append(("omit_top2_" + key, "+".join(map(str, best)), ~np.isin(groups, best), w))
        for scope, label, mask, ww in slices:
            wt = ww[mask]
            norm = wt / wt.sum()
            a = flat[:, mask] @ norm
            b = decay[:, mask] @ norm
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    label=label,
                    windows=mask.sum(),
                    mass=wt.sum(),
                    flat=a[0],
                    decay=b[0],
                    gain=a[0] - b[0],
                    contribution=gain[0, mask] @ wt,
                    flat_logloss=a[1],
                    decay_logloss=b[1],
                    logloss_gain=a[1] - b[1],
                    logloss_gain_floor4=a[2] - b[2],
                    zero_flat=int(flat[3, mask].sum()),
                    zero_decay=int(decay[3, mask].sum()),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "prefixaudit.csv", index=False)


if __name__ == "__main__":
    main()
