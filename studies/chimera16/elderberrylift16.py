"""Elderberry. Forecast named damage beyond the half-second posture.

Valid comparisons use full at-risk rosters at the original forecast.
Include early deaths as null, and score each player only once per clock.
The primary loss compares Link with Matched. Secondary checks ask if
the estimated viewing opportunity and later first damage match.
"""

import numpy as np
import pandas as pd
from elderberrylink16 import MAIN, TEST, after, path
from elderberryscore16 import OUT, SPLITS, brier, compare, development, grade, load, panels, read


def scores(z, v, i, p):
    x = p["extra"].reshape(-1, 10, 17)
    hp = x[:, :, :11]
    fate = x[:, :, 11:16]
    same = x[:, :, 16]
    np.testing.assert_allclose(hp.sum(-1), z["live"][i], atol=2e-6)
    # The final one-hot aggregation uses TF32. Check mass before normalization.
    np.testing.assert_allclose(fate.sum(-1), z["live"][i], atol=1e-3)
    fate = fate / fate.sum(-1, keepdims=True).clip(1e-16)
    np.testing.assert_allclose(fate.sum(-1), z["live"][i], atol=1e-9)
    a = v["after"][i]
    seen = v["aim"][i]
    target = v["state"][i]
    pair = hp[:, :, :10].reshape(-1, 10, 2, 5)
    out = grade(z, v, i, p)
    out.update(
        hit=brier(hp, a, False),
        direction=brier(pair.sum(3), a // 5),
        opponent=brier(pair.sum(2), np.where(a < 10, a % 5, 5)),
        involved=(hp[:, :, 10] - (a == 10)) ** 2,
        same=(same - ((a < 10) & (a % 5 == seen))) ** 2,
        outcome=brier(fate, target, False),
        surviving=(fate[:, :, 1] - (target == 1)) ** 2,
    )
    return out


def main():
    d = development()[0]
    z, v = load()
    v["after"] = after(z, v)[:, :, 0]
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "link", path)
        groups = list(panels(d, z, i))
        a = scores(z, v, i, p)
        for key in MAIN[1:] + (TEST if s == "strict" else ()):
            q = scores(z, v, i, read(z, s, key, path)[1])
            compare(s, key, a, q, groups, rows, ("hit", "direction", "opponent", "same", "outcome", "surviving"))
    pd.DataFrame(rows).to_csv(OUT / "elderberrylift.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
