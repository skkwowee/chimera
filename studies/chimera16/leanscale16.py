"""Exploratory scale sensitivity on both development benchmarks.

Reuse only held logit changes. No prediction model is fitted here.
The 0.75 comparison was chosen after examining the sweep. Compare
seven variants at six scales in each of two overlapping splits with
one common series sign vector. Max absolute self-normalized statistic
over 84 contrasts gives a conditional search diagnostic only. It assumes
series independence and symmetry and omits all earlier feature searches.
The reference for this diagnostic is the frozen pre-pressure candidate.
"""

import numpy as np
import pandas as pd
from gaplift16 import references
from history16 import OUT, load_forecasts
from leanclock16 import report, weights
from scipy.special import expit, logit


def main():
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    g = pd.factorize(dev.series)[0]
    assert g.max() == 15
    allrows = []
    vectors = []
    for split in ["maps", "teams"]:
        with np.load(OUT / f"leanforce-{split}-local.npz") as z:
            p = z["base"]
            fixed = {k: z[k] for k in ["choice", "count", "skilled", "continuous", "mixed", "discount"]}
        keep = references(split, y, w)
        np.testing.assert_array_equal(p, keep["candidate"])
        adjust = (p > 0) & (p < 1)
        adjust &= np.load(OUT / "leanclock-local.npz")["pre"][: len(p)]
        origin = logit(p[adjust])
        shift = {k: logit(v[adjust]) - origin for k, v in fixed.items()}
        shift["blend"] = 0.5 * (shift["count"] + shift["skilled"])
        for scale in [0.25, 0.5, 0.75, 1.0, 1.25, 1.5]:
            scores = dict(base=p, retained=keep["retained"], prior=fixed["continuous"])
            for k, z in shift.items():
                q = p.copy()
                q[adjust] = expit(origin + 2 * scale * z)
                np.testing.assert_array_equal(q[~adjust], p[~adjust])
                if scale == 0.5 and k != "blend":
                    np.testing.assert_allclose(q, fixed[k], atol=1e-14)
                scores[k] = q
            pairs = [(k, "base") for k in shift]
            if scale in [0.5, 0.75]:
                pairs.extend((k, ctrl) for k in ("blend", "count", "choice") for ctrl in ("prior", "retained"))
            for row in report(dev, split, scores, pairs):
                row["scale"] = scale
                allrows.append(row)
                if row["ref"] == "base":
                    v = scores[row["model"]]
                    vectors.append(np.bincount(g, w * ((p - y) ** 2 - (v - y) ** 2)))
    assert len(vectors) == 84
    z = np.array(vectors).T
    signs = 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1) - 1
    null = np.abs(signs @ (z / np.linalg.norm(z, axis=0)))
    top = null.max(1)
    j = 0
    for row in allrows:
        if row["ref"] == "base":
            row["family"] = (top >= null[-1, j] - 1e-12).mean()
            j += 1
    df = pd.DataFrame(allrows)
    df.to_csv(OUT / "leanscale.csv", index=False)
    print(df.query("scale==.75 and model in ['blend','count']").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
