"""Separate and combined held win updates for movement and first damage.

No coefficient fitting. Each benchmark update is already a half logit.
On strict direct preplants apply the same fractions from the shared
state model. Score both pools and two core benchmarks. A common series
sign for both benchmarks gives an exploratory max statistic across the
three alternatives tried here. Past experiments remain unadjusted.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from pressmatch16 import compare
from scipy.special import expit, logit


def bank(base, edge, wave, scale):
    mask = (base > 0) & (base < 1)

    def shift(a, b):
        p = base.copy()
        origin = logit(p[mask])
        p[mask] = expit(origin + scale * (a * (logit(edge[mask]) - origin) + b * (logit(wave[mask]) - origin)))
        return p

    return dict(base=base, edge=shift(1, 0), wave=shift(0, 1), both=shift(1, 1))


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    y = dev.win.to_numpy()
    w = weights(dev)
    g = pd.factorize(dev.series)[0]
    assert g.max() == 15
    rows = []
    effects = []
    comparisons = [("edge", "base"), ("wave", "base"), ("both", "base"), ("both", "edge"), ("both", "wave")]
    for split in ["maps", "teams"]:
        with (
            np.load(OUT / f"edgevalue-{split}-benchmark-local.npz") as a,
            np.load(OUT / f"startvalue-{split}-benchmark-local.npz") as b,
        ):
            np.testing.assert_allclose(a["base"], b["base"], atol=1e-12)
            pred = bank(a["base"], a["edge"], b["wave"], 1)
            np.testing.assert_allclose(pred["edge"], a["edge"])
            np.testing.assert_allclose(pred["wave"], b["wave"])
        for row in report(dev, split, pred, comparisons):
            rows.append(dict(pool="core", **row))
            if row["ref"] == "base":
                gain = (pred["base"] - y) ** 2 - (pred[row["model"]] - y) ** 2
                effects.append(np.bincount(g, w * gain))
    matrix = np.array(effects).T
    signs = 2 * ((np.arange(2**16)[:, None] >> np.arange(16)) & 1) - 1
    null = abs(signs @ (matrix / np.linalg.norm(matrix, axis=0)))
    for row, value in zip([r for r in rows if r["ref"] == "base"], null[-1], strict=True):
        row["family"] = (null.max(1) >= value - 1e-12).mean()
    with np.load(OUT / "edgevalue-strict-local.npz") as a, np.load(OUT / "startvalue-strict-local.npz") as b:
        r = a["r"]
        np.testing.assert_array_equal(r, b["r"])
        np.testing.assert_allclose(a["base"], b["base"], atol=1e-11, rtol=0)
        pred = bank(a["base"], a["edge"], b["wave"], 0.5)
    for key, m in dict(both=r >= 0, core=r < len(dev), extra=r >= len(dev)).items():
        f = d.iloc[r[m]]
        for k, ref in comparisons:
            rows.append(
                dict(
                    split="strict",
                    pool=key,
                    model=k,
                    ref=ref,
                    **compare(f, f.win.to_numpy(), pred[ref][m], pred[k][m], weights(f)),
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "edgeblend.csv", index=False)
    print(df.query("ref=='base'").iloc[:, :15].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
