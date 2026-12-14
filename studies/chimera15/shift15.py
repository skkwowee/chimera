"""Audit matched six-seed ensembles with and without map exclusions."""

import numpy as np
import pandas as pd
from checkroles15 import contrasts
from compare15 import data
from mapscene15 import MODES
from sixscene15 import predictions
from swing15 import DEST, weights


def main():
    d, y, _, valid = data()
    w = weights(d)
    rows = []
    metrics = []
    paired = []
    for k in MODES:
        prefix = {"shortxyz": "mapshort", "xyz": "mapcontext"}.get(k, "transfer")
        direct = np.concatenate([np.load(DEST / f"{v}-{k}.npy") for v in (prefix, "maprepeat")])[:, valid]
        scene = np.concatenate([np.load(DEST / f"{v}-{k}.npy") for v in ("mapscene", "mapsceneagain")])[
            :, :, [0, 2]
        ].sum(2)[:, valid]
        models = {"direct": direct, "scene": scene, "quarter": 0.75 * direct + 0.25 * scene}
        estimates = {key: a.mean(0) for key, a in models.items()}
        paired.append(contrasts(d, y, estimates, "direct").assign(inputs=k))
        if k == "full":
            models["team_scene"] = predictions()[:, valid]
        for name, a in models.items():
            assert a.shape == (6, len(y)) and np.all((a >= 0) & (a <= 1))
            p = a.mean(0)
            sd = a.std(0)
            band = np.minimum((p * 10).astype(int), 9)
            gap = sum(abs(w[band == j] @ (p - y)[band == j]) for j in range(10))
            metrics.append(dict(inputs=k, model=name, brier=w @ (p - y) ** 2, mean=w @ p, gap=gap, spread=w @ sd))
            # Compare high and low disagreement within each forecast decile.
            high = np.zeros(len(d), bool)
            for j in np.unique(band):
                take = band == j
                high[take] = sd[take] > np.median(sd[take])
            for flag in [False, True]:
                take = high == flag
                wt = w[take] / w[take].sum()
                rows.append(
                    dict(
                        inputs=k,
                        model=name,
                        high=flag,
                        windows=take.sum(),
                        mass=w[take].sum(),
                        spread=wt @ sd[take],
                        brier=wt @ (p[take] - y[take]) ** 2,
                        forecast=wt @ p[take],
                        observed=wt @ y[take],
                    )
                )
    table = pd.DataFrame(metrics)
    results = pd.concat(paired, ignore_index=True)
    detail = pd.DataFrame(rows)
    np.testing.assert_allclose(detail.groupby(["inputs", "model"]).mass.sum(), 1)
    for key, df in [("metrics", table), ("paired", results), ("spread", detail)]:
        df.to_csv(DEST / f"shift_{key}.csv", index=False)
    print(table.round(6).to_string(index=False))
    print(detail.query("inputs=='full'").round(5).to_string(index=False))
    print(
        results.query("recipe=='quarter'")[["inputs", "gain", "lower", "upper", "improved"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
