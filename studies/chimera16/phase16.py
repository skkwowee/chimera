"""Attribute the winner Brier gap to predeclared objective and roster states."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from reliability16 import score

# isort: split
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    now = h[: len(dev), -1]
    planted = now[:, 0, 13].astype(bool)
    live = (now[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    diff = live[:, 0] - live[:, 1]
    phase = np.select(
        [planted, live.sum(1) == 10, diff == 0, diff > 0], ["planted", "ten", "equal", "T_more"], default="CT_more"
    )
    rows = []
    y = dev.win.to_numpy()
    for split in ("teams", "maps"):
        pred = {"base": np.load(OUT / f"bridge-{split}-local.npz")["base"]}
        for k in ("concept", "relative", "exchange", "timing"):
            pred[k] = np.load(OUT / f"{k}-{split}-person.npy").mean(0)
        for weighting, w in [("round", weights(dev)), ("visit", np.full(len(dev), 1 / len(dev)))]:
            for name, p in pred.items():
                gap = (p - y) ** 2 - (pred["base"] - y) ** 2
                total = 0
                for tag in np.unique(phase):
                    take = phase == tag
                    mass = w[take].sum()
                    wt = w[take] / mass
                    stats = score(p[take], y[take], wt)
                    contribution = w[take] @ gap[take]
                    total += contribution
                    rows.append(
                        dict(
                            split=split,
                            weighting=weighting,
                            model=name,
                            phase=tag,
                            windows=take.sum(),
                            series=dev.series[take].nunique(),
                            mass=mass,
                            brier=stats["brier"],
                            observed=stats["observed"],
                            predicted=stats["predicted"],
                            bias=stats["predicted"] - stats["observed"],
                            ece=stats["ece"],
                            gap=wt @ gap[take],
                            contribution=contribution,
                        )
                    )
                np.testing.assert_allclose(total, w @ gap, atol=1e-10)
    out = pd.DataFrame(rows)
    assert len(out) == 100 and np.isfinite(out.select_dtypes("number")).all().all()
    by = out.groupby(["split", "weighting", "model"])
    np.testing.assert_allclose(by.mass.sum(), 1)
    assert (by.windows.sum() == len(dev)).all()
    np.testing.assert_allclose(out.mass * out.gap, out.contribution, atol=1e-10)
    for split in ["teams", "maps"]:
        for model in ["concept", "relative", "exchange", "timing"]:
            table = pd.read_csv(OUT / f"{model}.csv")
            ref = table[(table.split == split) & (table["sample"] == "all")].brier.iloc[0]
            t = out[(out.split == split) & (out.weighting == "round") & (out.model == model)]
            np.testing.assert_allclose(t.mass @ t.brier, ref, atol=1e-9)
    print(out[(out.weighting == "round") & out.model.isin(["base", "concept"])].round(5).to_string(index=False))
    out.to_csv(OUT / "phase.csv", index=False)


if __name__ == "__main__":
    main()
