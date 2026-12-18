"""Interception tests and compact summaries of fixed winner forecasts."""

import pandas as pd
from history16 import OUT
from mutualmotionscore16 import main as score


def compact():
    a = pd.read_csv(OUT / "holdrobust.csv")
    a = a[(a.baseline == "ref") & a.model.isin(["forward", "peer", "older", "control", "hold"])]
    rows = []
    for (split, model), g in a.groupby(["split", "model"]):
        s = g[g.kind == "overall"].iloc[0]
        rows.append(
            dict(
                split=split,
                model=model,
                brier=s.brier,
                ece=s.ece,
                gain=s.gain,
                maps_won=(g[g.kind == "map"].gain > 0).sum(),
                min_omit_map=g[g.kind == "omit_map"].gain.min(),
                min_omit_series=g[g.kind == "omit_series"].gain.min(),
                omit_top5=g[(g.kind == "omit_top_shift") & (g.key.astype(str) == "5")].gain.iloc[0],
                omit_ten_rounds=g[(g.kind == "omit_influential_rounds") & (g.key.astype(str) == "10")].gain.iloc[0],
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "holdsummary.csv", index=False)
    b = pd.read_csv(OUT / "holdcue.csv")
    b = b[
        (b.control == "ref")
        & b.model.isin(["control", "forward", "peer", "older", "hold"])
        & (
            (b.scope == "geometry")
            | (b.scope.isin(["opening", "visible"]) & b.group.isin(["all", "fire", "step", "either", "quiet"]))
        )
    ]
    for _, g in b.groupby(["split", "model"]):
        assert abs(g[g.scope == "geometry"].share.sum() - 1) < 1e-6
    b.to_csv(OUT / "holdgroups.csv", index=False)


if __name__ == "__main__":
    compact()
    score("intercept", ("forward", "static"))
