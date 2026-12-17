"""Reconstruct integrated forecasts and measure leave-one-group sensitivity."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    dev, _, _ = load_forecasts()
    report = pd.read_csv(OUT / "order.csv")
    rows = []
    for split in ("teams", "maps"):
        p = np.load(OUT / f"order-{split}-local.npz")
        for name, ref in (("events", "state"), ("behavior", "geometry")):
            pred = np.clip(p["base"] + np.einsum("ij,ij->i", p["prob"] - p[ref], p["values"]), 0, 1)
            np.testing.assert_allclose(pred, p[name], atol=1e-12, rtol=0)
            result = report[(report.split == split) & (report.recipe == name) & (report.control == "base")].iloc[0]
            frame = dev.assign(old=(dev.win - p["base"]) ** 2, new=(dev.win - pred) ** 2)

            def scores(data):
                return data.groupby(["series", "demo", "round"])[["old", "new"]].mean().groupby(level=0).mean().mean()

            np.testing.assert_allclose(scores(frame), [result.reference, result.brier], atol=1e-12, rtol=0)
            for col in ("series", "map"):
                gains = []
                for value in frame[col].unique():
                    a, b = scores(frame[frame[col] != value])
                    gains.append(a - b)
                rows.append(
                    dict(
                        split=split,
                        recipe=name,
                        omitted=col,
                        groups=len(gains),
                        positive=sum(g > 0 for g in gains),
                        minimum=min(gains),
                        maximum=max(gains),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "ordercheck.csv", index=False)


if __name__ == "__main__":
    main()
