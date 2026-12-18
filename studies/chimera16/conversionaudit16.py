"""Sensitivity of development corrections to repeated sampling and series composition."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    for name, groups in [
        ("econerror", ["adv_awp", "adv_premium", "adv_gear", "adv_awp_held", "adv_awp_stowed"]),
        ("saveerror", ["slack", "label_check"]),
    ]:
        df = pd.read_csv(OUT / f"{name}.csv")
        keep = df.group.isin(groups)
        if name == "econerror":
            keep &= df.phase.eq("all")
        df[keep].to_csv(OUT / f"{name}-summary.csv", index=False)
    d = load_forecasts()[0]
    w = weights(d)
    y = d.win.to_numpy()
    rows = []
    for split in ("maps", "teams"):
        pred = np.load(OUT / f"conversion-{split}-local.npz")
        ref = pred["ref"].astype(float)
        for name in ("awp", "fire", "current", "current_awp", "instant_awp"):
            p = pred[name].astype(float)
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            changed = abs(ref - p) > 1e-8
            ix = np.flatnonzero(changed)
            first = (
                d.iloc[ix]
                .assign(pos=ix)
                .sort_values("seconds")
                .drop_duplicates(["series", "demo", "round"])
                .pos.to_numpy()
            )

            def loss(z):
                return -np.log(np.where(y, z, 1 - z).clip(1e-7, 1))

            gain = (ref - y) ** 2 - (p - y) ** 2
            row = dict(
                split=split,
                model=name,
                log_gain=w @ (loss(ref) - loss(p)),
                rounds=len(first),
                first_changed_gain=gain[first].mean(),
            )
            for col in ("series", "map"):
                vals = [np.average(gain, weights=w * d[col].ne(v).to_numpy()) for v in d[col].unique()]
                row[col + "_min"] = min(vals)
                row[col + "_max"] = max(vals)
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "conversionaudit.csv", index=False)


if __name__ == "__main__":
    main()
