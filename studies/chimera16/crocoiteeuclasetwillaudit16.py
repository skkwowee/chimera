"""Evaluate the same selected pair alerts with and without nested calibration."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasetwillstate16 import ply, store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    f = read("fit", filament)
    rows = []

    p = read("allocate", ply)
    z = read("cal", store)
    i = p["i"]
    summary = []
    for k, _, _ in forecasts(b, src):
        for cut in [4, 5, 6]:
            prefix = k + str(cut)
            ids = z[prefix + "ids"]
            q = i[ids]
            y = p["y"][ids].astype(float)
            assert len(np.unique(r[q])) == len(ids)
            vals = {}
            for name in ["raw", "bias", "slope", "context"]:
                prob = z[prefix + name].clip(0.001, 0.999)
                vals[name] = np.c_[(prob - y) ** 2, -y * np.log(prob) - (1 - y) * np.log1p(-prob), prob - y]
                for low, high in [(0, 1), (0.0, 0.45), (0.45, 0.55), (0.55, 0.65), (0.65, 1)]:
                    keep = (prob >= low) & (prob < high)
                    if not keep.any():
                        continue
                    summary.append(
                        dict(
                            split=k[:-1],
                            cut=cut / 10,
                            design=name,
                            low=low,
                            high=high,
                            calls=sum(keep),
                            hits=y[keep].sum(),
                            pred=prob[keep].mean(),
                            obs=y[keep].mean(),
                        )
                    )
                if name == "context" and k == "strict_" and cut == 5:
                    for a, j, h0, t in zip(ids, q, prob, y, strict=True):
                        print(r[j], n["tick"][j], p["u"][a], p["v"][a], round(h0, 3), t, f["dt"][j])
            compare(
                rows,
                d,
                r[q],
                q >= 0,
                cut,
                "choice",
                k[:-1],
                vals,
                [("bias", "raw"), ("slope", "raw"), ("context", "raw"), ("context", "bias")],
                ["brier", "logloss", "bias"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillaudit.csv", index=False, float_format="%.10f")
    pd.DataFrame(summary).to_csv(OUT / "crocoiteeuclasetwillbins.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
