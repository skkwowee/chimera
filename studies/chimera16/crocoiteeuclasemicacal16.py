"""Calibration decomposition at the forecast landmark. Bin by the unmodified
probability, preserving case mix across post-kill interventions."""

import numpy as np
import pandas as pd
from crocoiteeuclaseindigolinks16 import labels
from crocoiteeuclaseindigoscore16 import load
from crocoiteeuclasemicamark16 import FILE, OUT, SPLITS


def main():
    b, z, d, _ = load()
    trade, streak, times, plan, tie = labels(b, z)
    seen = (b["x"][..., 10] * b["mask"]).any((1, 2))
    second = times[:, 1] <= 128
    rows = []
    with np.load(FILE) as a:
        for split in SPLITS:
            p = a[split + "_plain"][:, -1, 0]
            buckets = np.digitize(p, [0.005, 0.02, 0.05, 0.12, 0.25])
            for scope, ok in dict(all=~tie, open=~tie & seen, hidden=~tie & ~seen).items():
                for h in range(6):
                    idx = ok & (buckets == h)
                    if not idx.any():
                        continue
                    for mode in ("plain", "share", "double", "fast"):
                        v = a[split + "_" + mode][idx, -1]
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                bin=h,
                                mode=mode,
                                n=idx.sum(),
                                expected=v[:, 0].sum(),
                                observed=trade[idx].sum(),
                                expected_second=v[:, 3].sum(),
                                second=second[idx].sum(),
                                expected_given=(v[second[idx], 0] / v[second[idx], 3].clip(min=1e-12)).sum(),
                                streak=streak[idx].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasemicacal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
