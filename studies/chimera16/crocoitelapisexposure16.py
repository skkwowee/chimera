"""Retrospective sampling audit for late damage and first damage.
Estimate lost observations when reducing the sampling frequency."""

import numpy as np
import pandas as pd
from crocoiteazuriteduel16 import development
from crocoitebondscore16 import score, units
from crocoitelapislabel16 import FILE, OUT, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a:
        s = a["s"]
        r = z["r"][s]
        q = a["q"]
        off = a["off"]
        for endpoint in ("hit", "late", "kill"):
            t = a[endpoint]
            active = t < 999
            start = 64 if endpoint == "late" else 32
            before = (off[None] < t[:, None]) & (off[None] >= start)
            prior = a["look"] & before
            masks = dict(
                all=active,
                new=active & ~a["look"][:, 0],
                first=active & (a["hit"] == t),
                no64=active & ~a["look"][:, 4],
            )
            methods = dict(
                dense=prior,
                one=prior & (off == start),
                half=prior & ((off - start) % 32 == 0),
                quarter=prior & ((off - start) % 16 == 0),
                angle=prior & (a["angle"] <= 15),
                two=prior & np.c_[np.zeros(len(q), bool), prior[:, :-1]],
                line=before & a["line"],
                support=prior & a["support"],
                alone=prior & ~a["reply"] & ~a["guard"],
            )
            observed = {}
            for mode, mask in methods.items():
                lead = np.where(mask, t[:, None] - off, 0).max(1)
                observed[mode] = (lead > 0).astype(float)[:, None]
                for scope, selected in masks.items():
                    correct = selected & (lead > 0)
                    if not selected.any():
                        continue
                    rows.append(
                        dict(
                            endpoint=endpoint,
                            scope=scope,
                            design=mode,
                            n=selected.sum(),
                            found=correct.sum(),
                            fraction=correct.sum() / selected.sum(),
                            median_lead=np.median(lead[correct]) / 64 if correct.any() else np.nan,
                            quarter=((lead >= 16) & selected).sum() / selected.sum(),
                        )
                    )
            if endpoint == "late":
                checks = []
                score(checks, d, units(dict(r=r), q, masks), "development", "sample", observed, ["access"], "dense")
                for row in checks:
                    match = next(
                        x
                        for x in rows
                        if x["endpoint"] == endpoint
                        and x["scope"] == row["scope"]
                        and x["design"] == row["design"].split("_vs_")[0]
                    )
                    for k in ("difference", "series_low", "series_high"):
                        match[k] = row[k]
    pd.DataFrame(rows).to_csv(OUT / "crocoitelapisexposure.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
