"""Objective timing and calibration. Equal round weight for Briers."""

import numpy as np
import pandas as pd
from crocoitemapcarrier16 import development, e, features, fit, g, m, sample, setup
from crocoitemapclock16 import FILE


def main():
    z = sample()
    d = development()[0]
    b, units, free, lag = setup(z)
    xx = features(d, z)
    y = (lag <= 768).astype(float)
    rows = []
    with np.load(FILE) as f:
        for k in b:
            np.testing.assert_array_equal(f[k], b[k])
        for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
            ps = {k.removeprefix(split + "_"): f[k] for k in f.files if k.startswith(split + "_")}
            ps["linear"] = fit(xx["full"], y, cv)
            ps["linear_free"] = fit(xx["noselect"], y, cv)
            ps["pool"] = (ps["timing"] + ps["linear"]) / 2
            ps["restricted"] = fit(xx["noselect"], y, (cv[0] & free, cv[1]))
            ps["restricted_route"] = fit(xx["route"], y, (cv[0] & free, cv[1]))
            ps["restricted_swap"] = fit(xx["swap"][:, :-1], y, (cv[0] & free, cv[1]))
            for scope, (r, reduce) in units.items():
                meta = d.iloc[r].reset_index(drop=True)
                loss = {
                    k: reduce(((val - y) ** 2)[:, None])
                    for k, val in ps.items()
                    if scope in ("unselected", "first_free") or not k.startswith("restricted")
                }
                for k, v in loss.items():
                    ref = "restricted" if k.startswith("restricted") and k != "restricted" else "timing"
                    if k != ref:
                        g.summarize(rows, meta, "timing", split, scope, k + "_vs_" + ref, ["plant"], v, loss[ref])
            for k, p in ps.items():
                for cut in (0.5, 0.6, 0.7, 0.8):
                    sel = e.first_crossing(b, np.where(free, p, -1), cut)
                    if not len(sel):
                        continue
                    good = sel[y[sel] > 0]
                    late = sel[(lag[sel] > 768) & (lag[sel] <= 1280)]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="unselected",
                            design=k,
                            cut=cut,
                            n=len(sel),
                            eligible=len(units["unselected"][0]),
                            hits=len(good),
                            late20=len(late),
                            forecast=p[sel].mean(),
                            observed=y[sel].mean(),
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitemaptest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
