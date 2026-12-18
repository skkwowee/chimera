"""Compare step onsets to nearby quiet movement with similar pre-event angle and motion."""

import numpy as np
import pandas as pd
from history16 import OUT
from scipy.spatial import cKDTree


def main():
    z = pd.read_pickle(OUT / "steporient-local.pkl")
    rows = []
    for key, mask in [("prior", z.hidden), ("blocked", z.stays), ("quiet", z.stays & z.nofire)]:
        for area, band in [("inside", z.distance <= 1100), ("outside", z.distance > 1100)]:
            g = z[mask & band].reset_index(drop=True)
            fields = ["angle", "distance", "height", "source", "listener", "pre"]
            x = g[fields].to_numpy() / np.array([15, 200, 125, 50, 50, 20])
            src = np.flatnonzero(g.step)
            alt = np.flatnonzero(~g.step)
            dist, idx = cKDTree(x[alt]).query(x[src], k=64)
            j = alt[idx]
            valid = (g.ct.to_numpy()[src, None] == g.ct.to_numpy()[j]) & (
                g.series.to_numpy()[src, None] != g.series.to_numpy()[j]
            )
            for bound in [1, 2]:
                ok = (dist <= bound) & valid
                use = ok.any(1)
                a = g.iloc[src[use]].reset_index(drop=True)
                b = g.iloc[j[use, ok.argmax(1)[use]]].reset_index(drop=True)
                assert len(a) and (a.series != b.series).all()
                r = dict(
                    scope=key,
                    region=area,
                    limit=bound,
                    events=len(a),
                    controls=g.iloc[j[use, ok.argmax(1)[use]]].index.nunique(),
                    series=a.series.nunique(),
                )
                for field in fields + ["early", "middle", "late", "post", "gain"]:
                    r[field] = a[field].mean()
                    r["ref_" + field] = b[field].mean()
                delta = a.post - b.post
                by = delta.groupby(a.series).mean().to_numpy()
                r["positive"] = (by > 0).sum()
                r["mean_series"] = by.mean()
                r["median_series"] = np.median(by)
                rows.append(r)
    pd.DataFrame(rows).to_csv(OUT / "stepmatch.csv", index=False)


if __name__ == "__main__":
    main()
