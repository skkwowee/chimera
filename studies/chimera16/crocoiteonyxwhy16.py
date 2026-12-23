"""Disjoint retrospective reasons for a missing owner ray.
Priority ordering describes the first failed check, not causality."""

import numpy as np
import pandas as pd
from crocoiteonyxfollow16 import FILE, RAY, development, sample
from crocoiteonyxrank16 import OUT, best


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(RAY) as r:
        i = a["i"]
        q, w = a["q"], a["w"]
        series = d.series.to_numpy()[z["r"][a["s"][q]]]
        for j, k in ((1, 1), (3, 8)):
            p = a["strict_full"][:, k]
            ranked = best(p, i)
            hit = a["y"][ranked, k] > 0
            take = np.bincount(i, weights=a["y"][:, k]) > 0
            flags = [
                ~r["active"][q, j, w, w],
                ~r["wall"][q, j, w, w],
                ~r["line"][q, j, w, w],
                r["blind"][q, j, w, w],
                r["angle"][q, j, w, w] < np.cos(np.pi / 4),
            ]
            status = np.select(flags, ["absent", "geometry", "smoke", "flash", "angle"], default="retained")
            assert not take[status == "retained"].any()
            for label in np.unique(status):
                for scope, mask in (("all", q >= 0), ("new", ~a["backup"])):
                    idx = (status == label) & mask
                    events = idx & take
                    rows.append(
                        dict(
                            horizon=2 if j == 1 else 5,
                            reason=label,
                            scope=scope,
                            lanes=idx.sum(),
                            transfers=events.sum(),
                            correct=hit[idx].sum(),
                            event_series=len(np.unique(series[events])),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonyxwhy.csv", index=False)


if __name__ == "__main__":
    main()
