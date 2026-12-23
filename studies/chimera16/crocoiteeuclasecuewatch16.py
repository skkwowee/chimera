"""Spectator-only death risk near recorded steps. Lead uses sampled HP."""

import numpy as np
import pandas as pd
from crocoiteeuclasecuecontrol16 import CLOCK, FILE, GRID, NET, OUT, SOURCE, SPLITS, masks, predictions
from crocoitephenakiteroll16 import RAW


def main():
    rows = []
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(CLOCK) as c,
        np.load(NET) as f,
        np.load(SOURCE) as new,
        np.load(RAW) as r,
    ):
        flags, _ = masks(a, b)
        q, j, u = b["q"], b["j"], b["u"]
        n = len(np.unique(q))
        y = b["y"]
        death = r["x"][q[:, None], 4 * j[:, None] + np.arange(1, 9), u[:, None], 5] == 0
        np.testing.assert_array_equal(death[:, -1], y[:, 1])
        lag = 8 * (1 + death.argmax(1))
        for split in SPLITS:
            pp = predictions(f, c, new, split + "_")
            for mode in ("foot", "clean", "rich", "sham"):
                risk = pp[mode][:, 1]
                order = np.lexsort((u, -risk, j, q))
                for scope in ("near", "hidden", "own"):
                    for cut in (0.10, 0.20, 0.30):
                        ix = order[flags[scope][order] & (risk[order] >= cut)]
                        if not len(ix):
                            continue
                        ix = ix[np.unique(q[ix], return_index=True)[1]]
                        hit = ix[y[ix, 1] > 0]
                        miss = ix[y[ix, 1] == 0]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                scope=scope,
                                cut=cut,
                                n=n,
                                alerts=len(ix),
                                coverage=len(ix) / n,
                                hits=len(hit),
                                false_alerts=len(miss),
                                forecast=risk[ix].mean(),
                                observed=y[ix, 1].mean(),
                                median_upper_seconds=np.median(lag[hit]) / 64 if len(hit) else np.nan,
                                lead_half=(lag[hit] > 32).sum(),
                                kills=y[ix, 0].sum(),
                                traded_kills=y[ix, 6].sum(),
                                kill_survive=y[miss, 0].sum(),
                            )
                        )
                        if split == "strict" and mode == "clean" and scope == "hidden" and cut == 0.2:
                            for i in np.r_[hit[:3], miss[:3]]:
                                print(risk[i], pp["foot"][i, 1], lag[i] if y[i, 1] else 0, y[i, 0], y[i, 6])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecuewatch.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
