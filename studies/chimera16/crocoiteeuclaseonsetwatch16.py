"""First forecast of death while weapon-limited. Spectator-only review."""

import numpy as np
import pandas as pd
from crocoiteeuclaseonsetvalue16 import FILE, GRID, GUN, KIT, NET, OUT, forecasts, labels
from crocoitephenakiteroll16 import RAW


def main():
    rows = []
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(NET) as f,
        np.load(GUN) as g,
        np.load(KIT) as kit,
        np.load(RAW) as r,
    ):
        v = labels(b, kit)
        q, j, u = b["q"], b["j"], b["u"]
        n = len(np.unique(q))
        y = b["y"]
        death = r["x"][q[:, None], 4 * j[:, None] + np.arange(1, 9), u[:, None], 5] == 0
        np.testing.assert_array_equal(death[:, -1], y[:, 1])
        lag = 8 * (1 + death.argmax(1))
        locked = ~v["loaded"] | (v["wait"] > 16)
        for split in ("strict", "teams", "maps"):
            pp = forecasts(a, f, g, split + "_")
            for mode in ("noshot", "combined", "timer", "spray", "clock", "mix"):
                risk = pp[mode][:, 1]
                order = np.lexsort((u, -risk, j, q))
                for scope, flag in dict(
                    all=q >= 0, locked=locked, slowed=v["speed"] < 0.95, hot=v["recoil"] > 0.25
                ).items():
                    for cut in (0.10, 0.20, 0.30, 0.40, 0.50):
                        ix = order[flag[order] & (risk[order] >= cut)]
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
                                trade=y[ix, 6].sum(),
                                kills=y[ix, 0].sum(),
                                shot=(v["lag"][ix] <= 64).sum(),
                            )
                        )
                        if split == "strict" and mode == "combined" and scope == "locked" and cut == 0.2:
                            for group in (hit[lag[hit] > 32], hit, miss):
                                for i in group[:2]:
                                    print(
                                        q[i],
                                        j[i],
                                        u[i],
                                        risk[i],
                                        pp["noshot"][i, 1],
                                        v["role"][i],
                                        v["wait"][i],
                                        v["changed"][i],
                                        v["lag"][i],
                                        lag[i] if y[i, 1] else 0,
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseonsetwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
