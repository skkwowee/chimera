"""First large expected HP drop for a player who fired in the preceding half-second, evaluated in HP.
Sampled lead is an upper bound on the threshold crossing time."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancenet16 import GRID
from crocoiteeuclasechainmass16 import FILE as MASS
from crocoiteeuclasefiregate16 import FILE, HISTORY, NET, OUT, forecasts
from crocoitephenakiteroll16 import RAW


def main():
    rows = []
    bins = []
    with (
        np.load(FILE) as a,
        np.load(NET) as f,
        np.load(HISTORY) as h,
        np.load(GRID) as g,
        np.load(MASS) as m,
        np.load(RAW) as w,
    ):
        t, u = a["t"], a["u"]
        q, j = a["q"][t], a["j"][t]
        truth = np.rint(100 * a["actual"][t, u])
        start = m["hp"][:, 0]
        changes = start[:, None] - w["x"][q[:, None], 4 * j[:, None] + np.arange(1, 9), u[:, None], 5]
        np.testing.assert_array_equal(truth, changes[:, -1])
        kill, dead, trade = g["y"][:, [0, 1, 6]].T
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp, shot = forecasts(a, g, f, h, key)
            for mode, forecast in pp.items():
                p = 100 * forecast[t, u]
                order = np.lexsort((u, -p, j, q))
                order = order[shot[order]]
                for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30), (30, 40), (40, 60), (60, 101)):
                    ix = shot & (p >= lo) & (p < hi)
                    if ix.any():
                        bins.append(
                            dict(
                                split=split,
                                mode=mode,
                                lo=lo,
                                hi=hi,
                                n=ix.sum(),
                                forecast=p[ix].mean(),
                                observed=truth[ix].mean(),
                                death=dead[ix].mean(),
                                thirty=(truth[ix] >= 30).mean(),
                            )
                        )
                for cut in (20, 30, 40, 50):
                    ids = order[p[order] >= cut]
                    if not len(ids):
                        continue
                    ids = ids[np.unique(q[ids], return_index=True)[1]]
                    hit = ids[truth[ids] >= cut]
                    miss = ids[truth[ids] < cut]
                    lag = ((changes[hit] >= cut).argmax(1) + 1) / 8
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ids),
                            coverage=len(ids) / n,
                            hits=len(hit),
                            false_alerts=len(miss),
                            zero=(truth[miss] == 0).sum(),
                            forecast=p[ids].mean(),
                            observed=truth[ids].mean(),
                            dead=dead[ids].sum(),
                            kill=kill[ids].sum(),
                            trade=trade[ids].sum(),
                            median_seconds=np.median(lag) if len(lag) else np.nan,
                            over_half=(lag > 0.5).sum(),
                        )
                    )
                    if split == "strict" and mode == "hybrid" and cut == 30:
                        for group in (hit[lag > 0.5], hit[trade[hit] > 0], miss[truth[miss] == 0]):
                            for i in group[:2]:
                                print(
                                    q[i],
                                    j[i],
                                    u[i],
                                    p[i],
                                    changes[i],
                                    100 * pp["noshot"][t[i], u[i]],
                                    kill[i],
                                    dead[i],
                                    trade[i],
                                )
    for label, table in (("watch", rows), ("bins", bins)):
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasefire" + label + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
