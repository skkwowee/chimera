"""First actor flagged for a kill followed by a return gun death."""

import numpy as np
import pandas as pd
from crocoiteeuclaseechoreturn16 import FILE, GRID, OUT, TIME, TRADE, development, rates, risks, sample


def main():
    rows = []
    d = development()[0]
    z = sample()
    with (
        np.load(TIME) as f,
        np.load(TRADE) as p,
        np.load(GRID) as b,
        np.load(FILE) as a,
        np.load(OUT / "popfire-local.npz") as e,
    ):
        q, j, u = b["q"], b["j"], b["u"]
        n = len(np.unique(q))
        i = b["s"][q]
        clock = (100 * z["r"][i].astype(np.int64) + u) * 10**7 + z["t"][i] + 32 * (1 + j)
        rnd, t, src, dst, gun, kind, _ = e["events"].T
        k = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (kind == 1) & (gun == 1)
        stream = np.sort((100 * rnd[k].astype(np.int64) + dst[k]) * 10**7 + t[k])
        kill = b["kill"]
        after = clock + kill.clip(max=64)
        lag = np.r_[stream, 10**18][np.searchsorted(stream, after, "right")] - after
        y = f["y"]
        np.testing.assert_array_equal((kill <= 64) & (lag <= 128), y[:, 6] > 0)
        multi = a["size"][b["t"], u] >= 3
        for split, rate, _ in rates(z, d, b, f):
            pp = risks(f, p, split + "_", rate)
            for mode, col in [
                ("branch", 1),
                ("clock", 1),
                ("clock", 3),
                ("lag", 4),
                ("joint", 6),
                ("view", 6),
                ("joint", 3),
                ("wide", 3),
            ]:
                prob = pp[mode][:, col]
                target = {1: y[:, 6] > 0, 3: f["clock"] == 2, 4: f["lag"] == 1, 6: f["sight"] & (y[:, 2] > 0)}[col]
                order = np.lexsort((u, -prob, j, q))
                for scope, flag in dict(all=q >= 0, multi=multi).items():
                    for cut in (0.02, 0.04, 0.08, 0.12):
                        ids = order[flag[order] & (prob[order] >= cut)]
                        if not len(ids):
                            continue
                        ids = ids[np.unique(q[ids], return_index=True)[1]]
                        hit = ids[target[ids]]
                        safe = ids[(y[ids, 2] > 0) & ~target[ids]]
                        miss = ids[y[ids, 2] == 0]
                        assert len(hit) + len(safe) + len(miss) == len(ids)
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                endpoint={1: "trade", 3: "late", 4: "fast", 6: "exposed"}[col],
                                scope=scope,
                                cut=cut,
                                n=n,
                                alerts=len(ids),
                                coverage=len(ids) / n,
                                forecast=prob[ids].mean(),
                                observed=target[ids].mean(),
                                correct=len(hit),
                                other_kill=len(safe),
                                no_kill=len(miss),
                                false_alerts=len(ids) - len(hit),
                                median_kill=np.median(kill[hit]) / 64 if len(hit) else np.nan,
                                median_reply=np.median(lag[hit]) / 64 if len(hit) and col != 6 else np.nan,
                                lead_half=(kill[hit] > 32).sum(),
                            )
                        )
                        if split == "strict" and scope == "all" and mode in ("clock", "joint") and cut == 0.04:
                            for h in np.r_[hit[:2], safe[:2], miss[:2]]:
                                print(mode, col, prob[h], kill[h].clip(max=256), lag[h].clip(max=256), multi[h])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechowatch.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
