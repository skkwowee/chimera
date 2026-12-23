"""First spectator risk alert per opening with event-clock lead."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT
from crocoitephenakiteroll16 import FILE, sample


def main():
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(OUT / "popfire-local.npz") as b:
        rnd, t, src, dst, gun, kind, hp = b["events"].T
        q, j, u, s = a["q"], a["j"], a["u"], a["s"]
        k = (kind == 1) & (dst >= 0)
        keys = np.sort((100 * rnd[k].astype(np.int64) + dst[k]) * 10**7 + t[k])
        ref = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + z["t"][s[q]] + 32 + 32 * j
        lag = np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref
        died = a["y"][:, 1] > 0
        np.testing.assert_array_equal(died, lag <= 32)
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "silent", "wrong", "direct"):
                p = a[split + "_" + mode][:, 1]
                for cut in (0.1, 0.2, 0.3, 0.4):
                    ix = np.flatnonzero(p >= cut)
                    ix = ix[np.lexsort((u[ix], -p[ix], j[ix], q[ix]))]
                    ix = ix[np.unique(q[ix], return_index=True)[1]]
                    hits = ix[died[ix]]
                    miss = ix[~died[ix]]
                    y = a["y"]
                    fight = (y[:, 0] > 0) | (y[:, 2] > 0)
                    engaged = fight[ix].mean()
                    miss_kill = y[miss, 3].sum()
                    kill_traded = y[miss, 5].sum()
                    miss_fight = fight[miss].sum()
                    later = ((lag[miss] > 32) & (lag[miss] <= 64)).sum()
                    rows.append(
                        dict(
                            engaged=engaged,
                            miss_fight=miss_fight,
                            miss_kill=miss_kill,
                            kill_traded=kill_traded,
                            later_death=later,
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            hits=len(hits),
                            false_alerts=len(ix) - len(hits),
                            forecast=p[ix].mean(),
                            observed=died[ix].mean(),
                            median_seconds=np.median(lag[hits]) / 64,
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.3:
                        for subset in (hits, ix[~died[ix]]):
                            for h in subset[:3]:
                                print(q[h], u[h], 32 + 32 * j[h], p[h], lag[h], a["y"][h])
    pd.DataFrame(rows).to_csv(OUT / "crocoitephenakitereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
