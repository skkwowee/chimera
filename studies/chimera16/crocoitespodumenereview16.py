"""First replay flag and lead to first contact or death at each cut."""

import numpy as np
import pandas as pd
from crocoitespodumenecompare16 import FILE, NET, OUT, models, sample


def timing(z, a):
    q, j, u, s = a["q"], a["j"], a["u"], a["s"]
    with np.load(OUT / "popfire-local.npz") as b:
        rnd, t, src, dst, gun, kind, hp = b["events"].T
    ref = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + z["t"][s[q]] + 32 + 32 * j

    def lag(k, actor):
        k = k & (actor >= 0)
        keys = np.sort((100 * rnd[k].astype(np.int64) + actor[k]) * 10**7 + t[k])
        return np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref

    incoming = lag((kind == 1) | ((kind == 0) & (hp > 0)), dst)
    outgoing = lag((gun == 1) & (src // 5 != dst // 5) & (dst >= 0) & ((kind == 1) | ((kind == 0) & (hp > 0))), src)
    lead = np.minimum(incoming, outgoing)
    return lead


def main():
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        q, j, u, y = a["q"], a["j"], a["u"], a["y"]
        lead = timing(z, a)
        fight = y[:, 7] > 0
        n = len(np.unique(q))
        print("event vs endpoint", np.sum((lead <= 32) != fight), flush=True)
        for split in ("strict", "teams", "maps"):
            pp = models(a, b, split)
            for mode in ("pool", "full", "flat", "ind_full", "direct", "mute"):
                p = pp.get(mode)
                risk = 1 - p[:, 4] if mode != "direct" else b[split + "_direct"][:, 7]
                for cut in (0.4, 0.6, 0.75, 0.9):
                    ix = np.flatnonzero(risk >= cut)
                    ix = ix[np.lexsort((u[ix], -risk[ix], j[ix], q[ix]))]
                    ix = ix[np.unique(q[ix], return_index=True)[1]]
                    hit = ix[fight[ix]]
                    timed = hit[lead[hit] <= 32]
                    safe, traded, lost, scrap, quiet = y[ix, :5].sum(0).astype(int)
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            hits=len(hit),
                            false_alerts=quiet,
                            forecast=risk[ix].mean(),
                            observed=fight[ix].mean(),
                            safe=safe,
                            traded=traded,
                            lost=lost,
                            scrap=scrap,
                            timed=len(timed),
                            median_seconds=np.median(lead[timed]) / 64,
                            lead250=(lead[timed] >= 16).sum(),
                        )
                    )
                    if split == "strict" and mode == "pool" and cut == 0.75:
                        for col in range(5):
                            for h in ix[y[ix, col] == 1][:2]:
                                print(col, q[h], u[h], 32 + 32 * j[h], p[h].round(3), lead[h], y[h, 11])
    pd.DataFrame(rows).to_csv(OUT / "crocoitespodumenereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
