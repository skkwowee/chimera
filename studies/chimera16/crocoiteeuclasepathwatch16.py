"""Flag the highest-scoring initially unseen opposing pair, once per opening."""

import numpy as np
import pandas as pd
from crocoiteeuclasepathpair16 import FILE, OUT, sample


def main():
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(OUT / "popfire-local.npz") as b:
        q, j, u, v, s = a["q"], a["j"], a["u"], a["v"], a["s"]
        key = (4 * q + j) * 100 + 10 * u + v
        flip = np.searchsorted(key, (4 * q + j) * 100 + 10 * v + u)
        rnd, t, src, dst, gun, kind, hp = b["events"].T
        legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (((kind == 0) & (hp > 0)) | (kind == 1))
        keys = np.sort((rnd[legal].astype(np.int64) * 100 + src[legal] * 10 + dst[legal]) * 10**7 + t[legal])
        ref = (z["r"][s[q]].astype(np.int64) * 100 + u * 10 + v) * 10**7 + z["t"][s[q]] + 32 * (j + 1)
        hit = np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref
        lag = np.minimum(hit, hit[flip])
        np.testing.assert_array_equal(lag <= 64, a["y"][:, 0])
        n = len(np.unique(q))
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "freeze", "quick", "direct"):
                p = a[split + "_" + mode][:, 0]
                risk = (p + p[flip]) / 2
                for cut in (0.1, 0.25, 0.4, 0.6):
                    ix = np.flatnonzero(a["blind"] & (u < v) & (risk >= cut))
                    if not len(ix):
                        continue
                    ix = ix[np.lexsort((v[ix], u[ix], -risk[ix], j[ix], q[ix]))]
                    ix = ix[np.unique(q[ix], return_index=True)[1]]
                    yes = ix[lag[ix] <= 64]
                    rows.append(
                        dict(
                            split=split,
                            mode=mode,
                            cut=cut,
                            n=n,
                            alerts=len(ix),
                            coverage=len(ix) / n,
                            hits=len(yes),
                            false_alerts=len(ix) - len(yes),
                            forecast=risk[ix].mean(),
                            observed=len(yes) / len(ix),
                            median_seconds=np.median(lag[yes]) / 64 if len(yes) else np.nan,
                            late=(lag[yes] > 32).sum(),
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.4:
                        for group in (yes, ix[lag[ix] > 64]):
                            for h in group[:3]:
                                print(q[h], u[h], v[h], j[h], risk[h], lag[h], a["y"][h])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepathwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
