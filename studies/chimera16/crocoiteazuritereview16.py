"""Highest scoring opposing pair in each opening. Only spectator replay.
Lead is to actual kill for kill alarms or the fixed sample for sight."""

import numpy as np
import pandas as pd
from crocoiteazuriteaudit16 import FILE, OUT, development, sample, top


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(OUT / "popfire-local.npz") as f:
        q = a["q"]
        u, v = a["u"], a["v"]
        s = a["s"][q]
        r, t, src, dst, gun, kind, _ = f["events"].T
        ok = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 1)
        keys = np.sort((100 * r[ok].astype(np.int64) + 10 * src[ok] + dst[ok]) * 10**7 + t[ok])
        ref = (100 * z["r"][s].astype(np.int64) + 10 * u + v) * 10**7 + z["t"][s] + 32
        lag = (np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref) / 64
        y = a["y"]
        np.testing.assert_array_equal(lag <= np.minimum(2, (z["remaining"][s] - 32) / 64), y[:, 6])
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "base", "mute"):
                p = a[split + "_" + mode]
                for name, mask in (("all", q >= 0), ("unseen", ~a["visible"])):
                    for col, event in ((0, "sight"), (6, "kill"), (2, "alone")):
                        ix = top(p[:, col], q, mask)
                        for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65):
                            j = ix[p[ix, col] >= cut]
                            if not len(j):
                                continue
                            hit = j[y[j, col] > 0]
                            if not len(hit):
                                continue
                            rows.append(
                                dict(
                                    split=split,
                                    mode=mode,
                                    scope=name,
                                    event=event,
                                    cut=cut,
                                    total=len(ix),
                                    alerts=len(j),
                                    coverage=len(j) / len(ix),
                                    forecast=p[j, col].mean(),
                                    precision=len(hit) / len(j),
                                    false_alarm=len(j) - len(hit),
                                    lead=np.median(lag[hit]) if col == 6 else 0.5,
                                    traded=y[hit, 7].sum(),
                                    kills=y[hit, 6].sum(),
                                )
                            )
                            if (split, mode, name, event, cut) == ("strict", "full", "unseen", "kill", 0.3):
                                for subset in (hit, j[y[j, col] == 0]):
                                    if len(subset):
                                        k = subset[0]
                                        print(
                                            d.iloc[z["r"][s[k]]][["map", "round"]].to_dict(),
                                            z["t"][s[k]] + 32,
                                            u[k],
                                            v[k],
                                            p[k, col],
                                            lag[k],
                                            y[k],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuritereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
