"""One alert per occlusion and endpoint. Predictions for the
next sampled frame or half-second damage and death windows."""

import numpy as np
import pandas as pd
from crocoiteaxinitecast16 import FILE as CAST
from crocoiteaxinitereturn16 import FILE, sample
from crocoitebondscore16 import OUT


def main():
    z = sample()
    rows = []
    with np.load(FILE) as a, np.load(CAST) as c, np.load(OUT / "popfire-local.npz") as f:
        h = a["h"]
        j = a["j"]
        y = a["y"]
        i = a["s"][a["q"]]
        u = c["u"][h]
        v = c["v"][h]
        now = z["t"][i] + c["off"][h, j]
        r, t, src, dst, gun, kind, hp = f["events"].T

        def first(mask):
            ok = (src >= 0) & (dst >= 0) & (gun == 1) & mask
            keys = np.sort((100 * r[ok].astype(np.int64) + src[ok] * 10 + dst[ok]) * 10**7 + t[ok])
            ref = (100 * z["r"][i].astype(np.int64) + u * 10 + v) * 10**7 + now
            return np.r_[keys, 10**18][np.searchsorted(keys, ref, "right")] - ref

        hit = first((kind == 0) & (hp > 0))
        kill = first(kind == 1)
        np.testing.assert_array_equal(hit <= 32, y[:, 2])
        np.testing.assert_array_equal(kill <= 32, y[:, 4])
        for split in ("strict", "teams", "maps"):
            for mode in ("full", "base", "mute"):
                p = a[split + "_" + mode]
                for col, name, lag in ((0, "sight", np.full(len(h), 8)), (2, "hit", hit), (4, "kill", kill)):
                    for cut in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
                        chosen = np.flatnonzero(p[:, col] >= cut)
                        if not len(chosen):
                            continue
                        take = chosen[np.unique(h[chosen], return_index=True)[1]]
                        yes = take[y[take, col] > 0]
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                event=name,
                                cut=cut,
                                episodes=len(c["q"]),
                                alerts=len(take),
                                coverage=len(take) / len(c["q"]),
                                forecast=p[take, col].mean(),
                                precision=len(yes) / len(take),
                                false_alarm=len(take) - len(yes),
                                lead=np.median(lag[yes]) / 64 if len(yes) else np.nan,
                                early=(lag[yes] >= 16).sum(),
                            )
                        )
                        if (split, mode, name, cut) == ("strict", "full", "hit", 0.3):
                            for k in [*yes[:3], *take[y[take, col] == 0][:3]]:
                                print(
                                    h[k],
                                    c["q"][h[k]],
                                    j[k],
                                    p[k, col],
                                    hit[k],
                                    kill[k],
                                    np.flatnonzero(c["truth"][h[k]]),
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteaxinitereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
