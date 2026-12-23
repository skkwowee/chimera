"""Match two currently occluded enemies of the same observer and test subsequent interactions."""

import numpy as np
import pandas as pd
from crocoiteeuclasereedscore16 import score, units
from crocoiteeuclasevergememory16 import load, store
from crocoiteeuclasevergenet16 import OUT, path
from crocoiteflashten16 import k as log


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    times = log.events()["pair"]

    def damage(u, i, j, h):
        tk = z["t"][s[u]].astype(np.int64) + h
        start = (100 * ids[r[u]].astype(np.int64) + 10 * i + j) * 10**7 + tk
        end = start + np.minimum(32, z["remaining"][s[u]] - h)
        return np.searchsorted(times, end, "right") > np.searchsorted(times, start, "right")

    with np.load(store("memory")) as f:
        for h in (16, 32):
            key = str(h) + "_"
            visible = f[key + "logged"]
            before = z["x"][s, np.searchsorted(z["off"], h - 16)]
            pos = before[:, :, :3]
            dist = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
            from crocoiteeuclasequilldata16 import degrees

            origin = degrees(before)
            valid = visible[:, :, :, 0] & a[key + "valid"][:, None, None] & a["ok"][:, None, None]
            shooter = a["killer"][:, None] == np.arange(10)
            valid &= ~shooter[:, None, :] & ~shooter[:, :, None] & (dist < 2000) & (origin < 125)
            respond = f[key + "gain"]
            aim = f[key + "aim"]
            mid = f[key + "mid"]
            for idx, name in enumerate(("line", "ally", "shot", "step", "give"), 1):
                mask = valid.copy()
                if idx > 1:
                    mask &= ~visible[:, :, :, 1]
                if idx > 2:
                    mask &= ~visible[:, :, :, 2]
                if name == "step":
                    mask &= ~(visible[:, :, :, 3] | visible[:, :, :, 5])
                u, i, j = np.where(mask & visible[:, :, :, idx])
                da = np.abs(origin[u, i] - origin[u, i, j, None])
                gap = np.abs(dist[u, i] - dist[u, i, j, None])
                ok = mask[u, i] & ~visible[u, i, :, idx] & (da < 20) & (gap < 400)
                w = np.where(ok, da + gap / 20, np.inf).argmin(1)
                take = ok.any(1)
                assert (w[take] != j[take]).all()
                no_mid = take & ~mid[u, i, j] & ~mid[u, i, w]
                groups = units(
                    dict(r=ids),
                    r[u],
                    dict(
                        all=take,
                        hidden=no_mid,
                        close=no_mid & (da[np.arange(len(w)), w] < 10) & (gap[np.arange(len(w)), w] < 200),
                    ),
                )

                def measure(target, u=u, i=i, h=h, dist=dist, origin=origin, respond=respond, aim=aim):
                    pair = u, i, target
                    return np.c_[
                        dist[pair],
                        origin[pair],
                        respond[pair],
                        respond[pair] > 0.1,
                        aim[pair],
                        damage(u, i, target, h),
                        damage(u, target, i, h),
                        a["y"][u, target],
                    ]

                score(
                    rows,
                    d,
                    groups,
                    "paired",
                    key + name,
                    dict(cue=measure(j), other=measure(w)),
                    ["distance", "angle", "gain", "turn", "focus", "give", "take", "victim"],
                    "other",
                )
                print(h, name, take.sum(), no_mid.sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergepair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
