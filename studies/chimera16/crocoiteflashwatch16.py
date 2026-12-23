"""First crossing per opening among players outside the original duel.
Select by update time, then risk, then slot. Attribution is spectator-only."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE, NAMES, development, g, k, m, sample
from crocoiteflashvalue16 import clocks


def main():
    d = development()[0]
    z = sample()
    rows = []
    log = k.events()
    with np.load(FILE) as f:
        s, h, q, u, y = [f[name] for name in ("s", "h", "q", "u", "y")]
        b, r, masks = clocks(z, s, h)
        duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
        ok = masks["all"][q] & ~duel
        rr = r[q]
        time = h[q]
        stamp = z["t"][s[q]] + time
        key = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + stamp
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("full", "simple", "mute"):
                prob = f[split + "_" + mode]
                for j in (0, 3, 4, 5):
                    p = prob[:, j]
                    v = log["dead" if j == 4 else NAMES[j]]
                    lag = np.append(v, 10**17)[np.searchsorted(v, key + 1)] - key
                    eligible = np.unique(rr[ok]).size
                    possible = np.unique(rr[ok & (y[:, j] > 0)]).size
                    for cut in (0.1, 0.2, 0.3, 0.5, 0.7):
                        z0 = np.flatnonzero(ok & (p >= cut))
                        if not len(z0):
                            continue
                        ids = z0[np.lexsort((u[z0], -p[z0], time[z0], rr[z0]))]
                        pick = ids[np.unique(rr[ids], return_index=True)[1]]
                        good = pick[y[pick, j] > 0]
                        assert (lag[good] <= (32 if j >= 4 else 128)).all()
                        rows.append(
                            dict(
                                split=split,
                                design=mode,
                                endpoint=NAMES[j],
                                cut=cut,
                                n=len(pick),
                                hits=len(good),
                                eligible=eligible,
                                possible=possible,
                                forecast=p[pick].mean(),
                                lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                            )
                        )
                        if split == "strict" and mode == "full" and j == 3 and cut == 0.3:
                            for flag in (True, False):
                                sel = pick[(y[pick, j] > 0) == flag]
                                if not len(sel):
                                    continue
                                a = sel[0]
                                print(
                                    d.iloc[z["r"][s[q[a]]]][["demo", "round"]].tolist(),
                                    stamp[a],
                                    u[a],
                                    p[a],
                                    flag,
                                    lag[a],
                                    y[a],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
