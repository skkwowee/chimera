"""Who threatens whom? Evaluate unconditional first-ranked danger
and retain only the earliest alert per opening for replay counts."""

import numpy as np
import pandas as pd
from crocoiteflashten16 import FILE as OLD
from crocoiteflashten16 import NAMES, development, g, k, m, sample
from crocoiteflashvalue16 import clocks, score, units
from crocoitestridethreat16 import FILE


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(OLD) as old:
        s, h, q, u, y, i = [f[k] for k in ("s", "h", "q", "u", "y", "i")]
        np.testing.assert_array_equal(y[:, :7], old["y"])
        b, r, masks = clocks(z, s, h)
        rr = r[q]
        ok = masks["all"][q]
        duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
        outside = ok & ~duel
        plan = units(b, rr, dict(all=ok, outside=outside, duel=duel & ok))
        stamp = z["t"][s[q]] + h[q]
        key = (100 * z["r"][s[q]].astype(np.int64) + u) * 10**7 + stamp
        log = k.events()["dead"]
        lag = np.append(log, 10**17)[np.searchsorted(log, key + 1)] - key
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            bank["old"] = old[split + "_full"]
            loss = {k: (v[:, :7] - y[:, :7]) ** 2 for k, v in bank.items()}
            score(rows, d, plan, split, "player", loss, NAMES, "full")
            loss = {k: (v[:, 7:8] - y[:, 7:8]) ** 2 for k, v in bank.items() if v.shape[1] > 7}
            score(rows, d, plan, split, "source", loss, ["rank1"], "full")
            for mode in ("full", "none", "wrong"):
                p = bank[mode][:, 7]
                for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                    sel = np.flatnonzero(outside & (p >= cut))
                    if not len(sel):
                        continue
                    order = sel[np.lexsort((u[sel], -p[sel], h[q[sel]], rr[sel]))]
                    pick = order[np.unique(rr[order], return_index=True)[1]]
                    good = pick[y[pick, 7] > 0]
                    rows.append(
                        dict(
                            panel="alerts",
                            split=split,
                            scope="outside",
                            design=mode,
                            endpoint="rank1",
                            cut=cut,
                            n=len(pick),
                            hits=len(good),
                            death=y[pick, 0].sum(),
                            forecast=p[pick].mean(),
                            eligible=np.unique(rr[outside]).size,
                            lead=np.median(lag[good]) / 64 if len(good) else np.nan,
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.3:
                        for a in (good, pick[y[pick, 0] == 0], pick[(y[pick, 0] > 0) & (y[pick, 7] == 0)]):
                            if len(a):
                                j = a[0]
                                print(
                                    d.iloc[z["r"][s[q[j]]]][["demo", "round"]].tolist(),
                                    stamp[j],
                                    u[j],
                                    i[j],
                                    p[j],
                                    lag[j],
                                    y[j],
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitestridesource.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
