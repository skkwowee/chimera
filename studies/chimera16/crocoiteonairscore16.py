"""Test held series. Average matched bearings within observer pairs,
then average pairs within round. First alert per round, no future selection."""

import numpy as np
import pandas as pd
from crocoiteonairnet16 import FILE, NAMES, development, g, sample
from crocoiteonairpair16 import OUT, score, units


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f:
        a, u, i, c, y = [f[k] for k in ("a", "u", "i", "c", "y")]
        n = len(a)
        rr, r = np.unique(z["r"][a], return_inverse=True)
        masks = dict(all=a >= 0, close=f["strict"], clean=f["clean"], hit=f["give"], isolated=f["solo"] & f["clean"])
        plan = units(dict(r=rr), r, masks)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): f[k].astype(float) for k in f.files if k.startswith(split + "_")}
            direct = bank.pop("direct")
            loss = {k: ((p - y) ** 2).reshape(2, n, -1).mean(0) for k, p in bank.items()}
            score(rows, d, plan, split, "event", loss, NAMES, "full")
            score(
                rows,
                d,
                plan,
                split,
                "turn",
                dict(full=loss["full"][:, :1], direct=((direct - y[:, :1]) ** 2).reshape(2, n, 1).mean(0)),
                ["turn"],
                "full",
            )
            for name in ("full", "mute", "wrong"):
                p = bank[name][:n, 1]
                for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                    sel = np.flatnonzero(p >= cut)
                    if not len(sel):
                        continue
                    order = sel[np.lexsort((u[sel], -p[sel], z["t"][a[sel]], r[sel]))]
                    pick = order[np.unique(r[order], return_index=True)[1]]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope="shooter",
                            design=name,
                            endpoint="late",
                            cut=cut,
                            n=len(pick),
                            eligible=len(rr),
                            forecast=p[pick].mean(),
                            hits=y[pick, 1].sum(),
                            other=y[n + pick, 1].sum(),
                            early=y[pick, 0].sum(),
                            reply=y[pick, 4].sum(),
                        )
                    )
                    if split == "strict" and name == "full" and cut == 0.3:
                        for valid in (y[pick, 1] > 0, y[pick, 1] == 0):
                            if valid.any():
                                j = pick[valid][0]
                                print(
                                    d.iloc[z["r"][a[j]]][["demo", "round"]].tolist(),
                                    z["t"][a[j]],
                                    i[j],
                                    u[j],
                                    c[j],
                                    p[j],
                                    y[j],
                                    y[j + n],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteonairscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
