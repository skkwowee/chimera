"""Round-balanced personal scores. Scope membership is for analysis
only. Compare coverage and false alarms on first alerts per round."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteirispersonal16 import FILE, NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        u, w, y, now, seen, lag = [f[k] for k in ("u", "w", "y", "now", "seen", "lag")]
        ids, r = np.unique(z["r"][u], return_inverse=True)
        tick = z["t"][u] + 32
        masks = dict(
            all=u >= 0,
            now=now,
            lost=seen & ~now,
            none=~seen,
            blind=f["blind"],
            killer=z["p"][u] == w,
            other=z["p"][u] != w,
        )
        plan = units(dict(r=ids), r, masks)
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pred = {k[len(key) :]: f[k].astype(float) for k in f.files if k.startswith(key)}
            costs = {k: (v - y) ** 2 for k, v in pred.items()}
            score(rows, d, {"all": plan["all"]}, split, "overall", costs, NAMES, "vision")
            score(
                rows,
                d,
                plan,
                split,
                "slice",
                {k: v[:, [0, 2, 3, 7]] for k, v in costs.items() if k in ("self", "vision", "peer", "spectator")},
                ["death", "late", "kill", "win"],
                "vision",
            )
            for design in ("vision", "self", "spectator"):
                for col, cuts in ((0, (0.25, 0.35, 0.5)), (2, (0.15, 0.2, 0.25))):
                    v = pred[design][:, col]
                    for cut in cuts:
                        j = np.flatnonzero(v >= cut)
                        if not len(j):
                            continue
                        j = j[np.lexsort((w[j], -v[j], tick[j], r[j]))]
                        group = j[np.unique(r[j], return_index=True)[1]]
                        hit = group[y[group, col] > 0]
                        miss = group[y[group, col] == 0]
                        rows.append(
                            dict(
                                panel="call",
                                scope="all",
                                split=split,
                                design=design,
                                endpoint=NAMES[col],
                                cut=cut,
                                n=len(group),
                                hits=len(hit),
                                possible=len(ids),
                                expected=v[group].mean(),
                                observed=len(hit) / len(group),
                                lead=np.median(lag[hit]) if len(hit) else np.nan,
                                early=(lag[hit] > 32).sum(),
                                fastmiss=(lag[miss] <= 32).sum(),
                            )
                        )
                        if split == "strict" and design == "vision" and (col, cut) in ((0, 0.35), (2, 0.2)):
                            for sel in (hit[lag[hit] > 32], miss):
                                for j in sel[:2]:
                                    print(
                                        col,
                                        d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                        tick[j],
                                        w[j],
                                        v[j],
                                        lag[j],
                                        now[j],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteirisscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
