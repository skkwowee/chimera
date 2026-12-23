"""First threshold crossings for exact duels and rapid trade sequences.
The trade deadline is 96 ticks from the predicted kill and capped
at 256 ticks from the original decision."""

import numpy as np
import pandas as pd
from crocoitepinchscore16 import OUT, development, edges, project, sample, truth
from crocoitepinchtime16 import FILE


def main():
    z = sample()
    d = development()[0]
    rows = []
    p, w = edges()
    with np.load(FILE) as f:
        y = truth(f)
        s = f["s"]
        r = z["r"][s]
        tick = z["t"][s]
        lag = f["lag"]
        nxt = f["nxt"]
        i = np.arange(len(s))
        for split in ("strict", "teams", "maps"):
            raw = f[split + "_board"].astype(float)
            pred = project(raw, f["feed"])
            edge = pred["edge"][:, :50].argmax(1)
            traded = raw[:, 52:].reshape(-1, 50, 6)[:, :, 1]
            double = traded.argmax(1)
            for mode, prob, hit, which, cuts in (
                ("duel", pred["edge"][i, edge], y["edge"][i, edge] > 0, edge, [0.2, 0.35, 0.5, 0.65]),
                ("return", pred["respond"], y["respond"] > 0, edge, [0.2, 0.35, 0.5]),
                ("trade", pred["trade"], y["trade"] > 0, double, [0.08, 0.12, 0.16, 0.2]),
                (
                    "chain",
                    traded[i, double],
                    (y["trade"] > 0) & (f["firstedge"] == double),
                    double,
                    [0.04, 0.08, 0.12, 0.16],
                ),
            ):
                for cut in cuts:
                    j = i[prob >= cut]
                    if not len(j):
                        continue
                    j = j[np.lexsort((-prob[j], tick[j], r[j]))]
                    group = j[np.unique(r[j], return_index=True)[1]]
                    yes = group[hit[group]]
                    no = group[~hit[group]]
                    rows.append(
                        dict(
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(group),
                            hits=len(yes),
                            possible=len(np.unique(r)),
                            forecast=prob[group].mean(),
                            observed=hit[group].mean(),
                            early=(lag[yes] >= 32).sum(),
                            lead=np.median(lag[yes]) if len(yes) else np.nan,
                            second=np.median(nxt[yes]) if mode in ("chain", "trade") and len(yes) else np.nan,
                        )
                    )
                    if split == "strict" and (mode, cut) in (("duel", 0.35), ("chain", 0.08), ("trade", 0.12)):
                        for sel in (yes[lag[yes] >= 32], no):
                            for j in sel[:2]:
                                print(
                                    mode,
                                    d.iloc[r[j]][["demo", "round"]].tolist(),
                                    tick[j],
                                    p[which[j]],
                                    w[which[j]],
                                    prob[j],
                                    lag[j],
                                    nxt[j],
                                    f["branch"][j],
                                    f["firstedge"][j],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
