"""Predict a named duel with review time, retaining fast duels as
misses. The cutoff is strictly greater than 32 ticks."""

import numpy as np
import pandas as pd
from crocoitepinchpool16 import FILE as OLD
from crocoitepinchrep16 import FILE
from crocoitepinchscore16 import OUT, development, edges, plan, project, sample, score, truth
from crocoitepinchtime16 import FILE as BOARD


def main():
    z = sample()
    d = development()[0]
    p, w = edges()
    rows = []
    with np.load(FILE) as f, np.load(OLD) as b, np.load(BOARD) as c:
        y = truth(f)
        s = f["s"]
        tick = z["t"][s]
        r = z["r"][s]
        lag = f["lag"]
        slow = y["edge"][:, :50] * (lag[:, None] > 32)
        groups = plan(z, f)
        for split in ("strict", "teams", "maps"):
            k = split + "_local"
            models = dict(
                local=(f[k].astype(float) + b[k]) / 2,
                board=c[split + "_board"].astype(float),
                wrong=f[split + "_wrong"].astype(float),
            )
            costs = {}
            for name, raw in models.items():
                exact = project(raw, f["feed"])["edge"][:, :50]
                delay = (exact - raw[:, 2:52]).clip(0)
                costs[name] = np.c_[((slow - delay) ** 2).sum(1), (slow.sum(1) - delay.sum(1)) ** 2]
                if name == "wrong":
                    continue
                for endpoint, prob, target in (("delay", delay, slow), ("all", exact, y["edge"][:, :50])):
                    slot = prob.argmax(1)
                    best = prob.max(1)
                    for cut in (0.15, 0.25, 0.35):
                        j = np.flatnonzero(best >= cut)
                        if not len(j):
                            continue
                        j = j[np.lexsort((-best[j], tick[j], r[j]))]
                        group = j[np.unique(r[j], return_index=True)[1]]
                        good = target[group, slot[group]] > 0
                        yes = group[good]
                        no = group[~good]
                        rows.append(
                            dict(
                                panel="call",
                                design=name,
                                endpoint=endpoint,
                                scope="all",
                                split=split,
                                cut=cut,
                                n=len(group),
                                hits=len(yes),
                                forecast=best[group].mean(),
                                lead=np.median(lag[yes]) if len(yes) else np.nan,
                                early=(lag[yes] > 32).sum(),
                                fastmiss=(lag[no] <= 32).sum(),
                                possible=len(np.unique(r)),
                            )
                        )
                        if name == "local" and split == "strict" and cut == 0.25 and endpoint == "delay":
                            for sel in (yes, no):
                                for j in sel[:2]:
                                    print(
                                        d.iloc[r[j]][["demo", "round"]].tolist(),
                                        tick[j],
                                        p[slot[j]],
                                        w[slot[j]],
                                        best[j],
                                        lag[j],
                                        f["firstedge"][j],
                                    )
            score(rows, d, groups, split, "delayed", costs, ["pair", "any"], "local")
    pd.DataFrame(rows).to_csv(OUT / "crocoitepinchlead.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
