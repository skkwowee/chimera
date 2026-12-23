"""One call per eligible round. Delayed calls require a first duel
more than 32 ticks after the observation, retaining faster misses."""

import numpy as np
import pandas as pd
from crocoitepinchedges16 import edges
from crocoiteripostecompare16 import FILE, OUT, development, get, project, sample, truth


def main():
    z = sample()
    d = development()[0]
    rows = []
    p, w = edges()
    with np.load(FILE) as f:
        for h in (16, 32):
            b = get(f, h)
            s = b["s"]
            r = z["r"][s]
            tick = z["t"][s] + h
            y = truth(b)
            lag = b["lag"]
            for split in ("strict", "teams", "maps"):
                for mode in ("hold", "full"):
                    raw = b[split + "_" + mode].astype(float)
                    pred = project(raw, b["feed"])
                    exact = pred["edge"][:, :50]
                    for task, v, cuts in (
                        ("duel", exact, (0.25, 0.35, 0.5)),
                        ("delay", exact - raw[:, 2:52], (0.2, 0.25, 0.35)),
                    ):
                        best = v.max(1)
                        slot = v.argmax(1)
                        for cut in cuts:
                            j = np.flatnonzero(best >= cut)
                            if not len(j):
                                continue
                            j = j[np.lexsort((-best[j], tick[j], r[j]))]
                            group = j[np.unique(r[j], return_index=True)[1]]
                            good = y["edge"][group, slot[group]] > 0
                            if task == "delay":
                                good &= lag[group] > 32
                            yes = group[good]
                            no = group[~good]
                            rows.append(
                                dict(
                                    split=split,
                                    at=h,
                                    design=mode,
                                    task=task,
                                    cut=cut,
                                    n=len(group),
                                    hits=len(yes),
                                    possible=len(np.unique(r)),
                                    forecast=best[group].mean(),
                                    observed=good.mean(),
                                    lead=np.median(lag[yes]) if len(yes) else np.nan,
                                    early=(lag[yes] > 32).sum(),
                                    fastmiss=(lag[no] <= 32).sum(),
                                )
                            )
                            if (
                                split == "strict"
                                and mode == "full"
                                and h == 32
                                and ((task == "delay" and cut == 0.25) or (task == "duel" and cut == 0.5))
                            ):
                                for group in (yes[lag[yes] > 32], no):
                                    for j in group[:2]:
                                        print(
                                            task,
                                            d.iloc[r[j]][["demo", "round"]].tolist(),
                                            tick[j],
                                            p[slot[j]],
                                            w[slot[j]],
                                            best[j],
                                            lag[j],
                                            b["firstedge"][j],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteripostereview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
