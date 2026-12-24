"""How many missed attack windows are sampling artifacts? Keep forecasts fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    q = read("line", store)
    z = read("mid", store)
    ix = q["ix"]
    i, j, h = [s[t][ix] for t in ["i", "j", "h"]]
    m = s["mate"][ix]
    friend = s["friend"][ix]

    def extra(lag, both):
        ready = z["ready" + str(lag)]
        present = ready[i, j, h]
        if both:
            present &= (ready[i[:, None], m, h[:, None]] & friend).any(1)
        return np.where(present, lag, 9999)

    damage = q["hit"][ix]
    for task, cut in [("own", 0.4), ("both", 0.1)]:
        coarse = q[task][ix]
        dense = np.minimum.reduce([coarse] + [extra(lag, task == "both") for lag in [8, 24, 40, 56]])
        for k, _, _ in folds(b, src):
            prob = q[k + "real" + task]
            sel = np.where(prob >= cut)[0]
            rr = r[i]
            ticks = n["tick"][i]
            sel = sel[np.lexsort((sel, -prob[sel], ticks[sel], rr[sel]))]
            picks = sel[np.unique(rr[sel], return_index=True)[1]]
            for scope, index in dict(all=np.arange(len(i)), first=picks, hit=np.where(damage <= 128)[0]).items():
                for step, delay in [(16, coarse), (8, dense)]:
                    landed = delay[index] <= 64
                    rows.append(
                        dict(
                            task=task,
                            split=k[:-1],
                            scope=scope,
                            step=step,
                            n=len(index),
                            events=landed.sum(),
                            rate=landed.mean(),
                            mean=prob[index].mean(),
                            median=np.median(delay[index][landed]) / 64,
                            early=((delay[index] <= damage[index]) & landed & (damage[index] <= 128)).sum(),
                        )
                    )
            if task == "own" and k == "strict_":
                print("137", dense[(rr == 137) & (ticks == 73193) & (j == 3) & (h == 8)])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanedense.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
