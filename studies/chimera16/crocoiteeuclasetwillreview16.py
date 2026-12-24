"""One death-tick replay bookmark per round using a frozen .20 cutoff and exact pre-kill linkage."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read
from crocoiteeuclasetwillstate16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]

    rows = []

    from crocoiteeuclasespooldata16 import store as spool

    o = read("data", spool)
    f = read("field", spool)
    u = read("update", store)
    j = read("join", store)
    z = read("named", store)
    i = f["i"]
    keep = o["core"][i] & (o["lag"][i] == 0)
    y = f["reply"][keep]
    tick = o["tick"][i][keep]
    slot = f["j"][keep]
    r = o["r"][i][keep]
    for k, _, _ in forecasts(b, src):
        old = z[k + "now"][j["ix"][keep]]
        for tag in ["base", "nav", "damage", "wrong"]:
            prob = u[k + tag][keep]
            ids = np.flatnonzero(prob >= 0.20)
            order = ids[np.lexsort((slot[ids], -prob[ids], tick[ids], r[ids]))]
            pick = order[np.unique(r[order], return_index=True)[1]]
            for scope, mask in [
                ("all", pick >= 0),
                ("up", prob[pick] - old[pick] >= 0.15),
                ("rest", prob[pick] - old[pick] < 0.15),
            ]:
                take = pick[mask]
                hit = take[y[take]]
                dt = o["reply"][i[keep][hit]] / 64
                rows.append(
                    dict(
                        split=k[:-1],
                        model=tag,
                        scope=scope,
                        calls=len(take),
                        correct=len(hit),
                        false=len(take) - len(hit),
                        observed=y[take].mean(),
                        earlier=old[take].mean(),
                        current=prob[take].mean(),
                        median=np.median(dt) if len(dt) else None,
                        half=sum(dt >= 0.5),
                    )
                )
                if tag == "nav" and k == "strict_" and scope == "all":
                    for a in take:
                        print(r[a], tick[a], slot[a], round(old[a], 3), round(prob[a], 3), y[a], o["reply"][i[keep][a]])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
