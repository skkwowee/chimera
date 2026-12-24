"""Departure overlap, current-target checks, post-turn support and competing-source counts."""

import numpy as np
import pandas as pd
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("leave", store)
    z = read("verify", store)
    idx = z["at"]
    i = s["i"][idx]
    masks = dict(
        all=i >= 0,
        visible=s["visible"][idx],
        gap=s["gap"][idx],
        inherited=s["held"][idx] & ~s["fresh"][idx],
        new=s["fresh"][idx],
        aim=s["held"][idx],
        actual=z["actual"],
        trigger=s["directed"][idx],
        named=z["named"],
    )
    for name, m in masks.items():
        rows.append(
            dict(
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(r[i[m]])),
                stillOff=z["actor"][m].sum(),
                aligned=z["aligned"][m].sum(),
                ready=z["actual"][m].sum(),
                named=z["named"][m].sum(),
                support=(z["support"][m] <= 128).sum(),
                hurt=(z["hurt"][m] <= 128).sum(),
                danger=(z["danger"][m] <= 128).sum(),
                late=(s["delayed"][idx[m]] <= 64).sum(),
            )
        )
        if name in ["named", "new", "trigger"]:
            for u in np.flatnonzero(m)[:4]:
                t = idx[u]
                print(
                    name,
                    r[i[u]],
                    n["tick"][i[u]],
                    *[s[tag][t] for tag in ["j", "h", "helper", "leave"]],
                    *[z[tag][u] for tag in ["actual", "named", "support", "hurt"]],
                )
    m = read("model", store)
    cue = m["step"] | m["fire"]
    one = m["both"] & (cue.sum(1) == 1)
    net = np.abs(m["change"].sum(1)) < 3 / 40
    for name, mask in dict(
        single=one,
        slow=one & (abs(m["change"][:, 2]) < 3 / 40),
        stable=one & (abs(m["change"]).max(1) < 3 / 40),
        net=one & net,
        gun=one & m["fire"].any(1),
        steps=one & ~m["fire"].any(1),
    ).items():
        turn = m["d15"][mask]
        toward = turn == np.where(cue[mask, 1], 1, -1)
        rows.append(
            dict(
                scope=name,
                n=mask.sum(),
                rounds=len(np.unique(r[m["i"][mask]])),
                breaks=np.count_nonzero(turn),
                toward=toward.sum(),
            )
        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevaneaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
