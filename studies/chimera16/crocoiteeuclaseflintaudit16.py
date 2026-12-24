"""Sampling, lethal-frame sensitivity, exact fire timing and opportunity attribution."""

import numpy as np
import pandas as pd
from crocoiteeuclasevanesector16 import OUT, data, read


def store(k):
    return OUT / ("crocoiteeuclaseflint" + k + "-local.npz")


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    s = read("pose", store)
    z = read("ray", store)
    e = read("events", store)
    t = e["hit"]
    row = np.where(t <= 128)[0]
    r = s["r"]
    key = np.c_[r, s["tick"] + t, s["j"], s["h"]]
    # Among overlapping reads before the same hit use the earliest for the unique view.
    order = row[np.argsort(s["tick"][row], kind="stable")]
    ids = order[np.unique(key[order], axis=0, return_index=True)[1]]
    ready = z["ready"][:, :, 0] & z["live"]
    time = np.arange(129)
    for name, u in [
        ("all", row),
        ("unique", ids),
        ("lethal", row[e["kill"][row] == t[row]]),
        ("early", row[t[row] <= 64]),
        ("late", row[t[row] > 64]),
    ]:
        for offset in [0, 1, 2, 4, 8, 16]:
            m = u[t[u] >= offset]
            q = t[m] - offset
            wall = z["wall"][m, q, 0]
            smoke = z["screen"][m, q, 0]
            blind = s["flash"][m, q, 0]
            aim = z["angle"][m, q, 0] <= 15
            mask = wall & ~smoke & ~blind & aim
            rows.append(
                dict(
                    scope=name,
                    test="impact",
                    step=offset,
                    n=len(m),
                    rounds=len(np.unique(r[m])),
                    ready=mask.sum(),
                    live=(mask & z["live"][m, q]).sum(),
                    blocked=(~wall).sum(),
                    smoke=(wall & smoke).sum(),
                    flash=(wall & ~smoke & blind).sum(),
                    aim=(wall & ~smoke & ~blind & ~aim).sum(),
                )
            )
        for step in [1, 2, 4, 8, 16]:
            for horizon in [64, 128]:
                eligible = (time % step == 0) & (time <= horizon) & (time > 0)
                seen = ready[u] & eligible & (time < t[u, None])
                first = np.where(seen.any(1), seen.argmax(1), 9999)
                lead = t[u] - first
                rows.append(
                    dict(
                        scope=name,
                        test="prior" + str(horizon),
                        step=step,
                        n=len(u),
                        rounds=len(np.unique(r[u])),
                        ready=(lead > 0).sum(),
                        median=np.median(lead[lead > 0]),
                        early=(lead >= 8).sum(),
                        fireFirst=(lead[(e["fire"][u] == t[u])] > 0).sum(),
                    )
                )
    print("fire at first hit", np.sum(e["fire"][row] == t[row]))
    for m in [
        row[
            (t[row] <= 64) & (e["exposure"][row] < t[row]) & (e["exposure"][row] % 8 != 0) & (e["fire"][row] == t[row])
        ],
        row[e["exposure"][row] > t[row]],
    ]:
        for u in m[:4]:
            print(
                r[u],
                s["tick"][u],
                s["j"][u],
                s["h"][u],
                e["exposure"][u],
                t[u],
                e["fire"][u],
                e["reply"][u],
                e["kill"][u],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseflintaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
