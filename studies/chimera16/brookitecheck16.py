"""Brookite. Paired scores for stride probes and matching direct heads."""

import pandas as pd
from brookitepaths16 import TEST, path
from brookitescore16 import OUT, SPLIT, brier, data, evaluate, masks, read, record, target


def main():
    z = data()
    goals = target(z)
    rows = []
    scope = {k: x for k, x in masks(z).items() if k in ("all", "first")}
    for s in SPLIT:
        for k in ("fan", "tight"):
            u = goals["screen" if k == "fan" else "before"]
            a = read(z, s, k, path)
            y = u.sum(3) * z["weights"]
            q = evaluate(z, u, a)[0]
            record(
                rows,
                z,
                s,
                k,
                "match_direct",
                q,
                dict(same=brier(a[:, :, 59:64].reshape(len(y), 10), y.reshape(len(y), 10))),
                scope,
            )
            if k == "fan":
                for m in ("zero",) + (TEST[1:] if s == "strict" else ()):
                    record(rows, z, s, k, m, q, evaluate(z, u, read(z, s, m, path))[0], scope)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "brookitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and ref=='zero' and task=='late'").to_string(index=False))


if __name__ == "__main__":
    main()
