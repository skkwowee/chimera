"""Measure incremental information brought by the death read and the old navigation state."""

import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, read
from crocoiteeuclasequiverscore16 import compare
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
    keep = o["core"][i]
    y = f["reply"][keep]
    lag = o["lag"][i][keep]
    r = o["r"][i][keep]
    for k, _, _ in forecasts(b, src):
        old = z[k + "now"][j["ix"][keep]]
        new = u[k + "base"][keep]
        preds = {tag: u[k + tag][keep] for tag in ["base", "lag", "nav", "wrong", "history", "cue", "damage"]}
        preds.update(prior=old, blend=0.5 * (old + new))
        vals = {tag: (q - y)[:, None] ** 2 for tag, q in preds.items()}
        tests = [(tag, "base") for tag in vals if tag != "base"] + [("nav", "wrong"), ("cue", "nav")]
        for clock in [0, 8, 16, 32]:
            compare(rows, d, r, lag == clock, clock, "all", k[:-1], vals, tests, ["reply"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillpost.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
