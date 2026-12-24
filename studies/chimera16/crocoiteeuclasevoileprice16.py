"""Paired round means with series resampling."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefit16 import data, folds, read, spool, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, *_ = data()
    o = read("data", spool)
    f = read("field", store)
    z = read("chain", store)
    i = f["i"]
    ray = read("ray", spool)

    def ready(a, b):
        return (
            ray["wall"][i, a, b] & ~ray["smoke"][i, a, b] & (ray["flash"][i, a] < 0.3) & (ray["angle"][i, a, b] <= 12)
        )

    cold = ~(ready(f["j"], f["u"]) | ready(f["u"], f["j"]))
    rows = []
    for k, _, _ in folds(b, o["src"]):
        vals = {name[len(k) :]: (q - z["y"]) ** 2 for name, q in z.items() if name.startswith(k)}
        tests = (
            [(tag + name, "direct") for tag in ["aim", "hit"] for name in ["oracle", "now", "cue"]]
            + [(tag + "now", tag + name) for tag in ["aim", "hit"] for name in ["own", "old", "swap", "state"]]
            + [("hitnow", "aimnow")]
        )
        for scope, mask in [
            ("all", i >= 0),
            ("multiple", f["both"]),
            ("cold", cold),
            ("open", f["open"]),
            ("other", ~f["open"]),
        ]:
            compare(rows, d, o["r"][i], mask & o["core"][i], 0, scope, k[:-1], vals, tests, z["names"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevoileprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
