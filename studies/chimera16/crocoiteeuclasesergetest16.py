"""Frozen forecast differences on scheduled development reads only."""

import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasesergeprice16 import data, folds, read, store
from crocoiteeuclasevoilefuture16 import OUT


def main():
    b, d, src, n, f, *_ = data()
    z = read("price", store)
    r = n["r"]
    rows = []
    tests = []
    for name in ["scarce", "access", "wrong", "equip", "jointaccess", "jointother", "jointnear"]:
        tests.extend([(name + "reply", "direct"), (name + "reply", name + "first"), (name + "replyblend", "warp")])
    for suffix in ["first", "reply", "replyblend"]:
        for one, two in [
            ("access", "wrong"),
            ("access", "scarce"),
            ("jointaccess", "jointother"),
            ("jointaccess", "equip"),
            ("jointaccess", "jointnear"),
        ]:
            tests.append((one + suffix, two + suffix))
    for k, _, _ in folds(b, src):
        vals = {name[len(k) :]: ((q - z["y"]) ** 2)[:, None] for name, q in z.items() if name.startswith(k)}
        for scope, mask in [("all", r >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, r, mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesergetest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
