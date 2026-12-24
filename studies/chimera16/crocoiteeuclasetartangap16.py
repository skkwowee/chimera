"""Information ladder with oracle labels for diagnostic use only."""

import pandas as pd
from crocoiteeuclasesateentime16 import OUT, compare
from crocoiteeuclasetartanfit16 import data, folds, read, store


def main():
    b, d, src, n, f = data()
    z = read("oracle", store)
    rows = []
    names = ["forecast", "event", "clock", "pair", "strike", "winner", "trade"]
    tests = list(zip(names[1:], names[:-1], strict=True)) + [("winner", "forecast"), ("trade", "forecast")]
    for gap in [1, 8, 16, 32]:
        tag = "lead" + str(gap)
        names.append(tag)
        tests.append((tag, "pair"))
    for k, _, _ in folds(b, src):
        for prefix in ["", "adjust"]:
            vals = {key: ((z[k + prefix + key] - z["y"]) ** 2)[:, None] for key in names}
            for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
                compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, [prefix or "direct"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetartangap.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
