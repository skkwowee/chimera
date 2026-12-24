"""Matched and common-anchor round Brier by exposure horizon and trade response."""

import pandas as pd
from crocoiteeuclasesateenjudge16 import OUT, compare, data, folds, read, store


def main():
    b, d, src, n, f = data()
    z = read("price", store)
    rows = []
    tests = [
        ("direct", "warp"),
        ("plainmotion", "plaindirectmotion"),
        ("clockmotion", "plainmotion"),
        ("trademotion", "clockmotion"),
    ]
    for name in ["plain", "clock", "trade"]:
        tests.append((name + "motion", "warp"))
        for tag in ["aim", "focus", "cue", "support", "fresh"]:
            tests.extend([(name + tag, name + "motion"), (name + "matched" + tag, "warp")])
        tests.append((name + "cue", name + "swap"))
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: ((p - z["y"]) ** 2)[:, None] for key, p in z.items() if key.startswith(k)}
        for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasesateenwin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
