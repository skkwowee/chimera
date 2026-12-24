"""Evaluate adjustments and cue controls against Warp and the training baseline."""

import pandas as pd
from crocoiteeuclasechallisbase16 import data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevoilefuture16 import OUT
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, f, *_ = data()
    z = read("pressure", store)
    ref = read("shift", store)
    y = ref["y"][: len(src)]
    rows = []
    for k, _, warp in forecasts(b, src):
        p = {key[len(k) :]: q for key, q in z.items() if key.startswith(k)}
        direct = ref[k + "direct"][: len(src), 0]
        p.update(warp=warp, direct=direct)
        tests = []
        for pen in ["5", "25", "100"]:
            key = "now" + pen
            p["blend" + pen] = (warp + 0.5 * (p[key] - direct)).clip(0.001, 0.999)
            tests.extend([(key, tag) for tag in ["direct", "warp", "simple" + pen, "old" + pen, "swap" + pen]])
            tests.extend(
                [("blend" + pen, "warp"), ("actual" + pen, key), ("actual" + pen, "other" + pen), ("hurt" + pen, key)]
            )
        vals = {name: ((q - y) ** 2)[:, None] for name, q in p.items()}
        for scope, mask in [("all", n["r"] >= 0), ("multiple", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechallisgoal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
