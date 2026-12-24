"""Inspect round scoring, multi-player subsets and matched feature interventions."""

import pandas as pd
from crocoiteeuclasecalicoscore16 import OUT, compare, data, folds, read, store


def main():
    b, d, src, n, f = data()
    z = read("price", store)
    rows = []
    for k, _, _ in folds(b, src):
        vals = {key[len(k) :]: ((p - z["y"]) ** 2)[:, None] for key, p in z.items() if key.startswith(k)}
        tests = [
            ("joint_motion", "warp"),
            ("victim_motion", "joint_motion"),
            ("pair_motion", "victim_motion"),
            ("aim_motion", "pair_motion"),
            ("resources_motion", "trade_motion"),
        ]
        for name in ["pair", "aim", "trade", "resources"]:
            tests.extend(
                (name + "_motion", tag)
                for tag in ["joint_motion", "warp"]
                + [
                    name + "_" + t
                    for t in ["now", "assistswap", "killerwrong", "lag", "cue", "flat"]
                    if t != "assistswap" or name in ("trade", "resources")
                ]
            )
        for scope, mask in [("all", n["r"] >= 0), ("multi", f["live"].reshape(-1, 2, 5).sum(2).min(1) > 1)]:
            compare(rows, d, n["r"], mask, 0, scope, k[:-1], vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicowin.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
