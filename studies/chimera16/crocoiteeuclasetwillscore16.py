"""Separate event, surviving-side, reply and round Brier losses with paired series uncertainty."""

import numpy as np
import pandas as pd
from crocoiteeuclasehankdistill16 import OUT, data, filament, read
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasetwillstate16 import store
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", filament)
    rows = []

    m = read("mass", store)
    p = read("price", store)
    target = np.eye(9)[p["code"]]

    def aggregate(q):
        return [q, q[:, [1, 3]] + q[:, [5, 7]], q[:, [2, 4]] + q[:, [6, 8]], np.c_[q[:, 1:5].sum(1), q[:, 5:].sum(1)]]

    goals = aggregate(target)
    for k, _, warp in forecasts(b, src):
        direct = f[k + "basedirect"]

        def score(q, k=k, warp=warp, direct=direct):
            estimate = (q * p[k + "basefull"]).sum(1)
            val = (warp + 0.5 * (estimate - direct)).clip(0.001, 0.999)
            return np.column_stack(
                [((a - b1) ** 2).sum(1) for a, b1 in zip(aggregate(q), goals, strict=True)] + [(val - y) ** 2]
            )

        vals = {key[len(k) :]: score(m[key]) for key in m if key.startswith(k)}
        tests = [("raceteam", key) for key in vals if key.startswith("race") and key != "raceteam"] + [
            ("raceteam", "jointteam"),
            ("raceteam", "firstteam"),
            ("racecue", "raceother"),
            ("racepath", "racefakepath"),
        ]
        compare(rows, d, r, r >= 0, 0, "all", k[:-1], vals, tests, ["full", "unanswered", "returned", "clock", "win"])
        values = {}
        for tag in ["jointteam", "raceteam", "firstteam", "raceseparate", "raceraw", "raceblend"]:
            for design in ["plain", "timed", "trade", "full", "saturated"]:
                pred = (m[k + tag] * p[k + "base" + design]).sum(1)
                val = (warp + 0.5 * (pred - direct)).clip(0.001, 0.999)
                values[tag + design] = np.c_[
                    (pred - y) ** 2, (val - y) ** 2, -y * np.log(val) - (1 - y) * np.log1p(-val)
                ]
        base = warp.clip(0.001, 0.999)
        values["warp"] = np.c_[(direct - y) ** 2, (base - y) ** 2, -y * np.log(base) - (1 - y) * np.log1p(-base)]
        tests = (
            [(key, "jointteamplain") for key in values if key not in ["warp", "jointteamplain"]]
            + [(key, "warp") for key in values if key.endswith("full") or key == "jointteamplain"]
            + [("raceteamfull", "raceteamtimed"), ("raceteamtrade", "raceteamplain")]
        )
        compare(rows, d, r, r >= 0, 0, "round", k[:-1], values, tests, ["integrated", "adjust", "logloss"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetwillscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
