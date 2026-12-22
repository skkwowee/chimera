"""Scorodite. Compare on the same development clock and series.

Four mutually exclusive survival states through tick +128. Primary
race vs direct at +8. Secondary tactical contrasts, smaller networks
and quarter-second win pricing exploratory. Use the same compact team
prices and other-loss probabilities for every quarter-second comparison.
First takes the earliest eligible reading per round within each clock.
Repeated wounds can overlap. Resample series, holding fits fixed.
"""

import numpy as np
import pandas as pd
from scoroditefire16 import FILE, OUT, development, read, target
from scoroditelean16 import FILE as SMALL
from scoroditevalue16 import blocks, data, extended, fit, groups
from tidetail16 import intervals


def predictions(z):
    out = {}
    for kind, path in [("race", FILE), ("tree", SMALL)]:
        with np.load(path) as f:
            for k in ("r", "tick", "age"):
                np.testing.assert_array_equal(f[k], z[k])
            for key in f.files:
                if "_" not in key:
                    continue
                s, name = key.split("_", 1)
                p = f[key].astype(float) / 65535
                if name == kind:
                    out[s, kind, "head"] = p[:, 4:8]
                out[s, kind, name] = p[:, 4:8] if name == "direct" else p[:, :4]
    return {k: q / q.sum(1, keepdims=True) for k, q in out.items()}


def assess(rows, frame, r, age, s, task, y, p, anchor):
    ref = list(p)
    cost = np.stack([((v - y) ** 2).reshape(len(y), -1).sum(1) for v in p.values()], 1)
    for key in anchor:
        if key not in p:
            continue
        for group in ["all", "first"]:
            ix = np.arange(len(y)) if group == "all" else np.unique(r, return_index=True)[1]
            err = cost[ix]
            base = err.mean(0)
            j = ref.index(key)
            report = intervals(frame.iloc[ix], np.ones(len(ix)), err - err[:, j : j + 1])
            for i, test in enumerate(ref):
                if i == j:
                    continue
                rows.append(
                    dict(
                        split=s,
                        age=age,
                        task=task,
                        scope=group,
                        n=len(ix),
                        model=key,
                        ref=test,
                        score=base[j],
                        base=base[i],
                        gain=base[i] - base[j],
                        **{k: v[i] for k, v in report.items()},
                    )
                )


def main():
    z = read()
    forecasts = predictions(z)
    d = development()[0]
    rows = []
    y = target(z)[:, 17:21]
    for age in (0, 8, 16):
        h = z["age"] == age
        for s in ("strict", "teams", "maps"):
            p = {k + "_" + m: v[h] for (a, k, m), v in forecasts.items() if s == a}
            assess(
                rows, d.iloc[z["r"][h]], z["r"][h], age, s, "survival", y[h], p, ("race_race", "tree_tree", "tree_long")
            )
    d, o, args = data()
    for k in ["r", "tick", "i", "j"]:
        np.testing.assert_array_equal(o[k], z[k][h])
    features = blocks(o)
    for s, cv in groups(d, o):
        _, law, _ = fit(o, *args, cv)
        for (a, k, m), v in forecasts.items():
            if s == a:
                law["gpu_" + k + "_" + m] = v[h]
        if s == "strict":
            law["gpu_blend"] = (law["full"] + law["gpu_tree_long"]) / 2
        prices, _ = extended(o, features, cv, law)
        p = {k: v for k, v in prices.items() if k.startswith("gpu_") or k in ("asset_full", "assets", "asset_pair")}
        if s == "strict":
            np.testing.assert_allclose(((p["asset_full"] - o["win"]) ** 2).mean(), 0.148122, atol=0.000001)
        assess(rows, o["frame"], o["r"], 16, s, "win", o["win"], p, ("asset_full", "gpu_tree_long", "gpu_blend"))
        assess(rows, o["frame"], o["r"], 16, s, "pair", y[h], law, ("full", "gpu_tree_long", "gpu_blend"))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scoroditescore.csv", index=False, float_format="%.9f")
    print(
        df.query(
            "scope=='all' and model=='gpu_blend' and ref in ('asset_full','full','assets','gpu_tree_long')"
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
