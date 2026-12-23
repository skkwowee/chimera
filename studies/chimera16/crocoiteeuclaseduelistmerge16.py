"""Keep the matchup-trained team differential while allocating it near
separately trained player forecasts. Enforce health bounds by bisection."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import SIDE
from crocoiteeuclaseduelistscore16 import (
    FILE,
    NAMES,
    NET,
    OUT,
    PRIOR,
    SPLITS,
    development,
    measures,
    pack,
    sample,
    score,
    units,
)


def merge(a, base, desired, scope="global", rule="flat"):
    hp = a["hp"]
    x = base * SIDE
    target = desired * SIDE
    if rule == "flat":
        w = (hp > 0).astype(float)
    if rule == "variance":
        w = base * (hp - base) + 0.002 * hp
    if rule == "active":
        w = np.where(a["size"] > 1, 1.0, 0.05) * (hp > 0)
    low = np.minimum(hp * SIDE, 0)
    high = np.maximum(hp * SIDE, 0)
    graph = a[scope] if scope != "global" else None

    def total(y):
        return y.sum(1, keepdims=True) if graph is None else np.einsum("nij,nj->ni", graph, y)

    goal = total(target)
    left = np.full_like(goal, -1024.0, dtype=float)
    right = -left
    for _ in range(42):
        mid = (left + right) / 2
        small = total((x + w * mid).clip(low, high)) < goal
        left = np.where(small, mid, left)
        right = np.where(small, right, mid)
    final = (x + w * mid).clip(low, high)
    np.testing.assert_allclose(total(final), goal, atol=1e-7)
    result = final * SIDE
    assert (result >= 0).all() and (result <= hp).all()
    return result


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(NET) as f, np.load(PRIOR) as p:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0, multi=a["size"].max(1) > 2))
        for split in SPLITS:
            key = split + "_"
            pp = {k: pack(a, f[key + k][:, 0]) for k in ("one", "two", "four", "independent", "wrong")}
            pp["base"] = pack(a, p[key + "base"][:, 0])
            pp["cleaner"] = (pp["independent"] + pp["wrong"]) * 0.5
            pp["mid"] = (pp["independent"] + pp["one"]) * 0.5
            for group in ("global", "project", "close"):
                for rule in ("flat", "variance", "active"):
                    pp[group + "_" + rule] = merge(a, pp["independent"], pp["one"], group, rule)
            for name in ("two", "four"):
                pp[name + "_reconciled"] = merge(a, pp["independent"], pp[name])
            pp["mixed"] = merge(a, pp["cleaner"], pp["one"])
            costs = {k: measures(a["actual"], v, a["project"], a[key + "combat"], a["win"]) for k, v in pp.items()}
            for ref, keys in (
                ("base", list(pp)),
                ("independent", ["global_flat", "global_variance", "project_flat", "mixed"]),
                ("one", ["global_flat", "global_variance", "project_flat", "mixed"]),
            ):
                score(rows, d, plan, split, "merge", {k: costs[k] for k in dict.fromkeys([ref, *keys])}, NAMES, ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseduelistmerge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
