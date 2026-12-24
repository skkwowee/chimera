"""Score directional, unordered and null forecasts on identical events, and within-family round changes."""

import numpy as np
import pandas as pd
from crocoiteeuclasecalicoblend16 import OUT, compare, data, folds, grid, pop, read, store, weave
from crocoiteeuclasecalicomatch16 import candidates


def main():
    b, d, src, n, f = data()
    a = read("data", weave)
    field = read("field", pop)
    bank = grid()
    matched = read("match", store)
    direct = read("direct", store)
    i, u, v = a["i"], a["u"], a["v"]
    pair = (a["actor"][i] == u) & (a["victim"][i] == v)
    ids = np.full((len(a["r"]), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    rev = ids[i, v, u]
    rows = []
    for k, _, _ in folds(b, src):
        vals = {}
        for tag, _, _, q in candidates(bank, k, field, direct):
            e = q - pair
            event = np.bincount(i, e) ** 2
            ordered = event + np.bincount(i, e**2)
            unordered = event + np.bincount(i, (e + e[rev]) ** 2) / 2
            side = event + (np.bincount(2 * i + u // 5, e).reshape(-1, 2) ** 2).sum(1)
            vals[tag] = np.c_[event, side, ordered, unordered][: len(src)]
        tests = [("motion", tag) for tag in ["ray", "shape", "lag", "swap"]] + [("ray", "wall")]
        compare(rows, d, n["r"], n["r"] >= 0, 0, "all", k[:-1], vals, tests, ["time", "side", "ordered", "unordered"])
        wins = {key[len(k) :]: ((p - matched["y"]) ** 2)[:, None] for key, p in matched.items() if key.startswith(k)}
        tests = []
        for name in ["plain", "return"]:
            tests.extend((name + role + "motion", "warp") for role in ["actor", "victim", "avg"])
            tests.append((name + "avgray", "warp"))
            tests.extend(
                (name + "avgmotion", name + choice)
                for choice in ["avgray", "avglag", "avgswap", "actormotion", "victimmotion"]
            )
        tests.append(("returnavgmotion", "plainavgmotion"))
        compare(rows, d, n["r"], n["r"] >= 0, 0, "all", k[:-1], wins, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecalicoeffect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
