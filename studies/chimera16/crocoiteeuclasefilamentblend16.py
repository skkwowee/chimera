"""Compare competing objective states and corrections with fixed feature groups."""

import numpy as np
import pandas as pd
from crocoiteeuclasefilamentfit16 import OUT, data, read, store
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, d, src, n, *_ = data()
    r = n["r"]
    y = b["win"][src]
    f = read("fit", store)
    rows = []

    race = read("race", store)
    for k, _, warp in forecasts(b, src):
        direct = f[k + "nowdirect"]
        base = f[k + "basedirect"]
        mass = f[k + "nowmass"]
        bare = f[k + "basemass"]
        price = f[k + "nowprice"]
        route = f[k + "baseprice"]
        scores = {"warp": warp}
        for name in ["plain", "terminal", "clock", "touch", "both", "attempt"]:
            scores[name] = warp + 0.5 * (race[k + name] - direct)
        scores["route"] = warp + 0.5 * ((bare * route).sum(1) - base)
        scores["actors"] = warp + 0.5 * ((mass * route).sum(1) - base)
        scores["switch"] = warp + 0.5 * ((mass * price).sum(1) - base)
        scores["aim"] = warp + 0.5 * (direct - base)
        scores["increment"] = warp + 0.5 * ((mass - bare) * route).sum(1)
        values = {}
        for name, p in scores.items():
            q = p.clip(0.001, 0.999)
            values[name] = np.c_[(q - y) ** 2, -y * np.log(q) - (1 - y) * np.log1p(-q)]
        tests = (
            [(name, "warp") for name in values if name != "warp"]
            + [(name, "plain") for name in values if name not in ["plain", "warp"]]
            + [("actors", "route"), ("actors", "switch")]
        )
        for scope, mask in [
            ("all", r >= 0),
            ("early", n["age"] < 640),
            ("mid", (n["age"] >= 640) & (n["age"] < 1280)),
            ("late", n["age"] >= 1280),
        ]:
            compare(rows, d, r, mask, 0, scope, k[:-1], values, tests, ["win", "logloss"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefilamentblend.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
