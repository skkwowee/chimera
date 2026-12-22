"""Serandite. Evaluate the two-second support experiment."""

import numpy as np
import pandas as pd
from seranditelong16 import FILE
from seranditescore16 import development, forecast, g, m, read, scopes


def main():
    z, net, arms = read(FILE)
    d = development()[0]
    meta = d.iloc[z["r"]].reset_index(drop=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        direct = net[split + "_real"]
        scores = {}
        for name in ("pair", "joint", "wrong"):
            key = split + "_" + name
            if key not in arms:
                continue
            p, metrics = forecast(z, arms[key], 128, cv)
            scores[name] = np.c_[metrics[:, 2:], (p - z["win"]) ** 2, ((p + direct) / 2 - z["win"]) ** 2]
        for scope, i in scopes(z).items():
            for name in ("pair", "wrong"):
                if name not in scores:
                    continue
                g.summarize(
                    rows,
                    meta.iloc[i],
                    "brier",
                    split,
                    scope,
                    name + "_vs_joint",
                    ["first_victim", "death", "balance", "both", "many", "win", "blend"],
                    scores[name][i],
                    scores["joint"][i],
                )
        print(split, {k: v.mean(0).round(6).tolist() for k, v in scores.items()}, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "seranditejoint.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
