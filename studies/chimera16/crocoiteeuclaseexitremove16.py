"""Control for the opponent most likely removed before a return."""

import numpy as np
import pandas as pd
from crocoiteeuclaseexitsource16 import FILE, GRID, OUT, PAIR, development, sample, score, units


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(PAIR) as p:
        q, s = b["q"], b["s"]
        i, h = a["i"], a["h"]

        def pack(v):
            x = np.zeros((len(q), 5))
            x[i, h] = v
            return x

        near = pack(np.exp(-b["x"][i, h, 82] * 2))
        for split in ("strict", "teams", "maps"):
            key = split + "_full"
            v = p[key]
            risk = pack(v[:, 6])
            keep = risk < risk.max(1, keepdims=True)
            for col, panel in [(1, "hurt64"), (4, "die128")]:
                y = pack(a["y"][:, col])
                groups = units(dict(r=z["r"][s]), q, dict(returns=y.sum(1) > 0))
                danger = pack(v[:, 4 if col == 1 else 7])
                full = pack(a[key][:, col])
                models = dict(
                    full=full,
                    near=near * keep,
                    second=danger * keep,
                    adjust=danger * (risk.sum(1, keepdims=True) - risk),
                    remove=full * keep,
                )
                cost = {}
                for name, x in models.items():
                    best = x == x.max(1, keepdims=True)
                    cost[name] = (1 - (best * y).sum(1) / best.sum(1))[:, None]
                score(rows, d, groups, split, panel, cost, ["error"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitremove.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
