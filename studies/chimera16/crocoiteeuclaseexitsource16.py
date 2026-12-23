"""First responder identity given a return, plus prospective return risk.
Ties in demo events use file order. No attacker's identity is player information."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import score, units
from crocoiteeuclaseexitconditional16 import FILE as COND
from crocoiteeuclaseexitgrid16 import PAIR
from crocoiteeuclaseexitnet16 import FILE as NET
from crocoiteeuclaseexitreturn16 import FILE, GRID, NAMES, OUT, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(GRID) as b, np.load(PAIR) as p, np.load(NET) as f, np.load(COND) as c:
        q, s = b["q"], b["s"]
        i, h = a["i"], a["h"]
        np.testing.assert_array_equal(p["v"], b["v"][i, h])
        meta = dict(r=z["r"][s])

        def pack(v):
            x = np.zeros((len(q), 5))
            x[i, h] = v
            return x

        x = b["x"][i, h]
        truth = a["y"]
        frag = b["y"][:, 0] > 0
        groups = units(meta, q, dict(all=q >= 0, killers=frag))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pair = p[key + "full"]
            kill = f[key + "full"][:, 0]
            for col, name in enumerate(NAMES):
                y = pack(truth[:, col])
                occurred = y.sum(1)
                assert occurred.max() == 1
                known = units(meta, q, dict(returns=occurred > 0))
                models = {k[len(key) :]: pack(a[k][:, col]) for k in a.files if k.startswith(key)}
                ranks = dict(
                    **models,
                    near=pack(np.exp(-x[:, 82] * 2)),
                    pair=pack(pair[:, 4 if col < 3 else 7]),
                    uniform=pack(np.ones(len(i))),
                    aim=pack(0.01 + x[:, 62]),
                )
                scores = {}
                for mode, v in ranks.items():
                    prob = v / v.sum(1, keepdims=True).clip(1e-15)
                    best = v == v.max(1, keepdims=True)
                    scores[mode] = np.c_[((prob - y) ** 2).sum(1), 1 - (best * y).sum(1) / best.sum(1)]
                score(rows, d, known, split, name, scores, ["source", "error"], "full")
                rates = {k: v.sum(1).clip(0, 1) for k, v in models.items()}
                if col == 4:
                    rates["victim"] = c[key + "full"][:, 4]
                    rates["direct"] = f[key + "full"][:, 6] / (f[key + "full"][:, [5, 6]].sum(1).clip(1e-10))
                    rates["blend"] = (rates["full"] + rates["victim"]) / 2
                costs = {k: np.c_[(v - occurred) ** 2, (v * kill - occurred) ** 2] for k, v in rates.items()}
                score(
                    rows,
                    d,
                    {"killers": groups["killers"]},
                    split,
                    name,
                    {k: v[:, :1] for k, v in costs.items()},
                    ["given_kill"],
                    "full",
                )
                cost = {k: v[:, 1:] for k, v in costs.items()}
                if col == 4:
                    cost["raw"] = ((f[key + "full"][:, 6] - occurred) ** 2)[:, None]
                score(rows, d, {"all": groups["all"]}, split, name, cost, ["joint"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseexitsource.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
