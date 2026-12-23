"""Score the entire roster law and compare to conditional branch and field models."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetfield16 import FILE as FIELD
from crocoiteeuclasegarnetmass16 import CHAIN, branch
from crocoiteeuclasegarnetscore16 import BOARD, OUT, distribution, load, losses, score
from crocoiteeuclasehelixlaw16 import FILE as LAW
from crocoiteeuclasehelixlaw16 import NET, SIDE, SPLITS
from crocoiteeuclasehelixpath16 import FILE as PATH


def models(a, f, key):
    return {k[len(key) :]: v[k] for v in (a, f) for k in v if k.startswith(key)}


def independent(rate):
    return -np.expm1(-rate.astype(float).sum((2, 3)))


def main():
    rows = []
    b, z, d, plan = load()
    y = b["y"].any(2).astype(float)
    truth = distribution(y)
    count = np.eye(3)[y.sum(1).astype(int).clip(max=2)]
    both = y[:, :5].any(1) & y[:, 5:].any(1)
    with (
        np.load(LAW) as a,
        np.load(PATH) as f,
        np.load(FIELD) as h,
        np.load(BOARD) as c,
        np.load(CHAIN) as e,
        np.load(NET) as n,
    ):
        for split in SPLITS:
            key = split + "_"
            bank = models(a, f, key)
            board = c[key + "base_table"]

            def cost(p, mass, board=board):
                return np.c_[
                    ((p - y) ** 2).sum(1),
                    ((p - y) @ SIDE) ** 2,
                    ((mass - truth) ** 2).sum(1),
                    -np.log((mass * truth).sum(1).clip(1e-12)),
                    losses(b["win"], (mass * board).sum(1)),
                ]

            costs = {k: cost(v[:, :10], v[:, 10:21]) for k, v in bank.items()}
            for k in ("fixed", "clock", "blind", "quarter"):
                p = independent(n[key + k])
                costs[k + "_free"] = cost(p, distribution(p))
            raw = h[key + "field"].astype(float)
            costs["field"] = cost(raw[:, :10], raw[:, 55:])
            _, _, p, mass = branch(e[key + "chain"])
            costs["chain"] = cost(p, mass)
            freq = {k: np.c_[((v[:, 31:34] - count) ** 2).sum(1), (v[:, 34] - both) ** 2] for k, v in bank.items()}
            refs = dict(
                clock=list(costs),
                field=["shift", "react", "separate", "quarter", "fixed"],
                shift=["shift_flat", "react", "level"],
                react=["react_flat", "separate"],
            )
            for ref, others in refs.items():
                sel = dict.fromkeys([ref, *others])
                scope = plan if ref == "field" else {"all": plan["all"]}
                score(
                    rows,
                    d,
                    scope,
                    split,
                    "roster",
                    {k: costs[k] for k in sel},
                    ["dead", "swing", "pmf", "log", "win", "nll"],
                    ref,
                )
                if ref in freq:
                    score(
                        rows,
                        d,
                        scope,
                        split,
                        "frequency",
                        {k: freq[k] for k in sel if k in freq},
                        ["count", "both"],
                        ref,
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasehelixscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
