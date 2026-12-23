"""Can a named return forecast distinguish an exposed responder?
All landmarks in primary scores. Conditional diagnostic selects known returns."""

import numpy as np
import pandas as pd
from crocoiteeuclaseflankscore16 import score, units
from crocoiteeuclasegarnetwatch16 import CHAIN, OUT, SPLITS, load, probabilities, target


def main():
    rows = []
    b, z, d, plan = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    v, reply, lost, lag, delay = target(b)
    given = units(dict(r=ids), r, dict(reply=reply.any(1)))
    with np.load(CHAIN) as a:
        for split in SPLITS:
            costs = {}
            selected = {}
            for mode in ("plain", "deep", "binary", "named", "rotate", "chain"):
                p, q, m = probabilities(a[split + "_" + mode], v)
                for name, death in ((mode, q), (mode + "_product", m)):
                    late = p * death - lost
                    held = p * (1 - death) - (reply & ~lost)
                    costs[name] = np.c_[
                        (p.sum(1) - reply.sum(1)) ** 2,
                        late.sum(1) ** 2,
                        held.sum(1) ** 2,
                        (late**2).sum(1),
                        (held**2).sum(1),
                    ]
                    selected[name] = (((death * reply).sum(1) - lost.sum(1)) ** 2)[:, None]
            for ref, keys in dict(
                deep=["chain"],
                plain=["named", "binary"],
                named=["rotate", "binary", "named_product"],
                chain=["chain_product"],
            ).items():
                which = [ref, *keys]
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "survival",
                    {k: costs[k] for k in which},
                    ["reply", "lost", "held", "lost_actor", "held_actor"],
                    ref,
                )
                score(rows, d, given, split, "given", {k: selected[k] for k in which}, ["responder"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetreply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
