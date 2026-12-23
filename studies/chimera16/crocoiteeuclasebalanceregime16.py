"""Fixed per-fold scales vs the legacy fold-dependent objective.
Includes a matched loss comparison and a map-wise accounting identity."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancefixed16 import FILE as FIX
from crocoiteeuclasebalancefixed16 import MODES
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, SEEDS, development, measures, pack, sample, score, units


def predictions(a, f, key, modes=MODES):
    out = {k: pack(a, a[key + k].mean(0)[:, 0]) for k in ("strong", "base", "both")}
    for k in modes:
        out[k] = pack(a, np.stack([f[key + k + str(seed)] for seed in SEEDS]).mean(0)[:, 0])
    return out


def main():
    rows = []
    diagnostics = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(FIX) as f:
        q = a["q"]
        ids = z["r"][a["s"]]
        meta = d.iloc[ids[q]]
        weight = 1 / np.bincount(q)[q]
        groups = units(dict(r=ids), q, dict(all=q >= 0, active=a["duels"] > 0))
        truth = a["actual"]
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = predictions(a, f, key)
            loss = {k: measures(truth, v, a["project"], a[key + "combat"], a["win"]) for k, v in pp.items()}
            for ref in ("strong", "base", "medium", "strict"):
                score(rows, d, groups if ref == "strong" else {"all": groups["all"]}, split, ref, loss, NAMES, ref)
            for name, ix in meta.groupby("map").indices.items():
                w = weight[ix]
                for mode, v in loss.items():
                    agg = np.average(v[ix], axis=0, weights=w)
                    diagnostics.append(
                        dict(
                            split=split,
                            map=name,
                            n=len(np.unique(q[ix])),
                            mode=mode,
                            **dict(zip(NAMES, agg, strict=True)),
                        )
                    )
    for label, table in (("regime", rows), ("audit", diagnostics)):
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasebalance" + label + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
