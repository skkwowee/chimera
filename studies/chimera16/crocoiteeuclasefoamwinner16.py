"""Compare direct clock and cohesion effects at matched delays and pooled within rounds."""

import numpy as np
import pandas as pd
from crocoiteeuclaseembersequence16 import drift, losses, score, units
from crocoiteeuclasefoamtime16 import OUT, SPLITS, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(drift("clock")) as c, np.load(store("roster")) as net, np.load(drift("ablate")) as base:
        for split in SPLITS:
            seen = []
            bank = {}
            for delay in (96, 192, 320):
                k = str(delay) + "_"
                live = c[k + "live"]
                key = k + split + "_"
                vals = {"flags": losses(b["win"], base[key + "flags"])}
                for tag in ("time", "stock", "shape", "both", "pressure", "link", "rotate"):
                    vals[tag] = losses(b["win"], net[key + tag])
                seen.append(r[live])
                for tag, x in vals.items():
                    bank.setdefault(tag, []).append(x[live])
                groups = units(dict(r=ids), r, dict(all=live))
                for ref in ("flags", "both", "link"):
                    score(rows, d, groups, split, str(delay), vals, ["win", "log"], ref)
            index = np.concatenate(seen)
            groups = units(dict(r=ids), index, dict(all=index >= 0))
            for ref in ("flags", "both", "link"):
                score(
                    rows,
                    d,
                    groups,
                    split,
                    "pooled",
                    {tag: np.vstack(v) for tag, v in bank.items()},
                    ["win", "log"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefoamwinner.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
