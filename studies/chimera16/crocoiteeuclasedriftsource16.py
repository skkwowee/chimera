"""Separate action contributions at fixed delays and report matched average across delays."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordmix16 import OUT, losses, score, units
from crocoiteeuclasedriftablate16 import DELAYS, SPLITS, TAGS, load, store


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    rows = []
    with np.load(store("clock")) as f, np.load(store("ablate")) as net:
        repeated = np.concatenate([r for _ in DELAYS])
        for split in SPLITS:
            overall = {k: [] for k in TAGS}
            masks = []
            for delay in DELAYS:
                k = str(delay) + "_"
                keep = f[k + "live"]
                masks.append(keep)
                groups = units(dict(r=ids), r, dict(all=keep))
                vals = {}
                for name in TAGS:
                    p = net[k + split + "_" + name]
                    vals[name] = losses(b["win"], p)
                    overall[name].append(vals[name])
                for ref in ("flags", "hp"):
                    score(rows, d, groups, split, str(delay), vals, ["win", "log"], ref)
            groups = units(dict(r=ids), repeated, dict(all=np.concatenate(masks)))
            for ref in ("flags", "hp"):
                score(
                    rows, d, groups, split, "pooled", {k: np.vstack(v) for k, v in overall.items()}, ["win", "log"], ref
                )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftsource.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
