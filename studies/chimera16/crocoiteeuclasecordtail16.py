"""Is the five- or ten-second signal entirely explained by the initial exchange?"""

import numpy as np
import pandas as pd
from crocoiteeuclasecordforecast16 import MODES, store
from crocoiteeuclasecordhorizon16 import H
from crocoiteeuclasecordmix16 import OUT, SPLITS, bow, load, losses, score, shift, units


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(store("horizon")) as f:
        f = dict(f)
    keep = f["keep"]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(store("forecast")) as net, np.load(bow("price")) as anchor:
        for split in SPLITS:
            k = split + "_"
            base = anchor[k + "base"]
            for h, limit in enumerate(H):
                for j in range(h):
                    y = f["net"][:, h] - f["net"][:, j]
                    vals = {}
                    ref = None
                    for name in MODES:
                        p = net[k + name]
                        delta = p[:, h + 1] - p[:, j + 1]
                        if name == "state":
                            ref = delta
                        win = shift(base, 1 / (1 + np.exp(-(delta - ref))), np.full(len(base), 0.5), 0.7)
                        vals[name] = np.c_[(y - delta) ** 2, losses(b["win"], win)]
                    for baseline in ("geometry", "state"):
                        score(
                            rows, d, groups, split, str(H[j]) + "-" + str(limit), vals, ["net", "win", "log"], baseline
                        )
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordtail.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
