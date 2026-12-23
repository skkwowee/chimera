"""Round-weighted comparisons at matched decision times. Prior rows are within-round only."""

import numpy as np
import pandas as pd
from crocoiteeuclasecordvalue16 import OUT, H, prob, score, units
from crocoiteeuclasedriftnet16 import MODES, SPLITS, load, store


def losses(y, p):
    label = np.eye(3)[np.sign(y) + 1]
    return np.c_[((p - label) ** 2).sum(1), (p[:, 2] - p[:, 0] - np.sign(y)) ** 2]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    with np.load(store("data")) as f:
        keep = f["keep"]
        gap = f["gap"]
        y = f["net"]
    rows = []
    first = units(dict(r=ids), r, dict(all=keep, opening=keep & (gap == 0)))
    later = units(dict(r=ids), r, dict(repeat=gap > 0, fast=(gap > 0) & (gap <= 192), slow=gap > 192))
    with np.load(store("net")) as net:
        for split in SPLITS:
            for panel, names, groups, ref in (
                ("freeze", MODES[:11], first, "both"),
                (
                    "repeat",
                    (
                        "previous",
                        "restate",
                        "reaim",
                        "history",
                        "matchedboth",
                        "matchedold",
                        "matchedstate",
                        "matchedgeometry",
                    ),
                    later,
                    "matchedboth",
                ),
            ):
                vals = {}
                for name in names:
                    p = net[split + "_" + name]
                    vals[name] = np.column_stack(
                        [(p[:, 0].clip(0, 1) - b["win"]) ** 2, *[losses(y[:, h], prob(p, h)) for h in range(len(H))]]
                    )
                cols = ["win"] + [j + str(t) for t in H for j in ("law", "signed")]
                score(rows, d, groups, split, panel, vals, cols, ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasedriftscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
