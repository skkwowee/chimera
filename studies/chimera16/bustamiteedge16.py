"""Bustamite. Compare role-specific projected line ablations.

Report one-second death risk separately for the shooter, living
teammates and living rivals. Exclude cases without a live teammate
from that comparison. Net balance uses independent marginals across
all ten slots. Series resampling conditions on predictions.
"""

import numpy as np
import pandas as pd
from bustamiteprice16 import FILE, development, g, law, m
from bustamiterole16 import FILE as OTHER


def main():
    with np.load(FILE) as f:
        z = dict(f)
    with np.load(OTHER) as f:
        for k in ("r", "u", "t"):
            np.testing.assert_array_equal(z[k], f[k])
        z.update(dict(f))
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    actor = np.arange(10) == z["u"][:, None]
    ally = np.arange(10) // 5 == z["u"][:, None] // 5
    live = z["live"]
    y = z["labels"][:, :, 3].astype(float)
    truth = np.eye(11)[5 + (y * (1 - 2 * ally.astype(int))).sum(1).astype(int)]
    rows = []
    for split in ("strict", "teams", "maps"):
        arms = {k: z[split + "_" + k][:, 3:40:4].astype(float) for k in ("stride", "focus", "else", "wrong", "current")}
        balance = {k: ((law(p, ally) - truth) ** 2).sum(1) for k, p in arms.items()}
        for role, scope in (("actor", actor), ("friend", ally & ~actor), ("rival", ~ally), ("all", live)):
            use = scope & live
            i = use.any(1)
            losses = {k: (((p - y) ** 2) * use).sum(1) / use.sum(1).clip(1) for k, p in arms.items()}
            for k in ("focus", "else", "wrong", "current"):
                names = ["death", "balance"] if role == "all" else ["death"]
                values = [np.c_[losses[tag], balance[tag]][i, : len(names)] for tag in (k, "stride")]
                g.summarize(rows, frame.iloc[i], "role", split, role, k + "_vs_stride", names, *values)
    pd.DataFrame(rows).to_csv(m.OUT / "bustamiteedge.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
