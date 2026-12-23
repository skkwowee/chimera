"""Separate occluded geometry from camera angle and very recent contact.
Every filter uses only sampled poses through +32."""

import numpy as np
import pandas as pd
from crocoiteazuriteaudit16 import FILE, NAMES, OUT, development, sample, score, top, units


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as a:
        q, u, v = a["q"], a["u"], a["v"]
        s = a["s"][q]
        frame = dict(r=z["r"][a["s"]])
        either = z["view"][s, 7, u, v] | z["view"][s, 7, v, u]
        screened = z["veil"][s, 7, u, v] | z["veil"][s, 7, v, u]
        past = np.stack([z["view"][s, h, u, v] | z["view"][s, h, v, u] for h in range(3, 8)]).any(0)
        masks = dict(blocked=~either, noview=~past, wall=~either & ~screened, angle=either & ~a["visible"])
        j = [0, 5, 6, 7]
        y = a["y"][:, j]
        for split in ("strict", "teams", "maps"):
            probs = {k: a[split + "_" + k][:, j] for k in ("full", "base", "mute")}
            score(
                rows,
                d,
                units(frame, q, masks),
                split,
                "pair",
                {k: (p - y) ** 2 for k, p in probs.items()},
                [NAMES[h] for h in j],
                "full",
            )
            for scope, mask in masks.items():
                ids = np.unique(q[mask])
                rank = units(frame, ids, {scope: ids >= 0})
                costs = {
                    k: np.column_stack([1 - y[top(p[:, h], q, mask), h] for h in range(len(j))])
                    for k, p in probs.items()
                }
                score(rows, d, rank, split, "miss", costs, [NAMES[h] for h in j], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteazuriteblind.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
