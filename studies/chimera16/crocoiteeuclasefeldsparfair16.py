"""Head-to-head direct and competing-event forecasts on the same features."""

import numpy as np
import pandas as pd
from crocoiteeuclasefeldsparanswer16 import FILE, OUT, SPLITS, costs, data, load, predict, score, units
from crocoiteeuclasefeldsparmatch16 import FILE as DIRECT
from crocoiteeuclasefeldsparmatch16 import MODES
from crocoitefeednet16 import degrees


def main():
    b, z, d, plan = load()
    n, k, y, good, reply, lag, cuts, ids, r, t = data(b, z)
    s = b["s"]
    u = z["x"][s, 4]
    j = (1 - k[:, None] // 5) * 5 + np.arange(5)
    live = b["mask"][n, k]
    aim = degrees(u)[n[:, None], j, k[:, None]]
    clear = u[n[:, None], j, 14] <= 0
    ray = z["view"][s, 3][n[:, None], j, k[:, None]] & clear
    gap = (live & ray & (aim <= 55)).sum(1)
    multi = reply & (live.sum(1) > 1)
    slices = units(dict(r=ids), r, dict(multi=multi, blind=multi & (gap == 0), seen=multi & (gap >= 1)))
    rows = []
    with np.load(FILE) as a, np.load(DIRECT) as f:
        for split in SPLITS:
            models = {mode: f[split + "_" + mode] for mode in MODES}
            models.update(predict(a, split + "_cover", n, k))
            models["ensemble"] = (models["mix"] + models["direct"]) * 0.5
            val = {name: costs(p, y) for name, p in models.items()}
            for ref in ["direct", "mix", "react"]:
                score(
                    rows,
                    d,
                    slices,
                    split,
                    "who",
                    {k: v[:, 2:] for k, v in val.items()},
                    ["who", "log", "accuracy"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"clear": cuts["clear"]},
                    split,
                    "next",
                    {k: v[:, :2] for k, v in val.items()},
                    ["binary", "link"],
                    ref,
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasefeldsparfair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
