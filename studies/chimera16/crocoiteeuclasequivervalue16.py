"""Compare paired survival to direct round heads with fixed or matching prices."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("land")) as a, np.load(store("bridge")) as net, np.load(store("net")) as direct:
        y = direct["y"][:, 0]
        truth = np.eye(4)[net["state"]]
        for split in SPLITS:
            k = split + "_"
            vals = {}
            for tag in ("roster", "range", "motion", "vision", "cover", "action", "lag", "swap", "other", "prior"):
                p = net[k + tag]
                err = ((p - truth) ** 2).sum(1)
                forecasts = [(p * net[k + name + "_price"]).sum(1) for name in ("roster", "range", "cover")]
                vals[tag] = np.c_[err, (np.column_stack(forecasts) - y[:, None]) ** 2]
                if tag in ("cover", "range", "roster"):
                    vals[tag + "Direct"] = np.c_[err, np.repeat(((direct[k + tag][:, 0] - y) ** 2)[:, None], 3, 1)]
            tests = [
                ("cover", "range"),
                ("cover", "roster"),
                ("vision", "motion"),
                ("cover", "vision"),
                ("lag", "vision"),
                ("swap", "vision"),
                ("other", "cover"),
                ("prior", "cover"),
                ("action", "cover"),
                ("cover", "coverDirect"),
                ("cover", "rangeDirect"),
                ("range", "rangeDirect"),
                ("cover", "rosterDirect"),
            ]
            for lag in (0, 16, 32):
                for scope, mask in [("all", a["lag"] == lag), ("first", (a["lag"] == lag) & a["first"])]:
                    compare(
                        rows,
                        d,
                        a["r"],
                        mask,
                        lag,
                        scope,
                        split,
                        vals,
                        tests,
                        ["survival", "rosterWin", "rangeWin", "coverWin"],
                    )
    df = pd.DataFrame(rows)
    df = df[~((df.endpoint == "survival") & df.design.str.endswith("Direct"))]
    df.to_csv(OUT / "crocoiteeuclasequivervalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
