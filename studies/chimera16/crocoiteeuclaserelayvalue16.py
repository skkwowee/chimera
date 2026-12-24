"""Fixed-grid round scores and casualty value transfer, clustered by series."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import OUT, SPLITS, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("grid")) as n, np.load(store("exchange")) as net, np.load(store("pair")) as a:
        r = n["r"]
        covered = (
            np.bincount(
                a["i"], weights=(a["held"] & a["hidden"] & ~a["missing"] & (a["step"] | a["fire"])), minlength=len(r)
            )
            > 0
        )
        y = net["y"]
        target = np.eye(4)[net["state"]]
        for split in SPLITS:
            k = split + "_"
            vals = {}
            for name in ("static", "access", "stale", "vision", "teams", "range", "cue", "wrong"):
                raw = net[k + name]
                p = raw[:, 1:]
                np.testing.assert_allclose(p.sum(1), 1)
                prices = [(p * net[k + h + "Price"]).sum(1) for h in ("access", "vision")]
                vals[name] = np.c_[
                    ((p - target) ** 2).sum(1), (raw[:, 0] - y) ** 2, (prices[0] - y) ** 2, (prices[1] - y) ** 2
                ]
                if name in ("access", "vision", "cue"):
                    vals[name + "Direct"] = np.c_[vals[name][:, :2], np.repeat(vals[name][:, 1, None], 2, 1)]
            tests = [
                ("access", "static"),
                ("vision", "access"),
                ("stale", "vision"),
                ("teams", "vision"),
                ("range", "teams"),
                ("cue", "range"),
                ("wrong", "cue"),
                ("cue", "vision"),
                ("vision", "visionDirect"),
                ("cue", "cueDirect"),
                ("vision", "accessDirect"),
            ]
            for scope, mask in dict(all=r >= 0, start=n["age"] == 32, cued=covered).items():
                compare(rows, d, r, mask, 0, scope, split, vals, tests, ["law", "direct", "accessPrice", "visionPrice"])
    df = pd.DataFrame(rows)
    df = df[~(df.design.str.endswith("Direct") & df.endpoint.isin(["law", "direct"]))]
    df.to_csv(OUT / "crocoiteeuclaserelayvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
