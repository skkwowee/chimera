"""Pair-specific forecast quality conditional on source events at +16."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoitekyaniteclean16 import FILE
from crocoitekyanitenet16 import FILE as NET
from crocoitekyanitenet16 import development, sample
from crocoitekyanitereact16 import response


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as a, np.load(NET) as b:
        s = b["s"]
        np.testing.assert_array_equal(s, a["s"])
        f = response(z, b, True)("event")
        step, shot, seen = f[:, 3:6].T > 0
        q = b["q"]
        hidden = (~seen) & (~b["visible"])
        groups = units(
            dict(r=z["r"][s]),
            q,
            dict(
                step=step,
                shot=shot,
                quiet=~step & ~shot,
                unseen_step=step & hidden,
                unseen_shot=shot & hidden,
                seen=seen,
            ),
        )
        truth = b["target"].reshape(-1, 2)
        for split in ("strict", "teams", "maps"):
            costs = {}
            for mode in ("event", "vision", "step", "shot", "wrong", "early", "both"):
                p = a[split + "_" + mode].reshape(-1, 2)
                e = p - truth
                costs[mode] = np.c_[e.sum(1) ** 2, e**2]
            score(rows, d, groups, split, "source", costs, ["kill", "safe", "trade"], "event")
    pd.DataFrame(rows).to_csv(OUT / "crocoitekyanitesub.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
