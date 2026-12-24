"""Development. Forecast one stable teammate aligning or none, excluding joint alignments."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrace16 import build, data, race, read, sat, store, weave
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("field", store)
    move = z["move"]
    l["eligible"] &= (move[:, 6] * 180 <= 5) & ~read("field", sat)["wall"].any(1)
    order, reads, h, count, alt = build(a, l)
    base = np.c_[z["base"][:, :5], z["vision"][:, :2]][order]
    motion = np.c_[move[:, :8]][order]
    cue = np.c_[z["gun"][:, :2], z["foot"][:, :2]][order]
    core = np.c_[base, motion]
    r = a["r"][reads]
    rows = []
    for tag, end in [("half", 28), ("full", 60)]:
        y = l["delay"][order] <= end
        hits = np.bincount(h, y)
        ok = (count >= 2) & (hits <= 1)
        test = ok & (reads < len(src))
        print(
            tag,
            test.sum(),
            hits[test].sum(),
            len(np.unique(r[test])),
            sum((count >= 2) & (hits > 1) & (reads < len(src))),
        )
        models = {}
        for name, x in dict(
            state=base, move=core, swap=np.c_[base, motion[alt]], sound=np.c_[core, cue], peer=np.c_[core, cue[alt]]
        ).items():
            for k, p in race(b, a, x, h, reads, ok, y, True):
                anyp = np.bincount(h, p)
                assert anyp.max() <= 1.000001
                models.setdefault(k, {})[name] = np.c_[
                    np.bincount(h, (p - y) ** 2) + (anyp - hits) ** 2, (anyp - hits) ** 2
                ]
        for k, vals in models.items():
            compare(
                rows,
                d,
                r,
                test,
                0,
                tag,
                k[:-1],
                vals,
                [("move", "state"), ("move", "swap"), ("sound", "move"), ("sound", "peer")],
                ["joint", "any"],
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixready.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
