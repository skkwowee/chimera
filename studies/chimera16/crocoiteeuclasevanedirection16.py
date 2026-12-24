"""Absolute yaw break and conditional sign scores. Avoid duplicating player-reads."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import folds
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclasevanesector16 import OUT, data, read, store


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]
    rows = []

    m = read("model", store)
    i = m["i"]
    cue = m["step"] | m["fire"]
    anycue = cue.any(1)
    one = cue.sum(1) == 1
    both = m["both"]
    calm = np.abs(m["change"][:, 2]) < 3 / 40
    held = np.abs(m["change"]).max(1) < 3 / 40
    for k, _, _ in folds(b, src):
        for threshold in ["15", "10", "25"]:
            direction = m["d" + threshold]
            target = np.c_[direction == 0, direction < 0, direction > 0]
            active = direction != 0
            names = ["motion", "real"]
            if threshold == "15":
                names += ["geometry", "wrong", "step", "shot"]
            err = {}
            tests = [("real", tag) for tag in names if tag != "real"]
            for tag in names:
                p = m[k + tag + threshold]
                err[tag] = np.c_[
                    ((p[:, :3] - target) ** 2).sum(1),
                    (p[:, 0] - target[:, 0]) ** 2,
                    (p[:, 3] - target[:, 2]) ** 2,
                    (p[:, 3] >= 0.5) != target[:, 2],
                ]
            cases = dict(
                all=i >= 0,
                one=both & one,
                two=both & anycue,
                held=both & one & held,
                calm=both & one & calm,
                tight=m["tight"] & one,
                step=both & one & ~m["fire"].any(1),
                shot=both & one & m["fire"].any(1),
                anycue=anycue,
            )
            for scope, mask in cases.items():
                for cond in [True, False]:
                    sel = mask & active if cond else mask
                    if len(np.unique(r[i[sel]])) < 20:
                        continue
                    compare(
                        rows,
                        d,
                        r[i],
                        sel,
                        int(threshold),
                        scope,
                        k[:-1],
                        {key: v[:, 2:] if cond else v[:, :2] for key, v in err.items()},
                        tests,
                        ["sign", "miss"] if cond else ["joint", "stay"],
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevanedirection.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
