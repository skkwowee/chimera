"""Select turns that were not already on a constant-angular-velocity path."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixlabel16 import bearings, project
from crocoiteeuclaseaixrace16 import build, data, read, sat, store, weave
from crocoiteeuclasearlesfit16 import folds
from crocoiteeuclasesateentime16 import OUT, compare


def main():
    b, d, src, *_ = data()
    a = read("data", weave)
    l = read("label", store)
    z = read("split", store)
    order, reads, h, count, alt = build(a, l)
    hidden = np.bincount(h, read("field", sat)["wall"][order].any(1)) == 0
    i, u = a["i"], a["u"]
    r = a["r"][reads]
    pose = a["x"][i, -1, u, 5:7]
    prev = a["x"][i, -2, u, 5:7]
    drift = (pose - prev + 180) % 360 - 180
    target = bearings(a)
    best = l["initial"].copy()
    rows = []
    for tick in range(4, 65, 4):
        yaw, pitch = np.deg2rad(pose + drift * tick / 8).T
        gaze = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        best = np.minimum(best, project(gaze, target))
        if tick not in [32, 64]:
            continue
        tag = "fast" if tick == 32 else "late"
        y = l["delay"][order] <= tick - 4
        eligible = (count > 1) & (reads < len(src)) & (np.bincount(h, y) == 1) & hidden
        projected = np.bincount(h, best[order] <= 12) > 0
        for k, _, _ in folds(b, src):
            prefix = k + tag
            vals = {
                name[len(prefix) :]: np.bincount(h, (p - y) ** 2)[:, None]
                for name, p in z.items()
                if name.startswith(prefix)
            }
            for scope, mask in [
                ("coast", eligible & projected),
                ("outside", eligible & ~projected),
                ("three", eligible & ~projected & (count >= 3)),
            ]:
                if k == "strict_":
                    print(tag, scope, mask.sum(), len(np.unique(r[mask])))
                compare(
                    rows,
                    d,
                    r,
                    mask,
                    0,
                    tag + scope,
                    k[:-1],
                    vals,
                    [("both", t) for t in ["still", "gaze", "fakegaze", "fakewalk"]],
                    ["brier"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixinertia.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
