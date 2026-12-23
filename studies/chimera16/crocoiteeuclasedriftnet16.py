"""Matched forecasts of post-32 outcomes using a previous contact, +16 or +32 data."""

import numpy as np
from crocoiteeuclasecordforecast16 import SPLITS, fit, gpu
from crocoiteeuclasedriftdata16 import load, store

MODES = (
    "state",
    "geometry",
    "early",
    "recent",
    "wrong",
    "both",
    "old",
    "health",
    "refit",
    "motion",
    "joint",
    "previous",
    "restate",
    "reaim",
    "history",
)


def design(f, name):
    p = f["prev"]

    def block(t, *keys):
        return np.column_stack([f[str(t) + "_" + k] for k in keys])

    s = block(32, "state")
    g = block(32, "geometry")
    v = block(32, "early", "recent")
    old = block(16, "geometry", "early", "recent")
    if name == "state":
        return s
    if name == "geometry":
        return np.c_[s, g]
    if name in ("early", "recent"):
        return np.c_[s, g, block(32, name)]
    if name == "wrong":
        return np.c_[s, g, block(32, "wrong", "swap")]
    if name == "both":
        return np.c_[s, g, v]
    if name == "old":
        return np.c_[block(16, "state"), old]
    if name == "health":
        return np.c_[s, old]
    if name == "refit":
        return np.c_[s, g, block(16, "early", "recent")]
    if name == "motion":
        return np.c_[s, g, block(16, "geometry")]
    if name == "joint":
        return np.c_[s, g, v, old]
    if name == "previous":
        return np.c_[s, g, v][p]
    if name == "restate":
        return np.c_[s, g[p], v[p]]
    if name == "reaim":
        return np.c_[s, g, v[p]]
    if name == "history":
        return np.c_[s, g, v, g[p], v[p]]
    raise KeyError(name)


def main():
    b, _, _, _ = load()
    with np.load(store("data")) as f:
        f = dict(f)
    y = f["net"]
    target = np.c_[b["win"], y, y > 0, y < 0].astype(float)
    out = {}
    for name in MODES:
        x = gpu(design(f, name))
        keep = f["keep"] if name not in ("previous", "restate", "reaim", "history") else f["gap"] > 0
        for split in SPLITS:
            out[split + "_" + name] = fit(b, split, x, target, keep, f["32_state"].shape[1])
            if name in ("both", "state", "old", "geometry"):
                out[split + "_matched" + name] = fit(b, split, x, target, f["gap"] > 0, f["32_state"].shape[1])
        print(name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
