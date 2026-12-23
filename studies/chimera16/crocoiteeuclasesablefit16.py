"""Fit matched observation models at both ends of each update."""

import numpy as np
from crocoiteeuclasesablenet16 import CLOCKS, SPLITS, batches, gpu, load, local, pack, path, predict, solve

TAGS = (
    "raw",
    "none",
    "timed",
    "strong",
    "dose",
    "lag",
    "rotate",
    "team",
    "flag",
    "rawmotion",
    "nonemotion",
    "dosemotion",
    "rotatemotion",
    "response",
)


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    y = gpu(a["y"])
    live = gpu(a["live"])
    out = {}
    with np.load(local("flash")) as f:
        for h in CLOCKS:
            keep = a["ok"] & a[str(h) + "_valid"]
            for tag in TAGS:
                for tick in (0, h):
                    x = gpu(f[str(tick) + "_" + tag])
                    for split in SPLITS:
                        p = np.zeros_like(a["y"], float)
                        for tr, te in batches(b, split):
                            w = solve(x, live, y, tr & keep)
                            pack(p, predict(x, live, w), te)
                        p[~keep] = 0
                        assert np.isfinite(p).all()
                        out[f"{split}_{h}_{tick}_{tag}"] = p
                print(h, tag)
    np.savez(local("fit"), **out)


if __name__ == "__main__":
    main()
