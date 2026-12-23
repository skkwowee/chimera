"""Refit both endpoints after removing the same event channel."""

import numpy as np
from crocoiteeuclasequillnet16 import SPLITS, batches, features, gpu, load, pack, path, predict, solve

NAMES = ("gun", "steps", "damage")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    out = {}
    for h in (0, 16):
        valid = a[str(h) + "_valid"] & a["ok"]
        full = features(a, h, "cue")
        for j, name in enumerate(NAMES):
            x = gpu(np.delete(full, np.arange(4 * j, 4 * j + 4) - 12, axis=2))
            for split in SPLITS:
                p = np.zeros_like(a["y"], float)
                for tr, te in batches(b, split):
                    w = solve(x, live, y, tr & valid)
                    pack(p, predict(x, live, w), te)
                p[~valid] = 0
                out[split + "_" + str(h) + "_" + name] = p
            print(h, name)
    np.savez(path("omit"), **out)


if __name__ == "__main__":
    main()
