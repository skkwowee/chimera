"""Predict whether the next named victim still has at least 250 or 500 ms left."""

import numpy as np
from crocoiteeuclasereednet16 import CLOCKS, SPLITS, batches, file, gpu, load, pack, path, predict, solve


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    out = {}
    with np.load(file("turn")) as f:
        for h in CLOCKS:
            j = str(h) + "_"
            keep = a["ok"] & a[j + "valid"]
            now = f[j + "now"]
            for margin in (16, 32):
                y = gpu(a["y"] & ((a["lag"] - h) >= margin)[:, None])
                for name, state in dict(old=a["0_base"], now=now, sequence=np.dstack([now, f[j + "cue"]])).items():
                    x = gpu(state)
                    for split in SPLITS:
                        p = np.zeros_like(a["y"], float)
                        for tr, te in batches(b, split):
                            w = solve(x, live, y, tr & keep)
                            pack(p, predict(x, live, w), te)
                        p[~keep] = 0
                        assert np.isfinite(p).all()
                        out[split + "_" + j + str(margin) + "_" + name] = p
                    print(h, margin, name)
    np.savez(file("lead"), **out)


if __name__ == "__main__":
    main()
