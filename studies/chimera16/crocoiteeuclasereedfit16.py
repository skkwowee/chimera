"""Refit the competing victim model with isolated orientations and response histories."""

import numpy as np
from crocoiteeuclasereednet16 import CLOCKS, SPLITS, batches, file, gpu, load, pack, path, predict, solve


def designs(a, f, h):
    j = str(h) + "_"
    yield "old", a["0_base"]
    for tag in ("now", "locked", "mid", "swap", "reverse", "flash", "smoke"):
        yield tag, f[j + tag]
    x = f[j + "now"]
    for tag in ("cue", "wrong", "prior"):
        v = f[j + tag]
        if tag == "cue":
            yield "motion", np.dstack([x, v[:, :, :8]])
            use = [8, 9, 14, 15, 20, 21]
            yield "sources", np.dstack([x, v[:, :, :8], v[:, :, use]])
            for label, start in (("nostep", 8), ("noshot", 14), ("nogive", 20)):
                yield label, np.dstack([x, np.delete(v, np.arange(start, start + 6), axis=2)])
        yield tag, np.dstack([x, v])


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    out = {}
    with np.load(file("turn")) as f:
        for h in CLOCKS:
            keep = a["ok"] & a[str(h) + "_valid"]
            for tag, state in designs(a, f, h):
                x = gpu(state)
                for split in SPLITS:
                    p = np.zeros_like(a["y"], float)
                    for tr, te in batches(b, split):
                        w = solve(x, live, y, tr & keep)
                        pack(p, predict(x, live, w), te)
                    p[~keep] = 0
                    assert np.isfinite(p).all()
                    out[split + "_" + str(h) + "_" + tag] = p
                print(h, tag)
    np.savez(file("fit"), **out)


if __name__ == "__main__":
    main()
