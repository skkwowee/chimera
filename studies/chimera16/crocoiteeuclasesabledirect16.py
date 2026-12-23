"""Same risk set, same living players, same clock for direct round updates."""

import numpy as np
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclasereednet16 import CLOCKS, SPLITS, load, path
from crocoiteeuclasereedscore16 import matched, spread
from crocoiteeuclasesablenet16 import local


def boards(h):
    with np.load(local("flash")) as f:
        for tag in ("raw", "none", "dose", "dosemotion", "rawmotion", "response"):
            for t in (0, h):
                key = str(t) + "_" + tag
                yield key, f[key].astype(float)


def main():
    b, _, _, _ = load()
    empty = np.empty((len(b["s"]), 1, 0))
    site = spread()
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    for h in CLOCKS:
        for tag, x in boards(h):
            state = x * a["live"][:, :, None]
            diff = state[:, :5].sum(1) - state[:, 5:].sum(1)
            for split in SPLITS:
                tmp, _ = matched(b, a, split, h)
                out[split + "_" + str(h) + "_" + tag] = prices(tmp, split, np.c_[site, diff], empty[:, 0], empty)[:, 0]
            print(h, tag)
    np.savez(local("direct"), **out)


if __name__ == "__main__":
    main()
