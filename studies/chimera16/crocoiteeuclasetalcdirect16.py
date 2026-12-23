"""Direct team pressure updates from identical per-player feature histories."""

import numpy as np
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclasereedscore16 import matched, spread
from crocoiteeuclasetalcfit16 import MODES, SPLITS, cache, load, local, path, state


def main():
    b, _, _, _ = load()
    site = spread()
    empty = np.empty((len(site), 1, 0))
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    with np.load(local("flash")) as f, np.load(cache("graph")) as g:
        for tag in MODES:
            for h in (0, 32):
                x = state(f, g, h, tag).astype(float) * a["live"][:, :, None]
                side = x[:, :5].sum(1) - x[:, 5:].sum(1)
                for split in SPLITS:
                    tmp, _ = matched(b, a, split, 32)
                    out[f"{split}_{h}_{tag}"] = prices(tmp, split, np.c_[site, side], empty[:, 0], empty)[:, 0]
            print(tag)
    np.savez(cache("direct"), **out)


if __name__ == "__main__":
    main()
