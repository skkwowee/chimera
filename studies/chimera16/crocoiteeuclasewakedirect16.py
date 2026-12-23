"""Same features pooled by living team for direct winner prediction."""

import numpy as np
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclasereedscore16 import matched, spread
from crocoiteeuclasewakenet16 import SPLITS, features, load, local, path, store

DIRECT = ("f0", "f5", "f6", "f7", "rotate", "turn", "drift", "signed", "both")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    site = spread()
    empty = np.empty((len(site), 1, 0))
    out = {}
    with np.load(local("flash")) as f, np.load(store("data")) as g:
        for tag in DIRECT:
            for tick in (0, 32):
                x = features(f, g, tick, tag).astype(float) * a["live"][:, :, None]
                v = x[:, :5].sum(1) - x[:, 5:].sum(1)
                for split in SPLITS:
                    tmp, _ = matched(b, a, split, 32)
                    out[f"{split}_{tick}_{tag}"] = prices(tmp, split, np.c_[site, v], empty[:, 0], empty)[:, 0]
            print(tag)
    np.savez(store("direct"), **out)


if __name__ == "__main__":
    main()
