"""Direct winner updates using pooled candidate-pair covariates."""

import numpy as np
from crocoiteeuclaselarchprice16 import prices
from crocoiteeuclaseumberprice16 import matched, spread
from crocoiteeuclasexylempair16 import SPLITS, features, load, path, store


def main():
    b, _, _, _ = load()
    site = spread()
    empty = np.empty((len(site), 1, 0))
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("data")) as f:
        data = dict(f)
    out = {}
    mask = data["mask"].reshape(-1, 2, 25, 1)
    for tick in (0, 32):
        for tag in ("help", "cue", "aim"):
            x = features(data, tick, tag).reshape(len(mask), 2, 25, -1) * mask
            weighted = x[:, :, :, 26:27] * x
            pooled = np.concatenate([x.max(2), weighted.sum(2) / 4], 2)
            v = pooled[:, 0] - pooled[:, 1]
            for split in SPLITS:
                tmp, _ = matched(b, a, split, 32)
                out[f"{split}_{tick}_{tag}"] = prices(tmp, split, np.c_[site, v], empty[:, 0], empty)[:, 0]
            print(tick, tag)
    np.savez(store("direct"), **out)


if __name__ == "__main__":
    main()
