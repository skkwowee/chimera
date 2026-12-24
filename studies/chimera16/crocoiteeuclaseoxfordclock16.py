"""Target the winning side in each time bin. Share auxiliary mark labels across both fits."""

import numpy as np
from crocoiteeuclaseoxfordnet16 import CORE, JOINT, data, folds, read, store, train, weave


def main():
    b, *_ = data()
    a = read("data", weave)
    z = read("features", store)
    r = a["r"][z["read"]]
    quick = a["dt"][z["read"]] <= 32
    out = {}
    x = np.concatenate([z[name] for name in CORE.split()], 2)
    for name, mask in [("early", quick), ("late", ~quick)]:
        subset = {**z, "mask": z["mask"].copy()}
        subset["mask"][:, 0] &= mask
        for k, tr, te in folds(b, a["src"][z["read"]]):
            out[k + name] = np.mean(
                [train(x, subset, r, tr, te, JOINT, seed, steps=(50,))[50] for seed in (29, 190, 464)], axis=0
            )
        print(name, flush=True)
    np.savez(store("clock"), **out)


if __name__ == "__main__":
    main()
