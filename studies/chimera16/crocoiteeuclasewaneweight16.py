"""Train-only round weighting. Match total weight, hold all feature rows fixed."""

import numpy as np
from crocoiteeuclasewanelaw16 import data, folds, predict, store


def main():
    b, d, src, n, f, a, count, route = data()
    y = b["win"][src]
    sizes = np.bincount(n["r"])[n["r"]]
    out = {}
    for tag, m in dict(
        root=1 / np.sqrt(sizes),
        floor=1 / sizes.clip(5),
        clock=1 / (1 + n["age"] / 320),
        reverse=sizes,
        first=n["age"] == 32,
    ).items():
        for k, tr, te in folds(b, src):
            w = tr * m
            w = w * (tr.sum(1) / w.sum(1))[:, None]
            out[k + tag] = predict(route, y, w, te, 100)
        print(tag)
    np.savez(store("weight"), **out)


if __name__ == "__main__":
    main()
