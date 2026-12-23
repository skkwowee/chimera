"""Within-training series cross-fitting for replay stopping options."""

import numpy as np
from crocoiteeuclasetalcnet16 import OUT, SPLITS, batches, gpu, load, local, pack, path, predict, solve


def dest(key):
    return OUT / ("crocoiteeuclaseumber" + key + "-local.npz")


def inner(d, r):
    series, ix = np.unique(d.iloc[r].series, return_inverse=True)
    return np.random.default_rng(191).permutation(len(series))[ix] % 2


def main():
    b, z, d, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    part = inner(d, z["r"][b["s"]])
    out = {}
    with np.load(local("flash")) as f:
        for h, m in ((16, 32), (32, 32), (32, 16)):
            j = str(h) + "_"
            keep = a[j + "valid"]
            y = gpu(a["y"] & ((a["lag"] - h) >= m)[:, None])
            for tag in ("dosemotion", "response"):
                x = gpu(f[j + tag])
                for split in SPLITS:
                    n = len(b[split + "_tr"])
                    test = np.zeros_like(a["y"], float)
                    prob = np.zeros((n, len(test)), "f")
                    slot = np.zeros_like(prob, dtype=np.int8)
                    ix = 0
                    for tr, te in batches(b, split):
                        for side in (0, 1, 2):
                            use = tr & keep & a["ok"]
                            if side < 2:
                                use &= part != side
                            w = solve(x, live, y, use)
                            p = predict(x, live, w)
                            if side == 2:
                                pack(test, p, te)
                            else:
                                rows, cols = np.where(tr & (part == side))
                                assert not use[rows, cols].any()
                                v, q = p.max(2)
                                prob[ix + rows, cols] = v.cpu().numpy()[rows, cols]
                                slot[ix + rows, cols] = q.cpu().numpy()[rows, cols]
                        ix += len(tr)
                    assert not prob[b[split + "_te"]].any()
                    k = f"{split}_{h}_{m}_{tag}_"
                    out[k + "p"] = prob
                    out[k + "w"] = slot
                    out[k + "test"] = test
                print(h, m, tag)
    np.savez(dest("net"), **out)


if __name__ == "__main__":
    main()
