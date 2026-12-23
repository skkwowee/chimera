"""Cross-fit early and refreshed danger inside each outer training set."""

import numpy as np
import torch
from crocoiteeuclasequillnet16 import predict
from crocoiteeuclaseumbernet16 import OUT, SPLITS, batches, gpu, inner, load, local, path, solve


def store(key):
    return OUT / ("crocoiteeuclaseverge" + key + "-local.npz")


def main():
    b, z, d, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    part = inner(d, z["r"][b["s"]])
    out = {}
    with np.load(local("flash")) as f:
        for h in (16, 32):
            keep = a["ok"] & a[str(h) + "_valid"]
            for tag in ("dosemotion", "response"):
                for tick in (0, h):
                    x = gpu(f[f"{tick}_{tag}"])
                    for split in SPLITS:
                        n = len(b[split + "_tr"])
                        dest = np.zeros((n, len(keep), 2), "f")
                        ix = 0
                        for tr, te in batches(b, split):
                            for side in (0, 1, 2):
                                use = tr & keep
                                if side < 2:
                                    use &= part != side
                                read = te if side == 2 else tr & (part == side)
                                assert not (read & use).any()
                                w = solve(x, live, y, use)
                                p = predict(x, live, w)
                                mass = p.reshape(len(tr), len(keep), 2, 5).sum(3).cpu().numpy()
                                dest[ix : ix + len(tr)][read] = mass[read]
                            ix += len(tr)
                        assert np.isfinite(dest).all()
                        assert (dest.sum(2)[(b[split + "_tr"] | b[split + "_te"]) & keep] > 0).all()
                        out[f"{split}_{h}_{tick}_{tag}"] = dest
                    print(h, tag, tick, torch.cuda.max_memory_allocated())
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
