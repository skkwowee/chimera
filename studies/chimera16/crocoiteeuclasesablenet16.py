"""Competing early deaths, followed by a survivor-conditioned name forecast."""

import numpy as np
from crocoiteeuclasereednet16 import CLOCKS, OUT, SPLITS, batches, file, gpu, load, pack, path, predict, solve


def local(key):
    return OUT / ("crocoiteeuclasesable" + key + "-local.npz")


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
                early = a["y"].any(1) & (a["lag"] - h < margin)
                assert ((a["lag"][early & keep] - h) > 0).all()
                for stage, mask, label in [("early", keep, a["y"] & early[:, None]), ("late", keep & ~early, a["y"])]:
                    y = gpu(label)
                    for name, state in dict(old=a["0_base"], now=now, sequence=np.dstack([now, f[j + "cue"]])).items():
                        x = gpu(state)
                        for split in SPLITS:
                            p = np.zeros_like(a["y"], float)
                            for tr, te in batches(b, split):
                                w = solve(x, live, y, tr & mask)
                                pack(p, predict(x, live, w), te)
                            p[~keep] = 0
                            assert np.isfinite(p).all()
                            out[split + "_" + j + str(margin) + "_" + stage + "_" + name] = p
                        print(h, margin, stage, name)
    np.savez(local("net"), **out)


if __name__ == "__main__":
    main()
