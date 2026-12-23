"""Matched pre/post histories for the two competing windows. Late fits use training survivors."""

import numpy as np
from crocoiteeuclasesablenet16 import OUT, SPLITS, batches, gpu, load, local, pack, path, predict, solve


def cache(key):
    return OUT / ("crocoiteeuclasetalc" + key + "-local.npz")


PANELS = ((32, 16), (16, 32), (32, 32))
TAGS = ("nonemotion", "dosemotion", "response")


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    out = {}
    with np.load(local("flash")) as f:
        for h, m in PANELS:
            keep = a["ok"] & a[str(h) + "_valid"]
            early = a["y"].any(1) & (a["lag"] - h < m)
            for stage, mask, label in [("early", keep, a["y"] & early[:, None]), ("late", keep & ~early, a["y"])]:
                y = gpu(label)
                for tag in TAGS:
                    for tick in (0, h):
                        x = gpu(f[str(tick) + "_" + tag])
                        for split in SPLITS:
                            p = np.zeros_like(a["y"], float)
                            for tr, te in batches(b, split):
                                w = solve(x, live, y, tr & mask)
                                pack(p, predict(x, live, w), te)
                            p[~a[str(h) + "_valid"]] = 0
                            assert np.isfinite(p).all() and not p[~a["live"]].any()
                            out[f"{split}_{h}_{m}_{stage}_{tick}_{tag}"] = p
                        print(h, m, stage, tick, tag)
    np.savez(cache("net"), **out)


if __name__ == "__main__":
    main()
