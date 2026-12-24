"""Sight estimates at each approach or touch and later scoring points, excluding ended rounds."""

import numpy as np
from competition16 import degrees
from crocoiteeuclaseweftdata16 import data, read, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    o = read("tap", store)
    r = o["r"]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    out = {}
    for lag in [-16, 0, 16, 32, 64]:
        pos = np.where(o["valid"][:, 32 + lag], lag, 0)
        x = o["x"][np.arange(len(r)), 32 + pos]
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :5] = x[:, :, 2:7]
        pose[:, :, 5] = x[:, :, 0]
        pose[:, :, 11] = x[:, :, 7]
        wall, smoke = rays(meta, pose, (o["elapsed"] + pos) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=o["tick"] + pos + 1), archive, 0)
        for k, v in dict(wall=wall, smoke=smoke, flash=(duration - age / 64).clip(0), angle=degrees(pose)).items():
            out[k + str(lag)] = v
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
