"""Estimate lines, smoke, flash and first-person angles on either side of the death."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasebobbindata16 import data, read, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, *_ = data()
    o = read("data", store)
    r = o["r"]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    out = {}
    for lag in [0, 8, 16, 24, 32, 40, 48, 56, 64]:
        x = o["x"][:, 64 - lag]
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :5] = x[:, :, 2:7]
        pose[:, :, 5] = x[:, :, 0]
        pose[:, :, 11] = x[:, :, 7]
        wall, smoke = rays(meta, pose, (o["elapsed"] - lag) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=o["tick"] - lag + 1), archive, 0)
        for k, v in dict(wall=wall, smoke=smoke, flash=(duration - age / 64).clip(0), angle=degrees(pose)).items():
            out[k + str(lag)] = v
        print(lag, flush=True)
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
