"""Postplant eye lines and heading history with past-only smoke and flash proxies."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasequiverland16 import north, panel, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("land")) as a, np.load(north("nav")) as n:
        x = a["pose"]
        r = a["r"]
        start = n["start"][a["i"]]
        tick = a["tick"]
        now = a["now"]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    out = {}
    for j, lag in enumerate((32, 16, 8, 0)):
        at = tick - np.minimum(now, lag)
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :5] = x[:, j, :, 2:7]
        pose[:, :, 5] = x[:, j, :, 0]
        pose[:, :, 11] = x[:, j, :, 7]
        wall, smoke = rays(meta, pose, (at - start) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=at + 1), archive, 0)
        flash = (duration - age / 64).clip(0)
        angle = degrees(pose)
        print(lag, wall.sum(), (wall & smoke).sum(), (flash > 0).sum(), flush=True)
        for key, val in dict(wall=wall, smoke=smoke, flash=flash, angle=angle).items():
            out[key + str(lag)] = val
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
