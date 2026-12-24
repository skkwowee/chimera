"""Current and past postplant sight geometry, all ten slots."""

import numpy as np
from competition16 import degrees
from crocoiteeuclaserelayweight16 import panel, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("grid")) as f:
        x = f["x"]
        r = f["r"]
        tick = f["tick"]
        elapsed = f["elapsed"]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    out = {}
    for j, lag in enumerate((32, 16, 8, 0)):
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :5] = x[:, j, :, 2:7]
        pose[:, :, 5] = x[:, j, :, 0]
        pose[:, :, 11] = x[:, j, :, 7]
        out["angle" + str(lag)] = degrees(pose)
        if lag not in (0, 32):
            continue
        wall, smoke = rays(meta, pose, (elapsed - lag) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=tick - lag + 1), archive, 0)
        flash = (duration - age / 64).clip(0)
        print(lag, wall.sum(), (wall & smoke).sum(), (flash > 0).sum(), flush=True)
        for key, val in dict(wall=wall, smoke=smoke, flash=flash).items():
            out[key + str(lag)] = val
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
