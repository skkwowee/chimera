"""Rebuild sight and impairment as of each individual replay clock."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasespooldata16 import bobbin, data, read, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    _, d, *_ = data()
    o = read("data", store)
    r = o["r"]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    x = o["x"][:, -1]
    pose = np.zeros((len(r), 10, 14), "f")
    pose[:, :, :5] = x[:, :, 2:7]
    pose[:, :, 5] = x[:, :, 0]
    pose[:, :, 11] = x[:, :, 7]
    wall, smoke = rays(meta, pose, o["elapsed"] / 64)
    duration, age, _, _ = clock(dict(r=r, tick=o["tick"] + 1), archive, 0)
    out = dict(wall=wall, smoke=smoke, flash=(duration - age / 64).clip(0), angle=degrees(pose))
    ref = read("ray", bobbin)
    for k, v in out.items():
        np.testing.assert_allclose(v[o["lag"] == 32], ref[k + "0"], atol=1e-6)
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
