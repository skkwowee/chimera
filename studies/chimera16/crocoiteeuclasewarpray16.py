"""As-of sight estimates and fold indices for extra training rounds only."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasenorthnet16 import panel
from crocoiteeuclasewarpsample16 import read, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, z, d, q, base, keep, site, plant = panel()
    extra = read("expand", store)
    r, tick, elapsed, x = [extra[k] for k in ["r", "tick", "elapsed", "x"]]
    # Same demo means identical eligibility for every training mask.
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    key = code[z["r"][b["s"]]]
    lookup = {k: i for i, k in enumerate(key)}
    ref = np.array([lookup[k] for k in code[r]])
    ix = np.array([lookup[k] for k in key])
    for name in ["strict", "teams", "maps"]:
        for tag in ["_tr", "_te"]:
            v = b[name + tag]
            np.testing.assert_array_equal(v[:, ix], v)
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{s}_{m}.npy") for s, m in d.groupby(["series", "demo"]).indices])
    out = dict(ref=ref)
    for j, lag in [(3, 0), (0, 32)]:
        pose = np.zeros((len(r), 10, 14), "f")
        pose[:, :, :5] = x[:, j, :, 2:7]
        pose[:, :, 5] = x[:, j, :, 0]
        pose[:, :, 11] = x[:, j, :, 7]
        wall, smoke = rays(meta, pose, (elapsed - lag) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=tick - lag + 1), archive, 0)
        for k, v in dict(wall=wall, smoke=smoke, flash=(duration - age / 64).clip(0), angle=degrees(pose)).items():
            out[k + str(lag)] = v
    np.savez(store("ray"), **out)


if __name__ == "__main__":
    main()
