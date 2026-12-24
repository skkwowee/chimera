"""Future lines of fire sampled between quarter-second samples, used strictly as labels."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasevanesector16 import data, store
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    meta = d.iloc[n["r"]].reset_index(drop=True)
    out = {}
    for lag in [8, 24, 40, 56]:
        x = n["x"][:, 1] if lag < 0 else n["future"][:, lag // 8 - 1]
        pose = np.zeros((len(x), 10, 14), "f")
        pose[:, :, :5] = x[:, :, 2:7]
        pose[:, :, 5] = x[:, :, 0]
        pose[:, :, 11] = x[:, :, 7]
        valid = (x[:, :, 0] > 0).any(1)
        wall, smoke = rays(meta, pose, (n["elapsed"] + lag * valid) / 64)
        duration, age, _, _ = clock(dict(r=n["r"], tick=n["tick"] + lag + 1), archive, 0)
        clear = wall & ~smoke & valid[:, None, None]
        aim = degrees(pose)
        out["clear" + str(lag)] = clear
        out["ready" + str(lag)] = clear & (aim <= 15) & (duration - age / 64 <= 0)[:, :, None]
        print(lag, clear.sum())
    np.savez(store("mid"), **out)


if __name__ == "__main__":
    main()
