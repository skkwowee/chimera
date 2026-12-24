"""Recover later states at +16 and +32 ticks, preserving an explicit ended-round mask."""

import numpy as np
from competition16 import degrees
from crocoiteeuclaseloommodel16 import data, read, store
from fuseclock16 import rounds
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", store)
    i = z["i"]
    dt = z["dt"]
    r = n["r"][i]
    when = n["tick"][i] + dt
    x = np.zeros((len(i), 33, 10, 8), "f")
    c = np.zeros((len(i), 33, 10, 3), bool)
    valid = np.zeros((len(i), 33), bool)
    for rnd, start, _, state, act in rounds(d):
        pos = np.where(r == rnd)[0]
        if not len(pos):
            continue
        t = when[pos, None] - start + np.arange(33)
        valid[pos] = t < len(state)
        x[pos] = state[t.clip(max=len(state) - 1)]
        c[pos] = act[t.clip(max=len(state) - 1)][:, :, :, [4, 6, 5]]
    np.testing.assert_array_equal(x[:, 0], z["x"][:, -1])
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    out = dict(x=x, c=c, valid=valid)
    for v in (16, 32):
        pose = np.zeros((len(i), 10, 14), "f")
        pose[:, :, :5] = x[:, v, :, 2:7]
        pose[:, :, 5] = x[:, v, :, 0]
        pose[:, :, 11] = x[:, v, :, 7]
        advance = np.where(valid[:, v], v, 0)
        w, sm = rays(meta, pose, (n["elapsed"][i] + dt + advance) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=when + advance + 1), archive, 0)
        out["flash" + str(v)] = (duration - age / 64).clip(0)
        out["wall" + str(v)] = w
        out["smoke" + str(v)] = sm
        out["angle" + str(v)] = degrees(pose)
    np.savez(store("after"), **out)


if __name__ == "__main__":
    main()
