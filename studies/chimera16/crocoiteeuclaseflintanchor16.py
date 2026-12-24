"""Collect the complete ten-player state at each unique, jointly surviving first hit."""

import numpy as np
from competition16 import degrees
from crocoiteeuclaseflintpose16 import data, read, store
from fuseclock16 import rounds
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    e = read("events", store)
    s = read("pose", store)
    u = read("reply", store)["u"]
    i, j, h, r, tick = [s[k][u] for k in ["i", "j", "h", "r", "tick"]]
    dt = e["hit"][u]
    when = tick + dt
    x = np.zeros((len(i), 3, 10, 8), "f")
    cues = np.zeros((len(i), 10, 2), bool)
    for rnd, start, _, state, act in rounds(d):
        pos = np.where(r == rnd)[0]
        if not len(pos):
            continue
        t = when[pos] - start
        x[pos] = state[t[:, None] - np.array([16, 8, 0])]
        cues[pos] = act[t[:, None] - np.arange(16)][:, :, :, [4, 6]].any(1)
    rows = np.arange(len(i))
    np.testing.assert_array_equal(x[rows, -1, h], s["pose"][u, dt, 1])
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    out = dict(x=x, cues=cues, i=i, j=j, h=h, dt=dt)
    for lag, v in [(16, 0), (0, 2)]:
        pose = np.zeros((len(i), 10, 14), "f")
        pose[:, :, :5] = x[:, v, :, 2:7]
        pose[:, :, 5] = x[:, v, :, 0]
        pose[:, :, 11] = x[:, v, :, 7]
        w, sm = rays(meta, pose, (n["elapsed"][i] + dt - lag) / 64)
        duration, age, _, _ = clock(dict(r=r, tick=when - lag + 1), archive, 0)
        out["flash" + str(lag)] = (duration - age / 64).clip(0)
        out["wall" + str(lag)] = w
        out["smoke" + str(lag)] = sm
        out["angle" + str(lag)] = degrees(pose)
    np.savez(store("anchor"), **out)


if __name__ == "__main__":
    main()
