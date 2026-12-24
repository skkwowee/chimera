"""Ten-player history up to each first gun kill with killer and teammates still present."""

import numpy as np
from competition16 import degrees
from crocoiteeuclaseflintpose16 import read
from crocoiteeuclaseloomlabel16 import data, store
from fuseclock16 import rounds
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    q = read("label", store)
    i, j, h, dt = [q[k] for k in ("i", "j", "h", "dt")]
    r = n["r"][i]
    when = n["tick"][i] + dt
    x = np.zeros((len(i), 5, 10, 8), "f")
    cues = np.zeros((len(i), 32, 10, 3), bool)
    for rnd, start, _, state, act in rounds(d):
        pos = np.where(r == rnd)[0]
        if not len(pos):
            continue
        t = when[pos] - start
        x[pos] = state[t[:, None] - np.array([16, 8, 2, 1, 0])]
        cues[pos] = act[t[:, None] - np.arange(32)][:, :, :, [4, 6, 5]]
    rows = np.arange(len(i))
    assert (x[rows, -2, h, 0] > 0).all()
    assert (x[rows, -1, h, 0] == 0).all()
    live = x[:, -1, :, 0] > 0
    valid = live[rows, j] & ((np.arange(10) // 5 == h[:, None] // 5) & live).any(1)
    print(len(valid), valid.sum())
    i, j, h, dt, x, cues, r, when = [v[valid] for v in (i, j, h, dt, x, cues, r, when)]
    meta = d.iloc[r].reset_index(drop=True)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    out = dict(x=x, cues=cues, i=i, j=j, h=h, dt=dt)
    for lag, v in [(16, 0), (1, 3), (0, 4)]:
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
