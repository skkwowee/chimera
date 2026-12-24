"""Re-anchor 8 ticks after impact, retaining only pairs that still live at the new landmark."""

import numpy as np
from competition16 import degrees
from crocoiteeuclasecanthistory16 import data, flint, read, store
from fuseclock16 import rounds
from recoverfield16 import rays
from rippleflash16 import ROOT, clock


def main():
    b, d, src, n, f, a, count, route = data()
    z = read("anchor", flint)
    q = read("reply", flint)
    e = read("events", flint)
    u = q["u"]
    sel = np.where((q["dead"] > 8) & (e["actor"][u] > z["dt"] + 8) & (q["reverse"] > 8))[0]
    i, j, h, dt = [z[t][sel] for t in ("i", "j", "h", "dt")]
    when = n["tick"][i] + dt + 8
    r = n["r"][i]
    x = np.zeros((len(i), 3, 10, 8), "f")
    cues = np.zeros((len(i), 10, 2), bool)
    for rnd, start, _, state, act in rounds(d):
        pos = np.where(r == rnd)[0]
        if not len(pos):
            continue
        t = when[pos] - start
        valid = t < len(state)
        t = t[valid]
        pos = pos[valid]
        x[pos] = state[t[:, None] - np.array([16, 8, 0])]
        cues[pos] = act[t[:, None] - np.arange(16)][:, :, :, [4, 6]].any(1)
    keep = (x[np.arange(len(i)), -1, j, 0] > 0) & (x[np.arange(len(i)), -1, h, 0] > 0)
    sel, i, j, h, dt, x, cues, r, when = [v[keep] for v in [sel, i, j, h, dt, x, cues, r, when]]
    np.testing.assert_array_equal(x[:, 1], z["x"][sel, -1])
    pose = np.zeros((len(i), 10, 14), "f")
    pose[:, :, :5] = x[:, -1, :, 2:7]
    pose[:, :, 5] = x[:, -1, :, 0]
    pose[:, :, 11] = x[:, -1, :, 7]
    w, sm = rays(d.iloc[r].reset_index(drop=True), pose, (n["elapsed"][i] + dt + 8) / 64)
    archive = np.vstack([np.load(ROOT / f"{t}_{m}.npy") for t, m in d.groupby(["series", "demo"]).indices])
    duration, age, _, _ = clock(dict(r=r, tick=when + 1), archive, 0)
    out = {tag + "16": z[tag + "0"][sel] for tag in ["angle", "wall", "smoke", "flash"]}
    print(len(i), len(np.unique(r)))
    np.savez(
        store("land"),
        sel=sel,
        x=x,
        cues=cues,
        i=i,
        j=j,
        h=h,
        dt=dt + 8,
        angle0=degrees(pose),
        wall0=w,
        smoke0=sm,
        flash0=(duration - age / 64).clip(0),
        **out,
    )


if __name__ == "__main__":
    main()
