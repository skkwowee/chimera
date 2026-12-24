"""Probe five hypothetical defuse postures in the vacated player slot at the death read."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesergefit16 import data, read, spool, store, voile
from recoverfield16 import rays


def main():
    _, d, *_ = data()
    o = read("data", spool)
    ix = read("grid", voile)["ix"]
    row = np.arange(len(ix))
    v = o["v"][ix]
    x = o["x"][ix].astype(float)
    live = o["live"][ix]
    assert not live[row, v].any()
    pose = np.zeros((len(ix), 10, 14), "f")
    pose[:, :, :5] = x[:, -1, :, 2:7]
    pose[:, :, 5] = x[:, -1, :, 0]
    pose[:, :, 11] = x[:, -1, :, 7]
    eye = pose[:, :, :3].astype(float)
    eye[:, :, 2] += 64 - 18 * pose[:, :, 11]
    probes = np.array([[0, 0], [36, 0], [-36, 0], [0, 36], [0, -36]])
    anchor = np.repeat(pose, len(probes), axis=0)
    ids = np.arange(len(anchor))
    slot = np.repeat(v, len(probes))
    center = np.repeat(o["bomb"][ix], len(probes), axis=0)
    center[:, :2] += np.tile(probes, (len(ix), 1))
    anchor[ids, slot, :3] = center
    anchor[ids, slot, 5] = 100
    anchor[ids, slot, 11] = 1
    frame = np.repeat(ix, len(probes))
    wall, smoke = rays(d.iloc[o["r"][frame]].reset_index(drop=True), anchor, o["elapsed"][frame] / 64)

    def edges(p):
        return p[ids, :, slot].reshape(len(ix), len(probes), 10)

    clear = edges(wall) & ~edges(smoke)
    flash = read("ray", spool)["flash"][ix]
    available = (1 - flash / 2).clip(0, 1)
    bearing = unit(center.reshape(len(ix), len(probes), 1, 3) + [0, 0, 31] - eye[:, None])
    out = dict(clear=clear, wall=edges(wall), smoke=edges(smoke), available=available)
    alt = rotate(live)
    for name, end in [("current", -1), ("old", 0), ("swap", -1)]:
        aim = axis(x[:, end])
        if name == "swap":
            aim = aim[row[:, None], alt]
        angle = project(aim[:, None], bearing)
        out[name] = np.exp(-angle / 15) * available[:, None, :] * clear
    np.savez(store("bomb"), **out)


if __name__ == "__main__":
    main()
