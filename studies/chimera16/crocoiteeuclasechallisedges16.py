"""Same ten-slot tactical measurements at fixed clocks and death landmarks."""

import numpy as np
from crocoiteeuclasechallisbase16 import load, read, store
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclasevoilefuture16 import spool


def measure(x, live, path, cue, wall, smoke, flash):
    ids = np.arange(10)
    rows = np.arange(len(x))[:, None]
    alt = rotate(live)
    legal = live[:, :, None] & live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    pos = x[:, -1, :, 2:5].copy()
    eye = pos.copy()
    eye[:, :, 2] += 64 - 18 * x[:, -1, :, 7]
    pos[:, :, 2] += 45 - 14 * x[:, -1, :, 7]
    delta = pos[:, None] - eye[:, :, None]
    bearing = unit(delta)
    near = np.exp(-np.linalg.norm(delta, axis=3) / 650)
    clear = legal & wall & ~smoke
    avail = (1 - flash / 2).clip(0, 1)
    route = np.exp(-path / 500) * live
    speed = (x[:, -1, :, 2:5] - x[:, -2, :, 2:5]) / 32
    closing = (speed[:, :, None] * bearing).sum(3).clip(0, 1)

    def net(score):
        v = score.max(2)
        return v[:, :5].max(1) - v[:, 5:].max(1)

    out = {}
    out["motion"] = np.c_[net(clear * avail[:, :, None]), net(legal * near * closing), net(clear * closing)]
    for tag, j in [("now", -1), ("old", 0), ("swap", -1)]:
        gaze = axis(x[:, j])
        if tag == "swap":
            gaze = gaze[rows, alt]
        alignment = np.exp(-project(gaze[:, :, None], bearing) / 15) * avail[:, :, None] * legal
        sight = alignment * clear
        opposed = sight.transpose(0, 2, 1)
        pressure = sight * (1 - opposed)
        out[tag] = np.c_[net(near * alignment), net(sight), net(pressure)]
        support = (sight.sum(1, keepdims=True) - sight).clip(0, 1)
        other = (sight.sum(2, keepdims=True) - sight).clip(0, 1)
        out[tag + "group"] = np.c_[net(alignment * support), net(pressure * other), net(pressure * route[:, None])]
        if tag == "now":
            for name, index in [("cue", np.broadcast_to(ids, live.shape)), ("fake", alt)]:
                fire, step = cue.any(1)[rows, index].transpose(2, 0, 1)
                out[name] = np.c_[
                    net(pressure * fire[:, :, None]),
                    net(alignment * near * fire[:, None]),
                    net(alignment * near * step[:, None]),
                ]
    return out


def main():
    a, o, _, _, _, ix, *_ = load()
    ray = read("ray", spool)
    g = read("grid", heddle)
    train = measure(a["x"], g["live"], g["path"], a["cues"], a["wall0"], a["smoke0"], a["flash0"])
    test = measure(
        o["x"][ix], o["live"][ix], o["path"][ix, -1], o["cue"][ix], ray["wall"][ix], ray["smoke"][ix], ray["flash"][ix]
    )
    np.savez(store("edges"), **{k: np.vstack([v, test[k]]) for k, v in train.items()})


if __name__ == "__main__":
    main()
