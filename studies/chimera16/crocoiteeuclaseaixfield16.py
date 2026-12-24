"""As-of pair geometry, movement, and potential information sources."""

import numpy as np
from crocoiteeuclaseaixlabel16 import axis, bearings, project, read, store, weave
from crocoiteeuclasearlesfit16 import store as nimes
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseoxfordpool16 import pop, sat


def main():
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    i, u, v = a["i"], a["u"], a["v"]
    live = np.zeros((len(a["r"]), 10), bool)
    live[i, u] = True
    ids = np.full((len(live), 10, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    back = ids[i, v, u]
    alt = rotate(live)
    peer = ids[i, alt[i, u], v]
    assert (peer >= 0).all()
    x = a["x"]
    aim = bearings(a)
    gaze = np.stack([axis(x[:, h])[i, u] for h in range(4)], 1)
    err = project(gaze, aim[:, None])
    angle = err[:, -1]
    near = f["near"]
    viewer = f["sender"]
    speed = z["speed"]
    past = f["past"][viewer]
    clear = f["clear"]
    diag = read("diagonal", nimes)
    ext = diag["line"].mean((1, 2))
    step = read("ray", pop)["drift"]
    base = np.c_[angle / 180, np.exp(-angle / 30), near, near**2, f["space"][viewer, :7]]
    vision = np.c_[
        clear, z["wall"], a["smoke0"][i, u, v], f["focus"][back], clear * f["focus"][back], ext, step.mean(1)
    ]

    def motion(idx):
        delta = np.diff(-err[idx], axis=1)
        dev = delta[:, -1].clip(-30, 30) / 30
        return np.c_[
            delta.clip(-50, 50) / 50,
            dev.clip(0),
            np.abs(dev),
            dev * np.exp(-angle / 30),
            project(gaze[idx, 2], gaze[idx, 3]) / 180,
            speed[idx],
            speed[idx, 1] - speed[idx, 2],
        ]

    teammate = alt[i, u]
    fires, steps = a["cues"][i, :, v].any(1).T

    def signal(q):
        return np.c_[q, q * near, q * clear, q * np.exp(-angle / 30)]

    support = np.bincount(f["receiver"], f["focus"] * clear)[f["receiver"]] - f["focus"] * clear
    context = np.c_[
        past, f["past"][f["receiver"]], support, a["cues"][i, :, u].any(1), a["cues"][i, :, teammate].any(1)
    ]
    other = z["other"]
    out = dict(
        base=base,
        vision=vision,
        move=motion(np.arange(len(i))),
        peer=motion(peer),
        context=context,
        gun=signal(fires),
        foot=signal(steps),
        fakegun=signal(fires[other]),
        fakefoot=signal(steps[other]),
        older=signal(a["cues"][i, :16, v].any(1)[:, 0]),
        recent=signal(a["cues"][i, 16:, v].any(1)[:, 0]),
    )
    assert all(np.isfinite(p).all() for p in out.values())
    np.savez(store("field"), **{name: p.astype("f") for name, p in out.items()})


if __name__ == "__main__":
    main()
