"""Relative horizontal turn direction, braking and alignment with open lateral paths."""

import numpy as np
from crocoiteeuclaseaixlabel16 import axis, bearings, read, store, unit, weave
from crocoiteeuclasearlesfit16 import store as nimes
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseoxfordpool16 import pop, sat


def main():
    a = read("data", weave)
    z = read("field", sat)
    f = read("field", pop)
    i, u, v = a["i"], a["u"], a["v"]
    live = np.zeros((len(a["r"]), 10), bool)
    live[i, u] = True
    ids = np.full((*live.shape, 10), -1)
    ids[i, u, v] = np.arange(len(i))
    peer = ids[i, rotate(live)[i, u], v]
    x = a["x"]
    forward = unit(bearings(a)[:, :2] * 1000)
    side = np.c_[-forward[:, 1], forward[:, 0]]
    gaze = np.stack([axis(x[:, h])[i, u, :2] for h in range(4)], 1)
    lateral = (side[:, None] * gaze).sum(2)
    yaw = np.arctan2(lateral, (forward[:, None] * gaze).sum(2))
    dy = np.diff(np.unwrap(yaw, axis=1), axis=1)
    turn = -np.sign(yaw[:, -1, None]) * dy
    velocity = np.diff(x[i, :, u, 2:4], axis=1)
    toward = (velocity * forward[:, None]).sum(2)
    cross = (velocity * side[:, None]).sum(2)
    diag = read("diagonal", nimes)
    move = np.c_[
        np.tanh(turn * 4),
        np.tanh(toward / 16),
        np.tanh(cross / 16),
        np.cos(yaw),
        np.abs(lateral[:, -1]),
        np.sign(lateral[:, -1]) * cross[:, -1] / 32,
    ]
    option = diag["line"].mean(1)
    cover = np.c_[
        option.mean(1),
        option.max(1),
        option.min(1),
        np.sign(lateral[:, -1]) * (option[:, 1] - option[:, 0]),
        f["focus"][peer],
        f["clear"][peer],
        z["speed"][peer, -1],
    ]
    past = np.stack([a["cues"][i, :, v, h].reshape(-1, 4, 8).any(2) for h in range(2)], 1)
    out = dict(
        move=move,
        peer=move[peer],
        cover=cover,
        past=past.reshape(len(i), -1),
        fake=past[z["other"]].reshape(len(i), -1),
    )
    np.savez(store("axis"), **{k: x.astype("f") for k, x in out.items()})


if __name__ == "__main__":
    main()
