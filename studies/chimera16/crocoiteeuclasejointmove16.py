"""Learn site entry and exit among survivors separately from combat.
The motion branch has no access to held survival outcomes."""

import numpy as np
from crocoiteeuclasejointnet16 import CUT, ROOT, ROUTE, development, fit, g, sample, torch
from crocoiteeuclasejointnet16 import FILE as NET
from crocoiteeuclaseray16 import grid

FILE = ROOT / "crocoiteeuclasejointmove-local.npz"


def inputs(z):
    with np.load(NET) as a, np.load(ROUTE) as b:
        k, u, order = a["k"], a["u"], a["order"]
        out = {key: a[key] for key in ("s", "q", "j", "k", "u", "dead", "future", "near", "order")}
        live = b["hp"][:, 2] > 0
        route = b["route"]
    s, q, j, path = grid(z)
    for key, val in (("s", s), ("q", q), ("j", j)):
        np.testing.assert_array_equal(out[key], val)
    poses = path[k, :, u]
    speed = np.linalg.norm(np.diff(poses[:, :, :3], axis=1), axis=2)
    change = np.abs((np.diff(poses[:, :, 3], axis=1) + 180) % 360 - 180)
    base = np.c_[speed, change, poses[:, -1, 9:12], poses[:, -1, 14] > 0, u < 5]

    def design(mode):
        cols = []
        for p in order.T:
            for kind in (0, 1):
                x = route[k, :4, u, p, kind]
                now = x[:, 2]
                margin = now - CUT
                block = np.c_[now, now >= CUT, np.abs(margin), np.exp(-np.abs(margin) / 0.05)]
                steps = x[:, [0, 1, 3]] - now[:, None]
                moving = np.c_[steps, np.abs(steps), x[:, 3] >= CUT, (x[:, 3] + now) >= 2 * CUT]
                if mode == "still":
                    moving *= 0
                if mode == "route" and kind == 1:
                    block *= 0
                    moving *= 0
                cols.extend([block, moving])
        return np.c_[np.column_stack(cols), base if mode != "minimal" else base * 0].astype("f")

    assert np.all(live[k, u])
    return out, design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = inputs(z)
    i = a["s"][a["q"][a["k"]]]
    xx = {name: make(name) for name in ("full", "minimal", "still", "route")}
    y = np.c_[a["future"], a["future"] != a["near"]].astype("f")
    print(y.sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("repeat", xx["full"]), ("all", xx["full"])]:
            keep = tr[:, i] if mode == "all" else tr[:, i] & ~a["dead"]
            a[split + "_" + mode] = fit(x, y, keep, te[:, i], 1097 if mode == "repeat" else 1091, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
