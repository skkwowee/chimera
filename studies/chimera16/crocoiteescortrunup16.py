"""Use past positions of today's carrier. Earlier possession is unknown.
Routes use the same radar boxes as the static baseline."""

import numpy as np
from crocoitepursesite16 import FILE as SITE
from crocoitepursesite16 import ROOT, build, fit, g, objective, rotate, torch
from seleniteview16 import approach

FILE = ROOT / "crocoiteescortrunup-plant-local.npz"


def motion(z, d, a, b):
    s = a["s"]
    live = a["live"]
    n = len(s)
    i = np.arange(n)
    carrier = b["carrier"]
    seq = z["x"][s][:, [0, 1, 2, 4]]
    assert (z["off"][[0, 1, 2, 4]] == [-32, -16, -8, 0]).all()
    pos = seq[:, :, :, :3]
    raw = seq.reshape(n * 4, 10, -1)
    lane = approach(
        d, dict(x=np.stack([raw, raw], 1), r=np.repeat(z["r"][s], 4), live=np.repeat(live, 4, axis=0))
    ).reshape(n, 4, 10, 2, 2)
    route = lane[:, :, :, :, 0]
    straight = lane[:, :, :, :, 1]
    lead = route[i, -1, carrier].argmax(1)

    def at(v):
        return v[i, :, :, lead]

    current = at(route)[:, -1]
    speed = np.linalg.norm(pos[:, 3] - pos[:, 1], axis=2)
    alt = rotate(live)[i, carrier]
    others = live & (np.arange(10) < 5) & (np.arange(10) != carrier[:, None])
    rivals = live & (np.arange(10) >= 5)

    def changes(k, j):
        out = []
        for mat in (route, straight):
            delta = at(mat)[:, j] - at(mat)[:, k]
            out.append(delta.clip(-0.18, 0.18))
        return np.stack(out, 2)

    recent = changes(1, 3)
    past = changes(0, 1)

    def select(v, w):
        return v[i, w]

    def make(mode):
        slot = alt if mode == "swap" else carrier
        shift = past if mode == "past" else recent
        speedfield = np.c_[speed[i, carrier], speed[i, carrier] ** 2]
        advance = select(shift, slot)
        history = select(past, carrier)
        pair = []
        for mask in (others, rivals):
            v = current * mask
            move = recent[:, :, 0] * mask
            pair.extend(
                [
                    v.max(1),
                    v.sum(1),
                    move.sum(1),
                    move.max(1),
                    (move * current).sum(1),
                    (move * current).sum(1) * advance[:, 0],
                ]
            )
        return (
            np.c_[
                speedfield * (mode != "base"),
                advance * (mode not in ("base", "speed")),
                history * (mode == "history"),
                np.column_stack(pair) * (mode == "team"),
            ]
            * b["has"][:, None]
        )

    return make


def main():
    torch.use_deterministic_algorithms(True)
    z, d, a, x, _ = build()
    s = a["s"]
    b, make = objective(z, d, a)
    with np.load(SITE) as f:
        np.testing.assert_array_equal(f["s"], s)
        y = f["y"]
    extra = motion(z, d, a, b)
    b.update(s=s, y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "speed", "move", "past", "swap", "history", "team"):
            if split != "strict" and mode == "history":
                continue
            v = np.c_[x["both"], make("full"), extra(mode)].astype("f")
            b[split + "_" + mode] = fit(v, y, tr[:, s], te[:, s], 778, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
