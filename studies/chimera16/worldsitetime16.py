"""Do short arrival windows transfer from recovery to contested plant sites? Development only."""

import numpy as np
from gapfresh16 import rotate
from scipy.special import expit
from worldmargin16 import main as run


def study(evaluate, assign, dist, live, carrier, sets):
    eta = dist / 230
    close = (eta <= 5) & live[:, None, :]
    contested = (close[:, :, :5].any(2) & close[:, :, 5:].any(2)).any(1)
    peer = rotate(live)

    # Separate likely local numbers, C4 availability and opponent overlap.
    def block(seconds, slope, swap=False):
        access = expit((seconds - eta) * slope)
        data = []
        for dead in sets:
            alive = live & ~(dead[peer] if swap else dead)
            weight = access * alive[:, None, :]
            left = weight[:, :, :5]
            right = weight[:, :, 5:]
            t = left.sum(2)
            c = right.sum(2)
            bomb = (weight * carrier[:, None, :]).sum(2)
            overlap = left.max(2) * right.max(2)
            support = bomb * np.maximum(0, t - bomb)
            data.append(np.stack([t, c, bomb, overlap, support], 2))
        return np.stack(data, 1)

    two = block(2, 3)
    five = block(5, 2)

    def join(*args):
        return np.concatenate(args, 3)

    time = join(two, five)
    swap = join(block(2, 3, True), block(5, 2, True))
    np.testing.assert_allclose(swap[:, 0], time[:, 0])
    fixed = np.broadcast_to(time[:, :1], time.shape)
    evaluate("time", time)
    evaluate("static", time, True)
    evaluate("two", join(assign, two))
    evaluate("five", join(assign, five))
    evaluate("counts", join(assign, two[:, :, :, :2], five[:, :, :, :2]))
    evaluate("carrier", join(assign, two[:, :, :, :3], five[:, :, :, :3]))
    evaluate("frozen", join(assign, fixed))
    evaluate("peer", join(assign, swap))
    evaluate("joint", join(assign, time))
    tests = [
        ("assign", "site"),
        ("time", "site"),
        ("time", "static"),
        ("counts", "assign"),
        ("carrier", "counts"),
        ("two", "assign"),
        ("five", "assign"),
    ] + [("joint", key) for key in ["site", "assign", "time", "carrier", "two", "five", "frozen", "peer"]]
    return tests, contested


if __name__ == "__main__":
    run(study=study, prefix="worldsitetime16")
