"""Project only the observed approach component. Slack is a feature, never a hard veto."""

import numpy as np
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasewanelaw16 import data, store


def project(a, f, n, speed, h):
    remain = 41 - n["age"] / 64 - h
    dist = (a["route"][:, 1] - speed * h).clip(0)
    live = f["live"]
    ready = remain[:, None] - (dist - 60).clip(0) / 230 - np.where(a["kit"], 5, 10)
    ct = live[:, 5:]
    margin = np.where(ct, ready[:, 5:], -30)
    ordered = np.sort(margin, axis=1)
    reach = np.exp(-dist / 900) * live
    value = reach[:, 5:]
    fast = ordered[:, -1]
    return np.c_[
        fast.clip(-8, 10) / 10,
        fast < 0,
        ordered[:, -2].clip(-8, 10) / 10,
        value.max(1),
        value.sum(1),
        reach[:, :5].max(1),
        reach[:, :5].sum(1),
        (value * a["kit"][:, 5:]).max(1),
    ]


def main():
    b, d, src, n, f, a, count, route = data()
    speed = (2 * (a["route"][:, 0] - a["route"][:, 1])).clip(0, 230)
    alt = rotate(f["live"])
    wrong = np.take_along_axis(speed, alt, axis=1)
    raw = np.linalg.norm(n["x"][:, -1, :, 2:5] - n["x"][:, 0, :, 2:5], axis=-1)
    zero = np.zeros_like(speed)
    out = {}
    for h in [1, 2, 4]:
        for tag, u in [("still", zero), ("toward", speed), ("wrong", wrong), ("pace", (2 * raw).clip(0, 230))]:
            out[tag + str(h)] = project(a, f, n, u, h)
    np.testing.assert_allclose(project(a, f, n, speed, 0), route[:, -8:])
    np.savez(store("reach"), **out)


if __name__ == "__main__":
    main()
