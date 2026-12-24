"""From each covered bearing, define first lateral break toward or away."""

import numpy as np
from crocoiteeuclasecleatcount16 import OUT, data, read, relay
from crocoiteeuclasecleatcount16 import store as cleat


def store(k):
    return OUT / ("crocoiteeuclasevane" + k + "-local.npz")


def wrap(x):
    return (x + 180) % 360 - 180


def labels(yaw, future, threshold):
    change = wrap(future[:, :, 5] - yaw[:, None])
    ok = (future[:, :, 0] > 0) & (abs(change) >= threshold)
    t = ok.argmax(1)
    direction = np.sign(change[np.arange(len(t)), t]) * ok.any(1)
    delay = np.where(ok.any(1), 8 * (1 + t), 9999)
    return direction, delay


def main():
    b, d, src, n, f, a, count, route = data()
    p = read("pair", relay)
    s = read("cue", cleat)
    x = n["x"].astype(float)
    i, j, h = p["i"], p["j"], p["h"]
    offset = x[i, -1, h, 2:4] - x[i, -1, j, 2:4]
    polar = np.rad2deg(np.arctan2(offset[:, 1], offset[:, 0]))
    angle = wrap(polar - x[i, -1, j, 5])
    take = np.flatnonzero(p["hidden"] & ~p["missing"] & (abs(angle) >= 15) & (abs(angle) <= 135))
    i, j, h = i[take], j[take], h[take]
    sign = np.sign(angle[take])
    yaw = x[i, -1, j, 5]
    future = n["future"][i, :, j].astype(float)
    out = dict(ix=take, i=i, j=j, h=h, sign=sign, angle=angle[take])
    for degree in (10, 15, 25):
        direction, delay = labels(yaw, future, degree)
        out["d" + str(degree)] = sign * direction
        out["t" + str(degree)] = delay
    group = i * 10 + j
    opposite = np.bincount(group * 2 + (sign > 0), minlength=len(x) * 20)[group * 2 + (sign < 0)] > 0
    out["both"] = opposite

    def yaw_change(start, end):
        return (wrap(x[i, end, j, 5] - x[i, start, j, 5]) * sign).clip(-40, 40) / 40

    prior = np.c_[yaw_change(0, 1), yaw_change(1, 2), yaw_change(2, 3)]
    delta = (x[i, -1, j, 2:4] - x[i, -2, j, 2:4]) / 32
    unit = np.deg2rad(yaw)
    forward = delta[:, 0] * np.cos(unit) + delta[:, 1] * np.sin(unit)
    lateral = (delta[:, 1] * np.cos(unit) - delta[:, 0] * np.sin(unit)) * sign
    out["movement"] = np.c_[sign, abs(angle[take]) / 90, prior, abs(prior), forward, lateral, opposite]
    for tag in ("report", "wrong"):
        out[tag] = s[tag][take]
    print(len(i), opposite.sum(), np.unique(group[opposite]).size, np.bincount(1 + out["d15"].astype(int)))
    np.savez(store("sector"), **out)


if __name__ == "__main__":
    main()
