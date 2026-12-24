"""Compare likely opponents and each side's local support without observing the actual pair."""

import numpy as np
from crocoiteeuclasehankdistill16 import read, weave
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseplywall16 import store


def main():
    h = read("data", weave)
    z = read("features", weave)
    q = read("nav", store)
    a = np.flatnonzero(h["u"] < 5)
    i, u, v = [h[key][a] for key in ["i", "u", "v"]]
    key = h["i"] * 100 + h["u"] * 10 + h["v"]
    rev = np.searchsorted(key, i * 100 + v * 10 + u)
    np.testing.assert_array_equal(h["u"][rev], v)
    x = h["x"].astype(float)
    live = x[:, -1, :, 0] > 0
    alt = rotate(live)
    nav = np.exp(-q["route"][:, -1] / 1000)
    line = np.exp(-q["direct"][:, -1] / 640)
    old = np.exp(-q["route"][:, 0] / 1000)

    def mat(values):
        m = np.zeros((len(x), 10, 10))
        m[h["i"], h["u"], h["v"]] = values
        return m

    def support(values, j, k):
        # Highest proximity of another friendly player to the same opponent.
        arr = mat(values)
        y = arr[i, :, k].copy()
        y[np.arange(len(i)), j] = 0
        return y.max(1)

    ahead = np.maximum(nav[a], nav[rev])
    straight = line[a]
    own = support(nav, u, v)
    other = support(nav, v, u)
    sight = z["now"][a]
    strength = 2 * ahead + straight + 2 * sight[:, 2:4].max(1) + sight[:, 4:6].max(1) + sight[:, 0:2].max(1)
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    weight = np.exp(strength)
    weight /= np.add.reduceat(weight, first)[i]

    def avg(x):
        return np.add.reduceat(x * weight[:, None], first, axis=0)

    def delta(j, k):
        return np.c_[
            x[i, -1, j, 0] / 100,
            h["gear"][i, j],
            h["kit"][i, j],
            x[i, -1, j, 7],
            np.linalg.norm(x[i, -1, j, 2:5] - x[i, 0, j, 2:5], axis=1) / 128,
        ]

    out = {}
    out["duel"] = avg(delta(u, v) - delta(v, u))
    out["other"] = avg(delta(alt[i, u], v) - delta(alt[i, v], u))
    out["help"] = avg(
        np.c_[
            own - other,
            ahead * (own - other),
            sight[:, 0] * own - sight[:, 1] * other,
            own - other - (support(old, u, v) - support(old, v, u)),
        ]
    )
    out["flat"] = avg(np.c_[support(line, u, v) - support(line, v, u), nav[a] - nav[rev]])
    out["aim"] = avg(sight[:, [0, 2, 4]] - sight[:, [1, 3, 5]])
    for tag, pair in [("now", z["now"]), ("wrong", z["wrong"]), ("stale", z["fixed"])]:
        clear = pair[:, 2]
        out[tag] = avg(
            np.c_[support(clear, u, v) - support(clear, v, u), support(pair[:, 0], u, v) - support(pair[:, 0], v, u)]
        )
    for tag in ["sound", "other"]:
        cue = z[tag][a].astype(float)
        out[tag + "cue"] = avg(cue[:, [0, 1, 4, 5]] - cue[:, [2, 3, 6, 7]])
    # Directed pairs selected using solely as-of information.
    np.savez(store("support"), **out)


if __name__ == "__main__":
    main()
