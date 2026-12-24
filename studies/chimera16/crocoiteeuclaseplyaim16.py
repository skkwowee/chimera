"""Prior and current aim toward possible approach lanes. No future routes are observed."""

import numpy as np
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclaseplywall16 import read, store, weave


def main():
    h = read("data", weave)
    nav = read("nav", store)
    bend = read("bend", store)
    i, u, v = h["i"], h["u"], h["v"]
    rev = bend["rev"]
    x = h["x"].astype(float)
    alt = rotate(x[:, -1, :, 0] > 0)
    eye = x[i, -1, u, 2:5].copy()
    eye[:, 2] += 64 - 18 * x[i, -1, u, 7]
    aim = axis(x[:, -1])[i, u]
    wrong = axis(x[:, -1])[i, alt[i, u]]
    old = axis(x[:, 0])[i, u]
    dest = bend["goals"].copy()
    dest[:, :, 2] += 48
    heading = unit(dest - eye[:, None])
    avail = (1 - h["flash0"][i, u] / 2).clip(0, 1)
    blocked = ~h["wall0"][i, u, v] | h["smoke0"][i, u, v]
    route = np.exp(-nav["route"][rev, -1] / 1000)
    candidate = (nav["route"][rev, -1, None] > np.array([200, 400, 800])) & nav["valid"][rev, -1, None]
    out = dict(rev=rev, route=route, prior=np.exp(-nav["route"][rev, 0] / 1000), blocked=blocked, candidate=candidate)
    for tag, direction in [("now", aim), ("wrong", wrong), ("old", old)]:
        angle = project(direction[:, None], heading)
        out[tag] = np.exp(-angle / 15) * avail[:, None] * candidate
    for name in ["now", "wrong", "old"]:
        print(name, out[name].mean(0))
    np.savez(store("aim"), **out)


if __name__ == "__main__":
    main()
