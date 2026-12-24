"""Did a participant recently fire, take damage or turn into a visible engagement?"""

import numpy as np
from crocoiteeuclasefilamentfit16 import risk
from crocoiteeuclasehankdistill16 import read, store, weave
from crocoiteeuclaselumenfield16 import rotate


def designs(h, z):
    x = dict(risk(h, z))["now"]
    i, u, v = h["i"], h["u"], h["v"]
    first = np.r_[0, np.flatnonzero(np.diff(i)) + 1]
    live = h["x"][:, -1, :, 0] > 0
    alt = rotate(live)

    def peak(a):
        return np.maximum.reduceat(a, first, axis=0)

    def both(a):
        return np.c_[peak(a * (u < 5)), peak(a * (u >= 5))]

    def recent(t, w):
        return h["cues"][i, t, w].any(1).astype(float)

    hit = (h["x"][:, 0, :, 0] > h["x"][:, -1, :, 0]).astype(float)
    focus = z["now"][:, 0]
    open_ = z["now"][:, 2]
    turn = (focus - z["fixed"][:, 0]).clip(0)
    expose = (open_ - z["old"][:, 2]).clip(0)
    ready = both(open_**3)
    contact = np.c_[ready, both(open_ * z["state"][:, 4]), both(open_ * (1 - z["state"][:, 10]))]
    yield "contact", np.c_[x, contact]
    yield "turn", np.c_[x, both(turn), both(expose)]
    for tag, j, k in [("real", u, v), ("wrong", alt[i, u], alt[i, v])]:
        sent = recent(slice(16, None), j)[:, 0]
        first_step = recent(slice(0, 16), k)[:, 1]
        first_fire = recent(slice(0, 16), k)[:, 0]
        damage = np.c_[both(open_ * hit[i, k]), both(open_ * hit[i, j])]
        fire = np.c_[both(open_ * sent), both(focus * sent)]
        cue = np.c_[both(turn * first_step), both(turn * first_fire)]
        yield tag + "damage", np.c_[x, damage]
        yield tag + "fire", np.c_[x, fire]
        yield tag + "cue", np.c_[x, cue]
        yield tag + "all", np.c_[x, contact, damage, fire, cue]


def main():
    h = read("data", weave)
    z = read("features", weave)
    out = dict(designs(h, z))
    print({k: v.shape for k, v in out.items()})
    np.savez(store("threat"), **out)


if __name__ == "__main__":
    main()
