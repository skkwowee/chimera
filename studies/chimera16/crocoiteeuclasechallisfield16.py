"""Collect directed duels and teammate support into side differences without outcomes."""

import numpy as np
from crocoiteeuclasechallisbase16 import load, store


def main():
    a, o, g, z, c, ix, r, y, h, x, *_ = load()
    shooter = g["a"]
    target = g["b"]
    rev = g["reverse"]
    v = o["v"][ix[h]]
    u = o["u"][ix[h]]
    side = shooter // 5
    assert (side != target // 5).all()

    def peak(val):
        scores = np.zeros((len(ix), 2))
        np.maximum.at(scores, (h, side), val)
        return scores[:, 0] - scores[:, 1]

    clear = g["state"][:, 8]
    ready = g["state"][:, 9]
    near = g["state"][:, 7]
    hp = g["state"][:, 5]
    route = np.exp(-o["path"][ix[h], -1, target] / 500)
    wounded = 1 - hp[rev]
    speed = g["nowmove"][:, 0]
    close = g["nowmove"][:, 1].clip(0, 1)
    out = dict(
        state=np.c_[peak(near), peak(clear * ready), peak(near * close), peak(near * speed), peak(near * wounded)]
    )
    for name in ["now", "swap", "pre", "old"]:
        focus, seen = g[name].T
        other = seen[rev]
        gaze = focus * near
        aim = np.c_[peak(gaze), peak(seen), peak(seen * (1 - other))]
        out[name] = aim
        out[name + "role"] = np.c_[
            peak(gaze * (target == u)),
            peak(gaze * (shooter == u)),
            peak(gaze * route),
            peak(seen * wounded),
            peak(gaze * (side == v // 5)),
        ]
        if name != "pre":
            cover, divided, danger = g[name + "help"].T
            out[name + "help"] = np.c_[peak(gaze * cover), peak(seen * divided), peak(gaze * danger)]
            fire, step, earlier, walk = g[name + "cue"].T
            out[name + "cue"] = np.c_[
                peak(gaze * fire), peak(gaze * step[rev]), peak(gaze * earlier), peak(gaze * walk[rev])
            ]
    out["damage"] = np.c_[peak(g["damage"][:, 0] * near), peak(g["damage"][rev, 0] * g["now"][:, 0])]
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
