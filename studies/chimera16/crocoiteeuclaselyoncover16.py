"""Pool the other possible responders to a duel, excluding the victim."""

import numpy as np
from crocoiteeuclasecalicohelp16 import grid
from crocoiteeuclaselyonnet16 import pairs, path, read, weave
from crocoiteeuclaseoxfordpool16 import pop, sat


def main():
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    ray = read("ray", pop)
    lag = read("lag", pop)
    e, rev, *_ = pairs(a)
    candidates, h, idx, alt, ids = grid(a, f)
    edge = candidates[h]
    i = a["i"][edge]
    j = a["u"][idx]
    killer = a["u"][edge]
    victim = a["v"][edge]
    pos = a["x"][:, -1, :, 2:5]
    origin = pos[i, killer]
    u = pos[i, j] - origin
    v = pos[i, victim] - origin
    gap = np.linalg.norm(u - v, axis=1)
    width = 1 - (u * v).sum(1) / np.maximum(1, np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    # Alternative opponent when one exists. Keep the responding teammate fixed.
    other = z["other"][idx]
    assert (a["i"][other] == i).all() and (a["u"][other] == j).all()

    def pool(x):
        res = np.zeros((len(a["i"]), x.shape[1]), "f")
        np.maximum.at(res, edge, x)
        return np.stack([res[e], res[rev]], 1)

    out = {}
    out["shape"] = pool(np.c_[np.exp(-gap / 500), width, np.exp(-gap / 500) * width, f["near"][idx]])
    for tag, source, line in [("ready", idx, ray["drift"]), ("lagged", idx, lag["lag"]), ("fake", other, ray["drift"])]:
        focus = f["focus"][source]
        clear = f["clear"][source]
        seen = focus * clear
        early = line[source, :2].mean(1)
        later = line[source, 2:].mean(1)
        danger = f["focus"][ids[i, a["v"][source], j]]
        out[tag] = pool(
            np.c_[
                focus,
                clear,
                seen,
                seen * width,
                seen * (1 - danger),
                early,
                later,
                focus * early,
                focus * later,
                z["align"][source, -1],
            ]
        )
    for tag, source in [("signal", idx), ("incorrect", other)]:
        fire, step = a["cues"][i, :, a["v"][source]].any(1).T
        for_fire = f["focus"][idx]
        diff = z["delta"][idx]
        out[tag] = pool(
            np.c_[fire, step, fire * for_fire, step * for_fire, fire * np.maximum(0, diff), step * np.maximum(0, diff)]
        )
    print(len(edge), np.mean(other != idx), flush=True)
    np.savez(path("cover"), **out)


if __name__ == "__main__":
    main()
