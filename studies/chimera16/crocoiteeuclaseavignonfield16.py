"""Collect candidate engagement evidence without using a future participant identity."""

import numpy as np
from crocoiteeuclasearlesfit16 import pairs, path, read, store, weave
from crocoiteeuclaseoxfordpool16 import pop, sat


def cache(k):
    return path(k).with_name("crocoiteeuclaseavignon" + k + "-local.npz")


def main():
    a = read("data", weave)
    f = read("field", pop)
    z = read("field", sat)
    ray = read("ray", pop)
    diag = read("diagonal", store)
    i, u, v = a["i"], a["u"], a["v"]
    e, rev, *_ = pairs(a)
    back = np.empty_like(i)
    back[e] = rev
    back[rev] = e

    def pool(x):
        out = np.zeros((len(a["r"]), x.shape[1]), "f")
        np.maximum.at(out, i, x)
        return out

    def peak(x):
        top = pool(x)
        return np.c_[top, pool(np.where(x < top[i], x, 0))]

    focus = f["focus"]
    clear = f["clear"]
    near = f["near"]
    aim = z["align"][:, -1].max(1)
    wall = a["wall0"][i, u, v]
    state = np.c_[a["rich"][:, :3], a["rich"][:, 9], pool(np.c_[near, focus, aim, focus * near])]
    ready = focus * clear
    current = peak(np.c_[clear, wall, ready, aim * clear, ready * near, ready * focus[back], near * clear])
    out = dict(state=state, current=current)
    for key, line in [("motion", ray["drift"]), ("lag", read("lag", pop)["lag"]), ("wrong", ray["wrong"])]:
        future = line.mean(1)
        out[key] = peak(
            np.c_[
                line[:, :2].mean(1) * focus,
                line[:, 2:].mean(1) * focus,
                future * near,
                future * focus * focus[back],
                future * aim,
            ]
        )
    for key, src in [("access", np.arange(len(i))), ("other", z["other"])]:
        op = diag["line"][src].mean((1, 2))
        dual = read("double", path)["line"][src].mean((1, 2, 3))
        out[key] = pool(np.c_[op, op * focus, op * focus[back], op * near, dual, dual * focus, dual * near])
    speed = z["speed"]
    old = z["wall"][:, :3].mean(1)
    out["history"] = pool(
        np.c_[
            old * focus,
            old * near,
            old * aim,
            z["align"][:, -2].max(1),
            np.maximum(0, z["delta"]) * focus,
            speed[:, -1] * ready,
            speed[:, -2] * ready,
            focus * (speed[:, -2] - speed[:, -1]),
            f["past"][f["sender"]],
        ]
    )
    for key, src in [("signal", np.arange(len(i))), ("swap", z["other"])]:
        fire, step = a["cues"][i, :, v[src]].reshape(len(i), 4, 8, 2).any(2).transpose(2, 0, 1)
        out[key] = pool(
            np.c_[
                fire * focus[:, None],
                step * focus[:, None],
                fire * ready[:, None],
                step * near[:, None],
                fire * np.maximum(z["delta"], 0)[:, None],
                step * np.maximum(z["delta"], 0)[:, None],
            ]
        )
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(cache("field"), **out)


if __name__ == "__main__":
    main()
