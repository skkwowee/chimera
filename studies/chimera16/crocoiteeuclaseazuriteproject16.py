"""Separate observer motion from target motion with equal-width controls."""

import numpy as np
from crocoiteeuclaseazuritenet16 import OUT, train
from crocoiteeuclaseazuriteray16 import FILE as RAY
from crocoiteeuclasespheneangle16 import links

FILE = OUT / "crocoiteeuclaseazuriteproject-local.npz"
MODES = ("react", "forward", "reverse", "observer", "target", "joint", "scramble", "path")


def augment(d, mode):
    a, l = d["a"], d["l"]
    rr = links()[3]
    out = np.zeros((len(a), 5, 9), dtype="f")
    with np.load(RAY) as f:

        def get(key):
            v = f[key].reshape(-1, 50, 3)
            return v[a[:, None], rr[l]]

        if mode == "joint":
            out = np.concatenate([get(k) for k in ("forward", "target", "observer")], -1).astype("f")
        elif mode == "scramble":
            out[:, :, :3] = get("forward")[np.arange(len(a))[:, None], d["perm"]]
        elif mode != "react":
            out[:, :, :3] = get("clearpath" if mode == "path" else mode)
    return out


if __name__ == "__main__":
    train(FILE, MODES, augment)
