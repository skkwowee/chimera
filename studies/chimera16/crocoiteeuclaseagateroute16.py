"""Initial projected exposure of a hypothetical first shooter to surviving rivals."""

import numpy as np
from crocoiteeuclaseazuritedata16 import FILE as TRIPLE
from crocoiteeuclaseopalscore16 import OUT, load
from crocoiteeuclasespheneangle16 import links
from crocoiteeuclasezinciteclean16 import FILE as RAY
from crocoitefeednet16 import degrees

FILE = OUT / "crocoiteeuclaseagateroute-local.npz"


def main():
    b, z, *_ = load()
    s = b["s"]
    u = z["x"][s, 4]
    i, j, h, rr, ss = links()
    n = np.arange(len(u))[:, None, None]
    ready = np.exp(-degrees(u)[n, h, j[:, None]] / 40) * (u[n, h, 14] <= 0)
    live = b["mask"].reshape(len(u), 50)
    valid = live[:, rr] & live[:, :, None] & (h != i[:, None])
    out = {}
    with np.load(RAY) as f:
        for key, mode in [("instant", "fast"), ("forward", "slow"), ("reverse", "reverse"), ("old", "stale")]:
            x = f[key].reshape(len(u), 50, 3)
            out[mode] = (x[:, rr] @ np.array([0.5, 0.35, 0.15])) * ready * valid
            if mode == "fast":
                out["later"] = (x[:, rr] @ np.array([0.15, 0.35, 0.5])) * ready * valid
                out["early"] = out["late"] = out["fast"]
    with np.load(TRIPLE) as d:
        a, l = d["a"], d["l"]
        out["rotate"] = np.zeros_like(ready)
        out["rotate"][a, l] = out["fast"][a[:, None], l[:, None], d["perm"]] * valid[a, l]
    np.savez(FILE, **{k: v.astype("f") for k, v in out.items()})


if __name__ == "__main__":
    main()
