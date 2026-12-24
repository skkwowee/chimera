"""Fit signed first-damage and death branch values inside each development fold."""

import numpy as np
from crocoiteeuclasehingeduel16 import expit, fit
from crocoiteeuclasepoplinfit16 import data, folds, read, store, weave
from crocoiteeuclasesergegrid16 import heddle
from crocoiteeuclaseweftinfluence16 import forecasts


def main():
    b, _, src, *_ = data()
    a = read("data", weave)
    f = read("field", store)
    g = read("grid", heddle)
    seq = read("sequence", store)
    ref = read("race", weave)
    h, j = f["h"], f["j"]
    sign = np.where(j < 5, 1, -1)
    r = a["r"]
    y = a["win"]
    x = a["rich"]
    n = len(src)
    out = dict(y=y[:n])

    def add(p):
        return np.bincount(h, p, minlength=len(r))

    for k, _, new in forecasts(b, src):
        out[k + "warp"] = new
    for k, tr, te in folds(b, a["src"]):
        w = tr / np.bincount(r)[r]
        w *= 500 / w.sum(1, keepdims=True)
        out[k + "direct"] = ref[k + "basewin"]
        for name, target in [("damage", [0, 1]), ("death", [3])]:
            for mode in ["side", "resource"]:
                role = sign[:, None]
                if mode == "resource":
                    role = (
                        sign[:, None]
                        * np.c_[
                            np.ones(len(j)), a["x"][h, -1, j, 0] / 100, a["gear"][h, j], np.exp(-g["path"][h, j] / 500)
                        ]
                    )
                branch = np.column_stack([add(f["y"][:, idx] * v) for idx in target for v in role.T])
                coef = fit(np.c_[x, branch], y, w, 3)[te]
                off = x.shape[1] + 1
                base = coef[:, 0] + (x * coef[:, 1:off]).sum(1)
                direct = expit(base)
                change = np.column_stack(
                    [
                        expit(base[h] + (coef[h, p : p + role.shape[1]] * role).sum(1)) - direct[h]
                        for p in range(off, coef.shape[1], role.shape[1])
                    ]
                )
                prefix = k + name + mode
                for tag in ["oracle", "now", "linedrift"]:
                    prob = (
                        f["y"][:, target] if tag == "oracle" else seq[k + tag][:, [0, 1] if name == "damage" else [2]]
                    )
                    pred = direct + add((prob * change).sum(1))
                    out[prefix + tag] = pred[:n]
                    if tag != "oracle":
                        out[prefix + tag + "blend"] = (out[k + "warp"] + 0.5 * (pred[:n] - out[k + "direct"])).clip(
                            0.001, 0.999
                        )
        print(k, flush=True)
    np.savez(store("value"), **out)


if __name__ == "__main__":
    main()
