"""Can a predicted turn transfer to first damage in the second second?"""

import numpy as np
from crocoiteeuclaserelaynet16 import SPLITS, fit, inputs, panel, store
from scipy.special import expit


def main():
    b, z, d, q, base, keep, site, plant = panel()
    out = {}
    with np.load(store("grid")) as n, np.load(store("pair")) as a, np.load(store("net")) as net:
        i = q[n["i"][a["i"]]]
        align = net["y"][:, 0]
        hit = a["hit"]
        y = np.c_[(hit > 64) & (hit <= 128), (hit <= 128) & (hit < a["reverse"]), (hit <= 128)] * 1.0
        out["y"] = y
        options = inputs(a)
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, i] & ~a["missing"]
            te = b[k + "te"][:, i].argmax(0)
            for name in ("motion", "team", "sound"):
                x = options[name]
                for tag, h in [("direct", x), ("via", np.c_[x, align])]:
                    w = fit(h, y, tr, 400)[te]
                    logits = w[:, :, 0] + np.einsum("ik,ijk->ij", x, w[:, :, 1 : x.shape[1] + 1])
                    if tag == "direct":
                        out[k + name] = expit(logits)
                        np.testing.assert_allclose(out[k + name][:, 2], net[k + name][:, 2], atol=1e-6)
                    else:
                        low = expit(logits)
                        high = expit(logits + w[:, :, -1])
                        for source in (name, "base", "wrong", "sound"):
                            prob = net[k + source][:, 0, None]
                            out[k + name + "Via" + source] = low + (high - low) * prob
                print(split, name, flush=True)
    np.savez(store("chain"), **out)


if __name__ == "__main__":
    main()
