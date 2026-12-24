"""Match penalty, outcome orientation and training mix on Pivot's first hit."""

import numpy as np
from crocoiteeuclasenorthnet16 import regress
from crocoiteeuclasequivernet16 import SPLITS, designs, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    out = {}
    with np.load(store("land")) as a, np.load(store("field")) as f, np.load(store("net")) as net:
        valid = a["lag"] == 0
        first = a["first"][valid]
        i = q[a["i"][valid]]
        y = net["y"][valid, 0]
        for split in SPLITS:
            k = split + "_"
            tr = b[k + "tr"][:, i]
            te = b[k + "te"][:, i].argmax(0)
            for name, x in designs(f).items():
                if name not in ("roster", "range", "cover"):
                    continue
                for pen in (30, 85):
                    for tag, mask in [("first", tr & first), ("pool", tr)]:
                        p = regress(mask, te, x[valid], y, pen)
                        out[k + name + tag + str(pen)] = p[first]
                        if tag == "pool" and pen == 85:
                            np.testing.assert_allclose(p, net[k + name][valid, 0], atol=1e-6)
            print(split)
        np.savez(store("pool"), **out)


if __name__ == "__main__":
    main()
