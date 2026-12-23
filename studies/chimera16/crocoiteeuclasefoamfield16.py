"""Refresh directed support at the current roster using the last available snapshot."""

import numpy as np
from crocoiteeuclasearcbranch16 import G, V
from crocoiteeuclaseemberhazard16 import drift
from crocoiteeuclasefoamtime16 import ember, store
from crocoiteeuclasezenithnet16 import prior
from crocoiteeuclasezenithnet16 import store as zen


def main():
    with np.load(ember("pair")) as f:
        mask = f["mask"]
    with np.load(drift("clock")) as c:
        j = c["192_new"]
        age = c["192_age"]
    decay = np.exp(-age[:, None, None] / 64)
    out = {}
    with np.load(prior("data")) as d, np.load(zen("ray")) as ray:

        def take(key):
            return d["32_" + key][j]

        out["motion"] = take("motion") * decay
        out["sense"] = (
            np.dstack(
                [
                    take("utility")[:, :, :8],
                    take("flash")[:, :, :4],
                    ray["32_now"][j][:, :, [3, 7]],
                    take("slots")[:, :, [24, 11]],
                ]
            )
            * decay
        )
        out["aim"] = take("aim")[:, :, 0] * take("range")[:, :, 2] * mask * decay[:, :, 0]
        out["stale"] = take("old")[:, :, 0] * take("range")[:, :, 2] * mask * decay[:, :, 0]
        out["age"] = age
        out["invalid"] = mask & ~d["mask"][j]
    assert not out["invalid"].any()
    for name in ("aim", "stale"):
        x = out[name]
        incoming = x.reshape(-1, 10, 5).sum(2)
        out[name + "help"] = np.stack([incoming[:, G] - x[:, 5 * G + V % 5], incoming[:, V] - x], 2)
        assert out[name + "help"].min() > -1e-6
    with np.load(ember("pair")) as f:
        diff = np.abs(f["geometry"][:, :, -2:] - out["aimhelp"]).max(2) > 1e-6
        active = mask & f["keep"][:, None] & diff
        print(active.sum(), active.any(1).sum())
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
