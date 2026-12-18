"""Does the firing axis predict the next player interaction beyond prior view?"""

import numpy as np
from history16 import OUT
from holdlead16 import build as lead
from mutual16 import I, J, main
from social16 import peer_index


def build(h):
    valid, raw, names, mask = lead(h)
    base = raw[:, :, mask[names.index("forward")].astype(bool)]
    del raw
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[:, :, 0].mean((3, 4), dtype="f")
    z = np.load(OUT / "bulletray-local.npz")
    r, e = z["r"], z["e"]
    reverse = J * 5 + I % 5
    peer = peer_index(h[:, -1, :, 5] > 0)
    row = np.arange(len(h))[:, None]

    def pack(key, swap=False):
        v = z[key]
        a = np.zeros((len(h), 50, v.shape[1]), dtype="f")
        a[r, e] = v * z["ok"][:, None]
        if swap:
            a = a[row, I * 5 + peer[:, J] % 5]
        return np.dstack([a, a[:, reverse]])

    fields = dict(
        base=np.dstack([base, grid, grid * (1 - grid)]),
        meta=pack("meta"),
        pose=pack("pose"),
        shot=pack("shot"),
        peer=pack("shot", True),
        pre=pack("pre"),
        post=pack("post"),
    )
    models = dict(
        uniform=[],
        meta=["meta"],
        pose=["meta", "pose"],
        shot=["meta", "shot"],
        swap=["meta", "peer"],
        both=["meta", "pose", "shot"],
        before=["meta", "shot", "pre"],
        after=["meta", "shot", "post"],
    )
    masks = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in keys) for k, v in fields.items()])
            for keys in models.values()
        ]
    )
    return valid, np.dstack(list(fields.values())).astype("f"), list(models), masks.astype("f")


if __name__ == "__main__":
    main(build, "bulletrace")
