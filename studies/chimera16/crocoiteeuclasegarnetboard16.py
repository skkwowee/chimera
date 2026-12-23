"""Direct odds with signed summaries of the same directed pairs.
Compare train-only conditional prices for gun-death margins."""

import numpy as np
from crocoitecontestvalue16 import integrate
from crocoiteeuclasegarnetnet16 import DATA, ROOT, SIDE, SPLITS
from scipy.special import expit

FILE = ROOT / "crocoiteeuclasegarnetboard-local.npz"


def summary(b):
    x = b["x"].astype(float)
    mask = b["mask"]
    # Proximity, aim and sight, all at the current tick.
    w = (0.05 + x[:, :, :, 13] + x[:, :, :, 9]) * mask
    actor = (w[:, :, :, None] * x).sum(2) / w.sum(2, keepdims=True).clip(0.01)
    strongest = np.take_along_axis(x, w.argmax(2)[:, :, None, None], axis=2).squeeze(2)

    def diff(a):
        return np.einsum("ijk,j->ik", a, SIDE)

    return np.c_[diff(actor), diff(strongest)]


def main():
    with np.load(DATA) as a:
        b = dict(a)
    out = {}
    y = b["win"]
    label = b["y"].any(2) @ SIDE + 5
    pair = summary(b)
    for split in SPLITS:
        key = split + "_"
        tr, te = b[key + "tr"], b[key + "te"]
        for name, x in dict(base=b["state"], pair=np.c_[b["state"], pair]).items():
            direct, board = integrate(x, y, (tr, te), label, 11)
            if name == "base":
                np.testing.assert_allclose(direct, expit((b[key + "offset"] * te).sum(0)))
            out[key + name] = direct
            out[key + name + "_table"] = board
            print(split, name, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
