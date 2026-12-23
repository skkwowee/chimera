"""One competing retrieval law with four time bins plus no pickup."""

import numpy as np
from crocoiteeuclaseirischase16 import OUT, SPLITS, data, fit, inputs, torch

FILE = OUT / "crocoiteeuclaseirisclock-local.npz"
ENDS = np.array([64, 128, 192, 320])


def timed(v, kind):
    n, len0, f = v.shape
    # Allow each bin its own intercept and departures from shared slopes.
    base = np.repeat(v[:, :, None], 4, axis=2)
    dummy = np.broadcast_to(np.eye(4), (n, len0, 4, 4))
    tau = np.linspace(-1, 1, 4)
    slope = base * tau[None, None, :, None]
    if kind == "free":
        slope = (dummy[:, :, :, :, None] * base[:, :, :, None, :]).reshape(n, len0, 4, -1)
    if kind == "constant":
        slope = base[:, :, :, :0]
    return np.concatenate([base, dummy, slope], 3).reshape(n, len0 * 4, -1)


def main():
    b, z, d, active, path = data()
    mask, live, y, models = inputs(z, path, 0)
    interval = np.searchsorted(ENDS, path["lag"][mask])
    label = y[mask, :, None] & (interval[:, None, None] == np.arange(4))
    assert (label.sum((1, 2)) == (interval < 4)).all()
    options = np.repeat(live[mask], 4, axis=1)
    out = dict(y=label, ix=np.flatnonzero(mask))
    print(label.sum((0, 1)))
    for split in SPLITS:
        tr = b[split + "_tr"][:, active][:, mask]
        te = b[split + "_te"][:, active][:, mask]
        for key in ("direct", "face", "move", "wrong", "route", "team", "contact", "free", "constant"):
            raw = models[key if key in models else "move"][mask]
            v = timed(raw, key)
            p = fit(v, options, label.reshape(len(options), 20), tr, te, penalty=5)
            out[split + "_" + key] = p.reshape(label.shape)
        print(split, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
