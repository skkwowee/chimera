"""Reuse a fully observed second after burst onset to forecast later interactions."""

import numpy as np
from bulletrace16 import build as latest
from bursttime16 import links
from mutual16 import I, J, main
from social16 import peer_index


def build(h):
    valid, raw, names, mask = latest(h)
    base = raw[:, :, mask[names.index("both")].astype(bool)]
    del raw
    f = links(h)
    f = f[f.ok].reset_index(drop=True)
    assert (f.age >= 64).all() and (f.after <= f.age).all() and (f.hit <= f.age + 1).all() and (f.back <= f.age).all()
    t = f.after.to_numpy()
    early = (t > 0) & (t <= 6)
    late = (t > 6) & (t <= 32)
    tail = t > 32
    pre = f.before.to_numpy() > 0
    common = np.c_[
        np.ones(len(f)),
        np.exp(-f.dist / 800),
        np.exp(-f.aim / 20),
        f.seen,
        f.blocked,
        pre,
        f.same,
        f.hit > 0,
        f.back > 0,
    ]
    peer = peer_index(h[:, -1, :, 5] > 0)
    row = np.arange(len(h))[:, None]

    def pack(v, wrong=False):
        z = np.zeros((len(h), 50, v.shape[1]), dtype="f")
        z[f.r.to_numpy(), f.e.to_numpy()] = v
        if wrong:
            z = z[row, 5 * I + peer[:, J] % 5]
        return np.dstack([z, z[:, J * 5 + I % 5]])

    def interact(angle):
        a = np.exp(-angle.to_numpy() / 8)
        return np.c_[a, a * early, a * late, a * tail, a * pre, a * (f.hit == 0), a * f.blocked]

    response = interact(f.angle)
    blocks = dict(
        base=base,
        onset=pack(common),
        clock=pack(np.c_[early, late, tail]),
        actual=pack(response),
        wrong=pack(response, True),
        mirror=pack(interact(f.mirror)),
        prior=pack(interact(f.prior)),
    )
    models = dict(latest=[], onset=["onset"], clock=["onset", "clock"])
    models.update({k: ["onset", "clock", k] for k in ("actual", "wrong", "mirror", "prior")})
    masks = np.stack(
        [
            np.concatenate([np.full(v.shape[2], k == "base" or k in keys) for k, v in blocks.items()])
            for keys in models.values()
        ]
    )
    z = np.dstack(list(blocks.values())).astype("f")
    assert np.isfinite(z).all()
    return valid, z, list(models), masks.astype("f")


if __name__ == "__main__":
    main(build, "burstrace")
