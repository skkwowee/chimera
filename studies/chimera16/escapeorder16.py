"""Separate ongoing pressure after enemy damage from changes to static cover."""

import numpy as np
from history16 import DEST, OUT
from orderparts16 import main
from social16 import peer_index
from tempo16 import builder as tempo


def builder(h, state, full):
    motion = tempo(h, state, full)["motion"]
    hp = h[:, -5:, :, 5]
    live = hp[:, -1] > 0
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].astype(bool)
    victim = hit.any(2) & live[:, None]
    dmg = np.maximum(-np.diff(hp.astype(float), axis=1), 0) * victim / 100
    z = np.load(OUT / "covermotion-local.npy")
    view = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    prior = z[..., 0, 0]
    now = z[..., 1, 1]
    lost = prior & ~now
    receiver = lost & ~z[..., 0, 1] & z[..., 1, 0]
    attacker = lost & ~z[..., 1, 0] & z[..., 0, 1]

    def team(x):
        return x.reshape(len(h), -1, 2, 5).sum(3).reshape(len(h), -1)

    def pool(*flags):
        return np.column_stack([team(f.sum(1)) for f in flags])

    damage = np.c_[motion, team(victim), team(dmg)]
    context = np.c_[damage, pool(prior, now, lost, receiver, attacker) / 5]
    eligible = live[:, :, None] & live[:, None, :]
    recent = hit[:, :-1].any(1) & eligible
    older = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -7:-4].any(1) & eligible
    peer = peer_index(live)
    swap = np.take_along_axis(recent, peer[:, :, None], axis=1)
    np.testing.assert_array_equal(recent.sum(1), swap.sum(1))
    common = np.c_[context, pool(recent, older)]

    def add(x):
        return np.c_[common, pool(x & now, x & view, x & lost, x & receiver, x & attacker)]

    return dict(damage=damage, context=context, common=common, actual=add(recent), swap=add(swap), older=add(older))


if __name__ == "__main__":
    main(builder, "escape")
