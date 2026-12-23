"""Wulfenite. Separate a plant within three seconds from a later one.
Both event labels use the entire preplant cohort. The later label
requires a plant after three seconds and by ten seconds. It retains
immediate plants as negatives. The three-second split is diagnostic,
not an observation of when planting began.
"""

import numpy as np
from adamitenow16 import current
from wulfenitecover16 import RAYS, align, extra, inventory, rotate
from wulfenitejoint16 import REF, ROOT, development, fit, g, labels, load, prepare, targets, tensor, time, torch

FILE = ROOT / "wulfeniteclock-split-local.npz"


def features(z, w, inputs):
    base = extra(z, w, inputs)("fight")
    c4, _ = inventory(z, w)
    with np.load(RAYS) as f:
        ix = align(f, z)
        pose = f["pose"][ix]
        vel = f["stride"][ix]
    kit, ammo, wait, s = current(z)
    speed = np.linalg.norm(vel, axis=2)
    # No recognized weapon class can include utility or an unidentified weapon.
    active = kit[:, :, :4].sum(2) > 0
    state = np.stack(
        [
            speed / 4,
            speed < 0.2,
            pose[:, :, 11],
            pose[:, :, 14] > 0,
            pose[:, :, 10] > 0,
            active,
            kit[:, :, 4],
            np.exp(-wait / 10),
            ammo > 0,
        ],
        2,
    )
    peer = rotate(z["live"])

    def make(name):
        holder = np.take_along_axis(c4, peer, 1) if name == "wrong" else c4
        v = (holder[:, :, None] * state).sum(1)
        if name in ("blank", "motion"):
            v[:, 3:] = 0
        if name in ("blank", "weapon"):
            v[:, :3] = 0
        return torch.cat([base, tensor(v.astype("f"))], 1)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    lag = labels(z, w, d)
    keep = lag > 0
    make = features(z, w, inputs)
    dead = targets(z)[-1]
    actual = tensor((6 * dead[:, :5].sum(1) + dead[:, 5:].sum(1))[keep])
    y = tensor(np.c_[lag <= 192, (lag > 192) & (lag <= 640), z["win"] == (z["u"] < 5)][keep].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f:
        for k in save:
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            mass = tensor(p)
            for name in ("blank", "motion", "weapon", "full", "wrong", "direct"):
                if split != "strict" and name not in ("blank", "full", "wrong", "direct"):
                    continue
                x = make(name)[tensor(keep)]
                mode = "direct" if name == "direct" else "joint"
                v = np.mean(
                    [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, mode) for seed in (811, 812, 813)], 0
                )
                assert np.isfinite(v).all()
                save[split + "_" + name] = v
                print(
                    split,
                    name,
                    round(time.monotonic() - start, 2),
                    ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0),
                    flush=True,
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
