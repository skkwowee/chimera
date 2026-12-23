"""Crocoite. Weapon timing and recent aim changes of all three roles.
Keep the same candidate trio, baseline cues and held survival mass.
Rotate only the new equipment and motion history features.
"""

import time

import numpy as np
from adamitenow16 import current
from crocoitenet16 import LAW, ROOT, development, fit, g, labels, law, pairs, prepare, rotate, tensor, torch
from raspitenet16 import history

FILE = ROOT / "crocoiteequip-loaded-local.npz"


def enrich(inputs, z):
    data, plain = pairs(inputs, z)
    base = plain("full")
    ix, u, h, o = [data[k] for k in ("ix", "player", "helper", "rival")]
    kit, ammo, wait, stats = current(z)
    speed = history(z)
    ready = np.concatenate([kit, np.stack([ammo.clip(0, 30) / 30, ammo <= 3, np.exp(-wait / 6)], 2)], 2)
    peer = rotate(z["live"])

    def make(name):
        def role(slot):
            j = peer[ix, slot] if name == "wrong" else slot
            a = ready[ix, j].copy()
            b = speed[ix, j].copy()
            if name in ("base", "motion"):
                a *= 0
            if name in ("base", "weapons"):
                b *= 0
            return np.c_[a, b]

        focal, helper, rival = map(role, (u, h, o))
        if name == "pair":
            helper *= 0
        if name == "helper":
            focal *= 0
            rival *= 0
        return torch.cat([base, tensor(np.c_[focal, helper, rival].astype("f"))], 1)

    return data, make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    y, state, a, b = labels(z, data)
    weight = np.c_[np.ones(len(y)), np.eye(4)[state]]
    target = tensor((weight[:, :, None] * np.eye(9)[y, None, :]).astype("f"))
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    print("targets", len(y), np.bincount(y), flush=True)
    with np.load(LAW) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f, split, data)
            for name in ("base", "weapons", "motion", "full", "wrong", "pair", "helper"):
                if split != "strict" and name in ("pair", "helper"):
                    continue
                x = make(name)
                ix = data["ix"]
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 1:] * mass[:, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                if name == "full":
                    save[split + "_direct"] = p[:, 0]
                    save[split + "_conditional"] = p[:, 1:]
                print(
                    split, name, round(time.monotonic() - start, 2), ((q - np.eye(9)[y]) ** 2).sum(1).mean(), flush=True
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
