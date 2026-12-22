"""Pyromorphite. Do site access and equipment predict imminent deaths?
Augment the same per-pair inputs with C4, kit ownership, normalized
round time and reach to both sites. Matched dimensions throughout.
Rotate added role information only among live teammates.
"""

import time

import numpy as np
from pyromorphitebomb16 import inventory, load, objective, rotate
from pyromorphitenet16 import ROOT, SETS, build, designs, development, g, prepare, targets, tensor, torch, train

FILE = ROOT / "pyromorphiterole-duty-local.npz"


def features(z, x):
    w = load(z)
    c4, kit = inventory(z, w)
    a = objective(z, w)[0]
    live = z["live"]
    clock = np.broadcast_to(w["seconds"][:, None] / 115, live.shape)
    values = np.concatenate([a, np.stack([c4, kit, clock], 2)], 2).astype("f")
    i, j = np.indices((5, 5)).reshape(2, -1)
    j += 5
    peer = rotate(live)

    def make(name):
        v = values.copy()
        if name == "blank":
            v[:] = 0
        if name == "route":
            v[:, :, 2:4] = 0
        if name == "kit":
            v[:, :, :2] = 0
        if name == "wrong":
            v = v[np.arange(len(v))[:, None], peer]
        return torch.cat([x, tensor(np.concatenate([v[:, i], v[:, j]], 2)) * (x[:, :, :1] > 0)], 2)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = features(z, build(inputs, z)("full"))
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    y = tensor(np.concatenate([designs(z)["base"], dead[:, :, None]], 2).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("blank", "full", "wrong", "route", "kit"):
            if split != "strict" and name not in ("blank", "full"):
                continue
            x = make(name)
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, 0.0) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, :36].sum(1), 1, atol=2e-6)
            risk = (p[:, 36:100].reshape(-1, 2, 32) @ SETS).reshape(-1, 10)
            assert risk[~z["live"]].max() < 1e-6
            save[split + "_" + name] = np.c_[p[:, :36], risk, p[:, -1]].astype("f")
            print(split, name, round(time.monotonic() - start, 2), p[:, -1].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
