"""Replicate site supervision with new seeds and alternate plant clocks.
Use independent sham labels as an auxiliary control. Remove shot/step separately from
damage. Hold route set fixed but change which player owns it by side.
"""

import time

import numpy as np
from crocoitebuysite16 import ROOT, designs, development, features, fit, g, sample, target, tensor, torch

FILE = ROOT / "crocoitebuytest-clock-local.npz"


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = features(d, z)
    route = make("route")
    wrong = make("wrong")
    y = tensor(d.win.to_numpy()[z["r"]].astype("f"))
    lag = target(z)
    core = designs(z)["armed"]
    scales = np.array([1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 1, 1, 5, 5])
    c = tensor(np.c_[np.ones(len(core)), core / scales].astype("f"))
    save = {name: z[name] for name in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in (
            "route",
            "direct",
            "quiet",
            "damageoff",
            "noaim",
            "still",
            "wrongT",
            "wrongCT",
            "wrong",
            "short",
            "long",
            "shuffle",
            "none",
            "static",
        ):
            if split != "strict" and name not in ("route", "direct", "quiet", "wrong", "long", "shuffle", "none"):
                continue
            v = route.clone()
            if name in ("none", "static", "wrong"):
                v = make(name)
            if name == "wrongT":
                v[:, :, :5] = wrong[:, :, :5]
            if name == "wrongCT":
                v[:, :, 5:] = wrong[:, :, 5:]
            if name == "quiet":
                v[:, :, :, [13, 14, 19, 20]] = 0
            if name == "damageoff":
                v[:, :, :, 15:19] = 0
            if name == "noaim":
                v[:, :, :, 8:12] = 0
            if name == "still":
                v[:, :, :, [12, 23]] = 0
            label = (lag <= 64 * dict(short=6, long=24).get(name, 12)).astype("f")
            pred = []
            for seed in (1914, 1915, 1916, 1917):
                if name == "shuffle":
                    # An independent Bernoulli draw provides sham auxiliary
                    # labels without moving outcomes between train and test.
                    label = (np.random.default_rng(seed).random(len(y)) < 0.22).astype("f")
                pred.append(fit(v, c, y, tensor(label), tr, te, seed, name))
            p = np.mean(pred, 0)
            save[split + "_" + name] = p[:, :1] if name in ("direct", "shuffle") else p
            print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
