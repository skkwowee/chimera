"""Forecast a two-second lane replacement followed by teammate combat
between +2 and +5 seconds. Link at player level, no spatial attribution."""

import numpy as np
from crocoitefeedten16 import events
from crocoiteonyxpair16 import GRID, OWNER, RAY, ROOT, development, fit, g, pairs, sample, torch

FILE = ROOT / "crocoiteonyxfollow-local.npz"
NAMES = [
    "support",
    "response",
    "shot",
    "damage",
    "loss",
    "then_shot",
    "then_damage",
    "then_loss",
    "five",
    "fresh",
    "deliver",
    "receive",
]


def targets(z, a):
    i = a["i"]
    q = a["q"][i]
    s = a["s"][q]
    clock = (z["r"][s].astype(np.int64) * 100 + a["u"]) * 10**7 + z["t"][s]
    count = events(z)

    def pulse(k):
        return count(k, 128, np.maximum(128, np.minimum(320, z["remaining"][s])), clock) > 0

    shot, give, take, dead = map(pulse, ("shot", "give", "take", "dead"))
    damage = give | take
    reply = a["y"][:, 2] > 0
    return np.c_[
        a["y"][:, 0],
        reply,
        shot,
        damage,
        dead,
        reply & shot,
        reply & damage,
        reply & dead,
        a["y"][:, 3],
        a["y"][:, 7],
        reply & give,
        reply & take,
    ].astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(OWNER) as a, np.load(GRID) as b, np.load(RAY) as r:
        out, design = pairs(z, a, b, r)
        s = out["s"][out["q"][out["i"]]]
        out["y"] = targets(z, out)
        print(out["y"].sum(0), flush=True)
        x = design("full")
        # Each role has 15 state, 6 history and 18 pulse fields.
        assert x.shape[1] == 82
        shapes = dict(full=x, still=design("still"), mute=design("mute"), wrong=design("wrong"))
        for mode, cols in (("gaze", [11, 14, 15, 18]), ("ray", [12, 13, 14]), ("velocity", [16, 17, 19, 20])):
            v = x.copy()
            v[:, np.r_[cols, np.array(cols) + 39]] = 0
            shapes[mode] = v
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode, mat in shapes.items():
                if split != "strict" and mode in ("wrong", "velocity"):
                    continue
                out[split + "_" + mode] = fit(mat, out["y"], tr[:, s], te[:, s], 433, True).sum(0)
                print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
