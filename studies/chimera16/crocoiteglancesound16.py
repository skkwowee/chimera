"""Dissect privileged rival cue types. This is an upper-information
comparison. No inference that a footstep or shot was heard."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteglancedelay16 import cues
from crocoiteglancenet16 import ROOT, data, development, fit, g, k, sample, torch

FILE = ROOT / "crocoiteglancesound-streams-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = data(z)
    u, w, p = [a[key] for key in ("u", "w", "p")]
    tick = z["t"][u]
    base = z["r"][u].astype(np.int64) * 100
    log = k.events()["pair"]

    def recent(i, j):
        key = (base + i * 10 + j) * 10**7 + tick
        return np.searchsorted(log, key + 1) > np.searchsorted(log, key - 64)

    active = recent(w, p) | recent(p, w)
    alt = rotate(z["x"][u, 4, :, 5] > 0)[np.arange(len(u)), p]
    _, enemy, stale = cues(z, a, 0)
    _, wrong, _ = cues(z, dict(a, p=alt), 0)
    lag = a["lag"]
    y = np.c_[lag < 32, (lag >= 32) & (lag < 999), a["y"][:, [0, 4, 5, 6]]].astype("f")
    bank = dict(u=u, y=y, active=active, screen=a["screen"], alt=alt != p, role=a["trade"] | a["winner"])
    x = make("aim")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("mute", "step", "shot", "harm", "all", "wrong", "stale"):
            v = {"wrong": wrong, "stale": stale}.get(mode, enemy)
            use = {"mute": [0, 0, 0, 0], "step": [1, 0, 0, 0], "shot": [0, 1, 0, 0], "harm": [0, 0, 1, 1]}.get(
                mode, [1] * 4
            )
            bank[split + "_" + mode] = fit(
                np.c_[x, v * np.tile(use, 2)].astype("f"), y, tr[:, u], te[:, u], 347, True
            ).sum(0)
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
