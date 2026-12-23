"""Broader response history, gated on a candidate caller and remaining rival."""

import numpy as np
from crocoiteeuclasespheneangle16 import OUT, inputs, links, sample
from crocoitefeednet16 import degrees, events

FILE = OUT / "crocoiteeuclasesphenepulse-local.npz"


def main():
    b = inputs()
    z = sample()
    s = b["s"]
    u = z["x"][s, 4]
    prev = z["x"][s, 1]
    hold = u.copy()
    hold[:, :, 3:5] = prev[:, :, 3:5]
    n = np.arange(len(u))[:, None, None]
    i, j, h, reply, repeat = links()
    rival = j[None, :, None]
    clear = u[n, h, 14] <= 0

    def focus(v):
        return np.exp(-degrees(v)[n, h, rival] / 35)

    gain = focus(u) - focus(hold)
    motion = focus(hold) - focus(prev)
    dist = np.linalg.norm(prev[n, h, :3] - prev[n, rival, :3], axis=-1)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    count = events(z)
    prior = z["view"][s, 0][n, h, rival] & (prev[n, h, 14] <= 0) & (degrees(prev)[n, h, rival] <= 55)
    out = {}
    for end in [-16, -40]:

        def cue(name, scale, end=end):
            return (count(name, end - 24, end, clock)[n, rival] > 0) * np.exp(-dist / scale)

        signals = dict(
            steps=cue("step", 650), fire=cue("shot", 1600), hurt=cue("give", 1600), sight=prior.astype(float)
        )
        signals["react"] = np.maximum.reduce(list(signals.values()))
        if end == -40:
            signals = {"old": signals["react"]}
        else:
            signals.update(move=signals["react"], turn=np.ones_like(gain))
        for mode, signal in signals.items():
            turn = motion if mode == "move" else gain
            out[mode] = (clear * signal * np.clip(4 * turn, 0, 1)).astype("f")
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
