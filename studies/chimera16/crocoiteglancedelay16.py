"""Forecast actionable lead directly. Never discard fast contacts.
Recompute personal evidence from the feed snapshot and before."""

import numpy as np
from crocoiteglancenet16 import ROOT, data, development, events, fit, g, sample, torch
from crocoitepreaimphys16 import forward

FILE = ROOT / "crocoiteglancedelay-lead-local.npz"


def cues(z, a, h):
    u, w, p = [a[k] for k in ("u", "w", "p")]
    base = z["r"][u].astype(np.int64) * 100
    clock = base * 10**7 + z["t"][u] + h
    count = events(z)

    def stream(slot, shift):
        return np.column_stack(
            [
                count(key, b - 16, b, clock + slot * 10**7 + shift)
                for b in (-16, 0)
                for key in ("step", "shot", "give", "take")
            ]
        )

    return stream(w, 0), stream(p, 0), stream(p, -32)


def turns(z, a, h):
    u, w = [a[k] for k in ("u", "w")]
    point = a["own_loc"]
    x = z["x"][u, np.searchsorted(z["off"], h), w]

    def angle(t):
        y = z["x"][u, np.searchsorted(z["off"], t), w]
        vec = point - y[:, :3]
        dist = np.linalg.norm(vec, axis=1).clip(1)
        theta = np.degrees(np.arccos(((forward(y[:, 3:5]) * vec).sum(1) / dist).clip(-1, 1)))
        return np.c_[dist, theta, np.exp(-theta / 3), np.exp(-theta / 15)]

    current = angle(h)
    old = angle(h - 16)
    mid = angle(h - 8)
    return np.c_[current, x[:, 5], x[:, 8:12], x[:, 14] > 0], np.c_[current - mid, mid - old]


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    u = a["u"]
    lag = a["lag"]
    y = np.c_[lag < 32, (lag >= 32) & (lag < 999), (lag >= 64) & (lag < 999), a["y"][:, [0, 4, 5, 6]]].astype("f")
    bank = dict(u=u, y=y, lag=lag)
    _, enemy, stale = cues(z, a, 0)
    _, turn = turns(z, a, 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("age", "aim", "turn", "wrong", "enemy", "stale", "dist", "past"):
            if split != "strict" and mode in ("wrong", "past"):
                continue
            x = design(mode if mode in ("age", "wrong", "past", "dist") else "aim")
            extra = {"enemy": enemy, "stale": stale}.get(mode, enemy * 0)
            x = np.c_[x, turn * (mode == "turn"), extra].astype("f")
            bank[split + "_" + mode] = fit(x, y, tr[:, u], te[:, u], 912, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
