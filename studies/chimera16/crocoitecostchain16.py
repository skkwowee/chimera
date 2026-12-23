"""Factorize prospective trade into a death and a conditional return.
Learn the second step on observed gun deaths inside each training fold.
The future death and its timing never select prediction rows."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitecosttrade16 import EDGE, TEN, timing
from crocoitefrontten16 import RAY, ROOT, at, degrees, development, events, fit, g, sample, torch

FILE = ROOT / "crocoitecostchain-factors-local.npz"


def features(z, b, e):
    s, live, view = b["s"], b["live"], b["view"]
    q, w, p = b["q"][e["ix"]], e["w"], e["p"]
    x = at(z, 32)[s]
    slot = np.arange(10)
    angle = degrees(x)
    old = degrees(at(z, 16)[s])
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    ally = (slot // 5 == w[:, None] // 5) & (slot != w[:, None]) & live[q]
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        path = f["moves"][:, :, :, 0].astype("f")
    alt = rotate(live)[q, p]
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)
    pulse = np.stack([count(name, h - 16, h, clock) for name in ("step", "shot", "give", "take") for h in (16, 32)], 2)
    base = np.c_[
        x[q, w, 5],
        x[q, p, 5],
        x[q, p, 7],
        x[q, w, 7],
        x[q, p, 14] > 0,
        angle[q, p, w],
        angle[q, w, p],
        dist[q, w, p],
        view[q, p, w],
        view[q, w, p],
        ally.sum(1),
    ]

    def design(mode):
        v = alt if mode == "wrong" else p
        r = q[:, None]
        now = view[r, slot, v[:, None]]
        eye = np.exp(-angle[r, slot, v[:, None]] / 12) * (x[q, :, 14] <= 0)
        earlier = np.exp(-old[r, slot, v[:, None]] / 12)
        moves = path[r, slot, v[:, None]] * (mode != "static")
        line = np.maximum(now, moves.mean(2))
        links = [
            now,
            eye,
            eye * now,
            line,
            line * eye,
            (line * eye) * (eye - earlier),
            np.exp(-dist[q, w] / 600) * line,
            np.exp(-dist[r, slot, v[:, None]] / 600) * line,
            (x[q, :, 7] / 4500) * eye * line,
        ]
        links.extend([moves[:, :, t] * eye for t in range(3)])
        feat = np.stack(links, 2) * ally[:, :, None]
        return np.c_[
            base, path[q, p, w] * (mode != "static"), (mode != "mute") * pulse[q, p], feat.max(1), feat.sum(1)
        ].astype("f")

    return design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(TEN) as b, np.load(EDGE) as e:
        design = features(z, b, e)
        s, w, p, y = e["s"], e["w"], e["p"], e["y"]
        t, u = timing(z, s, w, p)
        dead = y[:, 8] > 0
        trade = y[:, 9] > 0
        target = np.c_[trade, dead, trade & (t >= 16), trade & (u - t <= 32), dead & (t >= 16)].astype("f")
        bank = dict(s=s, w=w, p=p, y=target)
        for mode in ("full", "static", "wrong", "mute", "direct"):
            x = design(mode)
            for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
                if split != "strict" and mode == "mute":
                    continue
                train = tr[:, s] if mode == "direct" else tr[:, s] & dead
                labels = target if mode == "direct" else target[:, [0, 2, 3, 4]]
                pred = fit(x, labels, train, te[:, s], 111, True).sum(0)
                bank[split + "_" + mode] = pred
                print(split, mode, pred[:, 0].mean(), flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
