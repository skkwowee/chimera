"""Reforecast the original four-second window on unchanged rosters.
Retain all active, preplant, no-intervening-death feeds at each tick.
Routes and C4 inventory remain anchored at the original feed."""

import numpy as np
from crocoitebearingnet16 import degrees, events, rotate
from crocoitepinchedges16 import edges
from crocoitepinchpool16 import ROOT, build, context, development, fit, g, sample, targets, torch

FILE = ROOT / "crocoiteriposteupdate-step-local.npz"


def update(z, a, h):
    s = a["s"]
    j = np.searchsorted(z["off"], h)
    k = np.searchsorted(z["hs"], h)
    assert z["off"][j] == z["hs"][k] == h
    x = z["x"][s, j]
    start = z["x"][s, 4]
    live = x[:, :, 5] > 0
    keep = (live == (start[:, :, 5] > 0)).all(1) & (z["remaining"][s] > h) & (z["plant"][s] > z["t"][s] + h)
    b = {key: v[keep] for key, v in a.items()}
    assert (b["lag"] > h).all()
    b["lag"] = np.where(b["lag"] == 999, 999, b["lag"] - h)
    b["nxt"] = np.where(b["nxt"] == 999, 999, b["nxt"] - h)
    base = build(z, a)("full")
    i = np.arange(len(s))[:, None]
    p, w = edges()
    slot = np.arange(10)
    view = z["view"][s, k]
    fog = z["veil"][s, k]
    perm = rotate(live)
    opp = live[:, :, None] & live[:, None, :] & (slot[:, None] // 5 != slot // 5)
    unit = x[:, w, :3] - x[:, p, :3]
    gap = np.linalg.norm(unit, axis=2)
    unit /= gap[:, :, None].clip(1)
    clock = (100 * z["r"][s, None].astype(np.int64) + slot) * 10**7 + z["t"][s, None]
    count = events(z)
    stream = np.stack([count(key, h - 16, h, clock) for key in ("shot", "step", "give", "take")], 2).clip(0, 3)
    delta = x[:, :, :3] - start[:, :, :3]

    def make(mode):
        v = base.copy()
        if mode == "hold":
            return v[keep]
        if mode in ("status", "full", "swap", "frozen", "silent", "last"):
            for sl, offset in ((p, 0), (w, 10)):
                v[:, :, offset : offset + 7] = np.stack(
                    [
                        x[:, sl, 5] / 100,
                        x[:, sl, 6] / 100,
                        x[:, sl, 7] / 4500,
                        x[:, sl, 8].clip(0, 30) / 30,
                        x[:, sl, 9],
                        x[:, sl, 10],
                        x[:, sl, 14] > 0,
                    ],
                    2,
                )
                v[:, :, offset + 9] = np.linalg.norm(delta[:, sl], axis=2) / 60
            if mode != "silent":
                v[:, :, 36:40] = stream[:, p]
                v[:, :, 40:44] = stream[:, w]
        if mode != "status":
            pose = x.copy()
            if mode == "frozen":
                pose[:, :, 3:5] = start[:, :, 3:5]
            if mode == "swap":
                pose[:, :, 3:5] = x[i, perm, 3:5]
            if mode == "last":
                pose[:, :, 3:5] = z["x"][s, j - 1, :, 3:5]
            aim = np.exp(-degrees(pose) / 12) * (x[:, :, 14, None] <= 0)
            one, two = aim[:, p, w], aim[:, w, p]
            clear = view[:, p, w]
            v[:, :, 20] = np.exp(-gap / 850)
            v[:, :, 22:30] = np.stack(
                [
                    clear,
                    fog[:, p, w],
                    one,
                    two,
                    one * clear,
                    two * clear,
                    (delta[:, p] * unit).sum(2) / 60,
                    -(delta[:, w] * unit).sum(2) / 60,
                ],
                2,
            )
            # Preserve original route distances for every candidate.
            route = np.zeros_like(aim)
            route[:, p, w] = base[:, :, 21]
            weighted = aim * (view + 0.3 * route) * opp
            cross = weighted.sum(1)[:, w] - weighted[:, p, w]
            reply = weighted.sum(1)[:, p] - weighted[:, w, p]
            v[:, :, 30:36] = np.stack(
                [cross, reply, cross * one, reply * one, weighted.sum(2)[:, p], weighted.sum(2)[:, w]], 2
            )
        return v[keep]

    return b, make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a = targets(z)
    bank = {}
    for h in (16, 32):
        b, make = update(z, a, h)
        board = context(z, b)
        s = b["s"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("hold", "full", "frozen", "status", "view", "swap", "silent", "last"):
                if split != "strict" and mode not in ("hold", "full", "frozen"):
                    continue
                if h == 16 and mode in ("silent", "last"):
                    continue
                b[split + "_" + mode] = fit(make(mode), board, b, tr[:, s], te[:, s], 729, "local")
                print(h, split, mode, len(s), flush=True)
        bank.update({str(h) + "_" + k: v for k, v in b.items()})
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
