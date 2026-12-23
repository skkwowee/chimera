"""At the first grid opening, test angular separation to a second
attacker versus simply having another geometric or aimed line."""

import numpy as np
from crocoitefrontfirst16 import FILE as BOARD
from crocoitefrontfirst16 import SCENE, development, g, sample
from crocoiteonairpair16 import degrees, events
from crocoitepreaimphys16 import ROOT, fit, torch

FILE = ROOT / "crocoitefrontcross-pincer-local.npz"
NAMES = ["opponent", "self", "clean", "help", "first", "loss", "trade", "traded", "win", "death", "kill", "ally"]


def build(z, d):
    with np.load(BOARD) as f, np.load(SCENE) as b:
        s, w, p, h, v, y, base, projection, allies, margin = [
            f[k] for k in ("s", "w", "p", "h", "v", "y", "fresh", "projection", "allies", "margin")
        ]
        x, view = b["x"], b["view"]
    idx = np.arange(len(s))
    theta = degrees(x)
    slots = np.arange(10)
    live = x[:, :, 5] > 0

    def cross(k, l):
        team = (slots // 5 == k[:, None] // 5) & (slots != k[:, None]) & live
        clear = team & view[idx, :, l]
        ready = clear & (x[:, :, 14] <= 0) & (theta[idx, :, l] <= 10)
        vec = x[:, :, :3] - x[idx, l, None, :3]
        dist = np.linalg.norm(vec, axis=2).clip(1)
        unit = vec / dist[:, :, None]
        sep = np.rad2deg(np.arccos((unit * unit[idx, k, None]).sum(2).clip(-1, 1)))
        top = (sep * ready).max(1)
        width = (sep * clear).max(1)
        threat = np.exp(-theta[idx, :, l] / 10) * clear * (x[:, :, 14] <= 0)
        risk = np.exp(-theta[idx, l] / 10) * view[idx, l] * clear
        link = np.c_[
            clear.sum(1),
            ready.sum(1),
            threat.sum(1),
            risk.max(1),
            (np.exp(-dist / 600) * clear).max(1),
            (clear * x[:, :, 5]).max(1),
            (clear * x[:, :, 7]).max(1),
        ]
        angle = np.c_[width, top, (threat * sep).max(1), top >= 45, width >= 45]
        return link, angle

    link, angle = cross(w, p)
    back, reverse = cross(p, w)
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + slots) * 10**7 + z["t"][s, None]
    end = np.minimum(h + 32, np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1)))
    dead = count("dead", h[:, None], end[:, None], clock) > 0
    opp = dead[idx, p]
    selfdead = dead[idx, w]
    labels = np.c_[
        opp, selfdead, opp & ~selfdead, y[:, 11], y[:, 0], y[:, 1], y[:, 8:11], y[:, 6:8], y[:, 12], np.eye(3)[margin]
    ].astype("f")

    # Remove one direction by duplicating the
    # opposing side's actual angle features as a negative control.
    def make(mode):
        geometry = np.c_[angle, reverse]
        if mode == "wrong":
            geometry = np.c_[reverse, reverse]
        if mode == "enemy":
            geometry = np.c_[angle, angle]
        return np.c_[
            base,
            projection,
            allies * (mode != "solo"),
            link * (mode not in ("solo", "base")),
            back * (mode not in ("solo", "base")),
            geometry * (mode not in ("solo", "base", "count")),
        ].astype("f")

    return dict(
        s=s,
        w=w,
        p=p,
        v=v,
        h=h,
        y=labels,
        link=link,
        angle=angle,
        back=back,
        margin=margin,
        end=end,
        aligned=(theta[idx, w, p] <= 10) & (x[idx, w, 14] <= 0),
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = build(z, d)
    s = a["s"]
    print(len(s), a["y"].sum(0), a["angle"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "count", "base", "solo", "wrong", "enemy"):
            if split != "strict" and mode in ("wrong", "enemy"):
                continue
            x = make(mode)
            pred = np.mean([fit(x, a["y"], tr[:, s], te[:, s], seed, True).sum(0) for seed in (422, 423)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.mean(0)[:2], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
