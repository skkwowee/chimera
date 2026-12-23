"""Only update a rival's position at a geometrically permissible visual
sample. Non-observations carry the old point. Current FOV flags are
estimated, not evidence of attention or actual identification."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeedten16 import degrees
from crocoiteglancedelay16 import cues, turns
from crocoiteglancenet16 import ROOT, data, development, events, fit, g, k, sample, torch
from crocoitepreaimphys16 import forward

FILE = ROOT / "crocoiteglancerefresh-visual-local.npz"


def landmark(z, a, design, h):
    u, w, p = [a[key] for key in ("u", "w", "p")]
    tick = z["t"][u]
    stop = np.minimum(256, np.minimum(z["remaining"][u], z["plant"][u] - tick - 1))
    x = z["x"][u, np.searchsorted(z["off"], h)]
    live = x[:, :, 5] > 0
    keep = live[np.arange(len(x)), w] & live[np.arange(len(x)), p] & (stop > h)
    base = z["r"][u].astype(np.int64) * 100
    log = np.r_[k.events()["pair"], 10**18]

    def lag(i, j):
        key = (base + i * 10 + j) * 10**7 + tick
        t = log[np.searchsorted(log, key + h, "right")] - key
        return np.where(t <= stop, t - h, 999)

    give = lag(w, p)
    take = lag(p, w)
    wait = np.minimum(give, take)
    count = events(z)
    dead = count("dead", h, stop, (base + w) * 10**7 + tick) > 0
    y = np.c_[wait < 999, wait < 32, (wait >= 32) & (wait < 999), give < 999, take < 999, a["y"][:, 4:6], dead].astype(
        "f"
    )
    if h == 0:
        np.testing.assert_array_equal(wait, a["lag"])
    eye = x[np.arange(len(x)), w]
    past = a["own_loc"]
    last = past.copy()
    age = a["own_lag"].copy() + h
    wrong = a["own_wrong"].copy()
    count_seen = np.zeros(len(w), int)
    for j in range(0, h + 1, 8):
        current = z["x"][u, np.searchsorted(z["off"], j)]
        m = np.arange(len(u))
        visible = (
            z["view"][u, np.searchsorted(z["hs"], j), w, p]
            & (degrees(current)[m, w, p] <= 45)
            & (current[m, w, 14] <= 0)
        )
        age[visible] = h - j
        last[visible] = current[m, p, :3][visible]
        alt = rotate(current[:, :, 5] > 0)[m, p]
        wrong[visible] = current[m, alt, :3][visible]
        count_seen += visible

    def geometry(point):
        delta = point - eye[:, :3]
        dist = np.linalg.norm(delta, axis=1).clip(1)
        gap = np.degrees(np.arccos(((forward(eye[:, 3:5]) * delta).sum(1) / dist).clip(-1, 1)))
        return np.c_[np.exp(-dist / 600), np.exp(-gap / 15), np.exp(-gap / 3), np.exp(-gap / 1), gap]

    own, enemy, stale = cues(z, a, h)
    pose, turn = turns(z, a, h)
    update = np.c_[pose, turn, own]
    old = design("aim")
    seen = np.c_[count_seen, age == 0, age <= 8, np.exp(-age / 32)]

    def make(mode):
        extra = {"enemy": enemy, "stale": stale}.get(mode, enemy * 0)
        point = wrong if mode == "wrong" else last
        visual = mode not in ("hold", "self")
        geo = geometry(point) * (visual and mode != "flag")
        return np.c_[old, update * (mode != "hold"), seen * visual, geo, extra][keep].astype("f")

    return dict(
        u=u[keep],
        y=y[keep],
        lag=wait[keep],
        seen=age[keep] == 0,
        trade=a["trade"][keep],
        previous=a["lag"][keep] <= h,
        any=count_seen[keep] > 0,
        idx=np.flatnonzero(keep),
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = data(z)
    bank = {}
    for h in (0, 32):
        b, make = landmark(z, a, design, h)
        u = b["u"]
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("hold", "self", "flag", "visual", "wrong", "enemy", "stale"):
                if split != "strict" and mode in ("wrong", "stale"):
                    continue
                b[split + "_" + mode] = fit(make(mode), b["y"], tr[:, u], te[:, u], 847, True).sum(0)
            print(h, split, len(u), flush=True)
        bank.update({str(h) + "_" + k: v for k, v in b.items()})
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
