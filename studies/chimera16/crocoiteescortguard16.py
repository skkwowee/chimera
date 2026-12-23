"""Forecast a lethal release, a successful carrier plant and a quick
recovery after a lethal release, without selecting future drops."""

import numpy as np
from crocoitebearingnet16 import CACHE, events
from crocoiteescortlabels16 import FILE as LABEL
from crocoitepursesite16 import ROOT, build, degrees, fit, g, objective, rotate, torch

FILE = ROOT / "crocoiteescortguard-danger-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    z, d, a, x, _ = build()
    b, make = objective(z, d, a)
    q = np.flatnonzero(b["has"])
    u = a["s"][q]
    w = b["carrier"][q]
    i = np.arange(len(q))
    with np.load(LABEL) as f:
        np.testing.assert_array_equal(f["s"][q], u)
        plant, who, drop, src, _, _, back, _, lethal = f["future"][q, :9].T
    fatal = (drop <= 256) & (src == w) & (lethal > 0)
    recover = fatal & (back <= 96)
    placed = (plant <= 512) & (who == w) & (plant < drop)
    y = np.c_[fatal, recover, fatal & ~recover, placed, plant <= 512, a["win"][q]].astype("f")
    print(len(q), y.sum(0), flush=True)
    pose = z["x"][u, 4]
    live = pose[:, :, 5] > 0
    alt = rotate(live)[i, w]
    view = z["view"][u, 3]
    with np.load(CACHE) as f:
        np.testing.assert_array_equal(f["s"][q], u)
        near = np.exp(-f["route"][q] / 750)
    clock = (100 * z["r"][u, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][u, None]
    count = events(z)
    stream = np.stack([count(k, -16, 0, clock) for k in ("shot", "step", "give", "take")], 2)

    def fields(slot, old=False):
        p = pose.copy()
        if old:
            p[:, :, 3:5] = z["x"][u, 1, :, 3:5]
        aim = np.exp(-degrees(p) / 15) * (pose[:, :, 14, None] <= 0)
        target = live[:, 5:]
        facing = aim[i, 5:, slot] * target
        look = aim[i, slot, 5:] * target
        close = near[i, slot, 5:] * target
        open_ = view[i, slot, 5:] * target
        allies = live[:, :5] & (np.arange(5) != slot[:, None])
        escort = near[i, slot, :5] * allies
        help = ((view[:, :5, 5:] + 0.25 * near[:, :5, 5:]) * aim[:, :5, 5:] * allies[:, :, None]).sum(1)
        hazard = facing * (close + open_)
        cue = (hazard[:, None] @ stream[:, 5:])[:, 0]
        pressure = np.c_[
            open_.sum(1), close.max(1), close.sum(1), hazard.max(1), hazard.sum(1), (look * (open_ + close)).max(1)
        ]
        support = np.c_[escort.max(1), escort.sum(1), (help * hazard).sum(1), (help * close).sum(1), cue]
        return pressure, support

    pressure, help = fields(w)
    fake, other = fields(alt)
    stale, old = fields(w, True)
    bank = dict(u=u, y=y, w=w, lag=drop, many=w != alt, early=~b["zone"][q])
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "pressure", "full", "swap", "past", "support"):
            first = {"swap": fake, "past": stale}.get(mode, pressure)
            second = {"swap": other, "past": old}.get(mode, help)
            second = second.copy()
            if mode == "support":
                second[:, 4:] = 0
            features = np.c_[
                x["both"][q], make("full")[q], first * (mode != "base"), second * (mode not in ("base", "pressure"))
            ]
            bank[split + "_" + mode] = fit(features.astype("f"), y, tr[:, u], te[:, u], 968, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **bank)


if __name__ == "__main__":
    main()
