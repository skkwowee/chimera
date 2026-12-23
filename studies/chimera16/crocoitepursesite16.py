"""C4 location vs general site occupancy. No future location or plant
time enters the inputs. Release proxies are not landing points."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoitefeedten16 import degrees, fit, torch
from crocoitepursebag16 import FILE as BAG
from crocoitepursestate16 import ROOT, build, g
from seleniteview16 import approach

FILE = ROOT / "crocoitepursesite-plants-local.npz"


def objective(z, d, a):
    s = a["s"]
    live = a["live"]
    x = z["x"][s, 4]
    pre = z["x"][s, 0]
    with np.load(BAG) as b:
        np.testing.assert_array_equal(s, b["s"])
        item = b["held"]
        drop = b["drop"]
    holder, active, zone = item.transpose(2, 0, 1)
    has = holder.any(1)
    released = drop[:, 0] > 0
    assert not (has & released).any()
    i = np.arange(len(s))
    carrier = holder.argmax(1)
    alt = rotate(live)[i, carrier]
    point = np.where(has[:, None], x[i, carrier, :3], drop[:, 4:7])
    valid = has | released
    dist = np.linalg.norm(point[:, None] - x[:, :, :3], axis=2)
    near = np.exp(-dist / 700) * live * valid[:, None]
    route = approach(d, dict(x=np.stack([x, x], 1), r=z["r"][s], live=live))[:, :, :, 0]
    turn = degrees(x)
    threat = (z["view"][s, 3] * np.exp(-turn / 12) * (x[:, :, 14, None] <= 0)).max(1)
    t = route[:, :5].sum(1)
    c = route[:, 5:].sum(1)
    pace = x[:, :, :3] - pre[:, :, :3]

    def offset(v):
        return v[:, :5].sum(1) - v[:, 5:].sum(1)

    unit = (point[:, None] - x[:, :, :3]) / dist[:, :, None].clip(1)
    closing = offset(near * (unit * pace).sum(2))
    zoneinfo = np.c_[
        zone[:, :5].sum(1), zone[:, 5:].sum(1), active.any(1), has, released, drop[:, 3], np.log1p(drop[:, 1])
    ]
    access = np.c_[near[:, :5].sum(1), near[:, 5:].sum(1), near[:, 5:].max(1), closing, offset(near * threat)]

    def detail(slot):
        lane = route[i, slot]
        state = np.c_[
            zone[i, slot],
            x[i, slot, 5:8],
            x[i, slot, 14] > 0,
            threat[i, slot],
            lane.max(1),
            lane.sum(1),
            (lane * t).sum(1),
            (lane * c).sum(1),
            lane.max(1) * a["age"],
        ]
        return state * has[:, None]

    def make(mode):
        return np.c_[
            zoneinfo * (mode != "base"),
            detail(alt if mode == "swap" else carrier) * (mode not in ("base", "zone")),
            access * (mode == "full"),
        ]

    return dict(
        has=has, released=released, alt=has & (alt != carrier), carrier=carrier, zone=(holder & zone).any(1)
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z, d, a, x, _ = build()
    s = a["s"]
    b, make = objective(z, d, a)
    wait = z["plant"][s] - z["t"][s]
    assert (wait > 0).all()
    actual = wait <= z["remaining"][s]
    y = np.c_[actual & (wait <= 256), actual & (wait <= 512), actual & (wait <= 1024), actual, a["win"]].astype("f")
    print(y.sum(0), flush=True)
    b.update(s=s, y=y, wait=wait)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("base", "zone", "carrier", "swap", "full"):
            v = np.c_[x["both"], make(mode)].astype("f")
            b[split + "_" + mode] = fit(v, y, tr[:, s], te[:, s], 778, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
