"""Predict next recorded pickup, retaining the no-pickup class.
Per-live-attacker probabilities normalized only during scoring."""

import numpy as np
from crocoiteescortlabels16 import FILE as LABEL
from crocoiteescortroutes16 import FILE as ROUTE
from crocoitefeedten16 import events
from crocoitepreaimphys16 import forward
from crocoitepurserisk16 import development, sample
from crocoitepursesite16 import BAG, ROOT, degrees, fit, g, rotate, torch

FILE = ROOT / "crocoiteescortfetch-players-local.npz"


def data(z):
    with np.load(ROUTE) as f:
        q, u, route, line, point = [f[k] for k in ("q", "u", "route", "direct", "point")]
    with np.load(BAG) as f:
        drop = f["drop"][q]
        np.testing.assert_array_equal(u, f["s"][q])
    with np.load(LABEL) as f:
        future = f["future"][q]
        np.testing.assert_array_equal(u, f["s"][q])
    wait, who = future[:, 4:6].T
    tick = z["t"][u]
    x = z["x"][u, 4]
    live = x[:, :, 5] > 0
    r, w = np.where(live[:, :5])
    i = np.arange(len(q))
    valid = wait < 99999
    assert (wait > 0).all() and ((who >= 0) == valid).all()
    assert (who[valid] < 5).all() and live[i[valid], who[valid]].all()
    assert (wait[valid] < future[valid, 0]).all()
    print(
        len(q),
        valid.sum(),
        (wait <= 320).sum(),
        "plant mismatches",
        np.sum(future[:, 0] != np.minimum(99999, z["plant"][u] - tick)),
        flush=True,
    )
    own = who[r] == w
    base = z["r"][u].astype(np.int64) * 100
    clock = (base[:, None] + np.arange(10)) * 10**7 + tick[:, None]
    count = events(z)
    stop = np.minimum(320, np.minimum(z["remaining"][u], z["plant"][u] - tick - 1))
    dead = count("dead", 0, stop[:, None], clock) > 0
    y = np.c_[own & (wait[r] <= 64), own & (wait[r] <= 192), own & (wait[r] <= 320), own, dead[r, w]]
    view = z["view"][u, 3]
    aim = np.exp(-degrees(x) / 12) * (x[:, :, 14, None] <= 0)
    incoming = (view * aim).max(1)
    outgoing = (view * aim).max(2)
    ally = live[:, :5].sum(1)
    t = np.arange(10) < 5
    ct = live & ~t

    def proximity(v):
        dist = v[:, 4]
        others = live[r] & t & (np.arange(10) != w[:, None])
        friend = np.where(others, dist[r], 1e5).min(1)
        enemy = np.where(ct, dist, 1e5).min(1)[r]
        gap = dist[r, w]
        return np.c_[
            gap,
            np.exp(-gap / 500),
            np.exp(-gap / 100),
            np.exp(-friend / 500),
            np.exp(-enemy / 500),
            gap < friend,
            gap < enemy,
        ]

    basic = np.c_[
        ally[r],
        ct.sum(1)[r],
        np.log1p(drop[r, 1]),
        drop[r, 3],
        drop[r, 2] == w,
        x[r, w, 5:8],
        x[r, w, 8].clip(0, 30),
        x[r, w, 9:12],
        x[r, w, 14] > 0,
        incoming[r, w],
        outgoing[r, w],
        z["p"][u[r]] == w,
    ]
    perm = rotate(live)[r, w]

    def movement(slot, h, j):
        start = z["x"][u[r], h, slot]
        end = z["x"][u[r], j, slot]
        diff = point[r] - end[:, :3]
        unit = diff / np.linalg.norm(diff, axis=1, keepdims=True).clip(1)
        delta = end[:, :3] - start[:, :3]
        dot = (unit * forward(end[:, 3:5])).sum(1)
        return np.c_[
            np.linalg.norm(delta, axis=1),
            (delta * unit).sum(1),
            dot,
            np.exp(8 * (dot - 1)),
            (route[r, h, slot] - route[r, j, slot]).clip(-150, 150),
            line[r, h, slot] - line[r, j, slot],
        ]

    motion = movement(w, 1, 4)
    past = movement(w, 0, 1)
    fake = movement(perm, 1, 4)
    signals = np.stack([count(key, -16, 0, clock) for key in ("give", "take", "step", "shot")], 2)
    weight = np.exp(-route[:, 4] / 650)
    zone = ((weight * ct)[:, None] @ signals)[:, 0]
    cues = np.c_[signals[r, w], zone[r]]

    def make(mode):
        step = {"past": past, "swap": fake}.get(mode, motion)
        return np.c_[
            basic,
            proximity(line),
            proximity(route) * (mode != "line"),
            step * (mode not in ("line", "nav")),
            cues * (mode == "full"),
        ].astype("f")

    return dict(
        u=u,
        q=q,
        r=r,
        w=w,
        wait=wait,
        who=who,
        y=y.astype("f"),
        lethal=drop[:, 3] > 0,
        age=drop[:, 1],
        many=ally > 1,
        nearest=np.where(live[:, :5], route[:, 4, :5], np.inf).argmin(1),
    ), make


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, make = data(z)
    u = b["u"][b["r"]]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("line", "nav", "move", "past", "swap", "full"):
            b[split + "_" + mode] = fit(make(mode), b["y"], tr[:, u], te[:, u], 914, True).sum(0)
        print(split, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
