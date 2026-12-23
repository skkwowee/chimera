"""Estimate objective access from movement and a nominal clock.
Inventory is frozen at the feed. Route, walking speed and plant
allowance are heuristics, not inferred plans or server deadlines."""

import numpy as np
from crocoiteirispersonal16 import development, fit, g, rotate, sample, torch
from crocoitejasperroute16 import FILE as ROUTE
from crocoitejasperroute16 import ROOT
from scipy.special import expit

FILE = ROOT / "crocoitejasperrace-board-local.npz"


def inputs(z, f, mode):
    s = f["s"]
    live = f["live"]
    drop = f["drop"]
    item = f["held"]
    has = item[:, :, 0].any(1)
    release = drop[:, 0] > 0
    idx = np.arange(len(s))
    slot = item[:, :, 0].argmax(1)
    if mode == "wrong":
        slot = rotate(live)[idx, slot]
    x = z["x"][s, 4 if mode == "old" else 8]
    route = f["dist"][:, :, :, int(mode == "straight")]
    origin = route[:, :10]
    dist = origin if mode == "old" else route[:, 10:20]
    speed = (origin - dist).clip(-120, 120) / 110
    if mode == "reverse":
        speed = -speed
    if mode == "still":
        speed = speed * 0
    away = np.linalg.norm(x[:, :, :3] - drop[:, None, 4:7], axis=2)
    approach = np.where(live, away, 1e5)
    pickup = approach[:, :5].min(1)
    deny = approach[:, 5:].min(1)
    tosite = np.where(has[:, None], dist[idx, slot], route[:, 20] + pickup[:, None])
    if mode == "swap":
        tosite = tosite[:, ::-1]
    time = tosite / 220 + 3.2
    left = 115 - f["age"]
    slack = left[:, None] - time
    if mode == "clock":
        slack = np.ones_like(slack) * 30
    near = np.exp(-dist / 850) * live[:, :, None]
    adv = near * (1 + speed * 0.5)
    t = adv[:, :5]
    c = adv[:, 5:]
    # Sort by estimated route from feed carrier or release proxy.
    order = tosite.argsort(1)
    lead = np.where(live[:, :, None], dist, 1e5)
    fastest = lead[:, 5:].min(1) / 220
    race = expit((fastest - time) / 2)
    usable = expit(slack / 2)
    rush = expit((16 - left) / 4) if mode != "clock" else left * 0
    w = adv * (x[:, :, 5:6].clip(0) / 100) ** 0.5
    features = [
        np.exp(-tosite / 850),
        tosite / 220,
        usable,
        race,
        race * usable,
        t.sum(1),
        c.sum(1),
        t.max(1),
        c.max(1),
        w[:, :5].sum(1) - w[:, 5:].sum(1),
        speed[idx, slot] * has[:, None],
        (near * speed)[:, :5].sum(1),
        (near * speed)[:, 5:].sum(1),
        rush[:, None] * usable,
    ]
    board = np.stack([np.take_along_axis(v, order, axis=1) for v in features], 2)
    access = np.c_[
        board.reshape(len(s), -1) * (has | release)[:, None],
        release * np.exp(-pickup / 600),
        release * np.exp(-deny / 600),
        release * expit((deny - pickup) / 300),
        rush,
    ]
    return access * (mode != "base")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(ROUTE) as f:
        s = f["s"]
        y = f["y"]
        terminal = np.eye(4)[(2 * y[:, 3] + y[:, 4]).astype(int)]
        targets = np.c_[y, terminal].astype("f")
        state = f["state"]
        out = dict(s=s, y=targets)
        print(state.shape, targets.sum(0), flush=True)
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for mode in ("base", "race", "wrong", "swap", "still", "old", "reverse", "clock", "straight"):
                if split != "strict" and mode in ("old", "reverse", "straight"):
                    continue
                x = np.c_[state, inputs(z, f, mode)].astype("f")
                assert np.isfinite(x).all()
                out[split + "_" + mode] = fit(x, targets, tr[:, s], te[:, s], 511, True).sum(0)
            print(split, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
