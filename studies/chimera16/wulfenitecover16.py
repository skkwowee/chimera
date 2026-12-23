"""Wulfenite. Estimate the carrier's exposure and escort strength.
Aggregate existing miss-time pair features separately for all duels
and for the holder. Add own and opposing proximity to each site
weighted by the carrier's access. Compare a teammate substituted only
in the added features. No assumption about actual perception.
"""

import time

import numpy as np
from wulfenitenet16 import (
    RAYS,
    ROOT,
    align,
    context,
    development,
    fit,
    g,
    inventory,
    labels,
    load,
    objective,
    prepare,
    rotate,
    tensor,
    torch,
)

FILE = ROOT / "wulfenitecover-guard-local.npz"


def extra(z, w, inputs):
    core = context(z, w)("full")
    c4, _ = inventory(z, w)
    peer = rotate(z["live"])
    v = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    t = v[:, :, :, 34]
    ct = v[:, :, :, 41]
    team = t * (1 - v[:, :, :, 5])
    rival = ct * (1 - v[:, :, :, 19])
    both = team * rival
    combat = np.stack(
        [
            v[:, :, :, 28],
            team,
            rival,
            both,
            team * v[:, :, :, 29],
            rival * v[:, :, :, 36],
            v[:, :, :, 31],
            v[:, :, :, 38],
            v[:, :, :, 9],
            v[:, :, :, 23],
            v[:, :, :, 13],
            v[:, :, :, 27],
        ],
        3,
    )
    fight = combat.max((1, 2))
    a, b = objective(z, w)
    with np.load(RAYS) as f:
        x = f["pose"][align(f, z)]
    slots = np.arange(len(x))

    def measure(holder):
        i = holder.argmax(1)
        have = holder.any(1)[:, None]
        access = a[slots, i] * have
        r = access.argmax(1)
        front = a[slots, :, r]
        allies = front[:, :5] * (~holder[:, :5])
        enemy = front[:, 5:]
        dist = np.linalg.norm(x[:, :, :3] - x[slots, i, None, :3], axis=2)
        near = np.exp(-dist / 650) * z["live"] * ~holder
        cover = (team.sum(1) - team[slots, i]) * rival[slots, i]
        local = (
            np.c_[
                near[:, :5].max(1),
                near[:, :5].sum(1),
                near[:, 5:].max(1),
                near[:, 5:].sum(1),
                allies.max(1),
                allies.sum(1),
                enemy.max(1),
                enemy.sum(1),
                x[slots, i, 5] / 100,
            ]
            * have
        )
        direction = np.c_[b[slots, i] - a[slots, i], (b - a)[:, :5].sum(1), (b - a)[:, 5:].sum(1)] * have
        danger = np.c_[combat[slots, i].max(1), cover.max(1)] * have
        return local, direction, danger

    true = measure(c4)
    alt = measure(np.take_along_axis(c4, peer, 1))

    def make(name):
        local, delta, danger = alt if name == "wrong" else true
        f = fight if name in ("all", "wrong", "fight", "guard") else fight * 0
        a = local if name in ("all", "wrong", "local", "guard") else local * 0
        b = delta if name in ("all", "wrong", "motion") else delta * 0
        c = danger if name in ("all", "wrong", "fight", "guard") else danger * 0
        return torch.cat([core, tensor(np.c_[a, b, c, f].astype("f"))], 1)

    return make


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    lag = labels(z, w, d)
    keep = lag > 0
    print("pre", keep.sum(), "within 10", ((lag <= 640) & keep).sum(), flush=True)
    make = extra(z, w, inputs)
    y = tensor(np.c_[lag <= 320, lag <= 640, z["win"] == (z["u"] < 5)][keep].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "local", "motion", "fight", "guard", "all", "wrong"):
            if split != "strict" and name not in ("base", "local", "all", "wrong"):
                continue
            x = make(name)[tensor(keep)]
            v = np.mean([fit(x, y, tr[:, keep], te[:, keep], seed) for seed in (811, 812, 813)], 0)
            assert np.isfinite(v).all()
            save[split + "_" + name] = v
            print(
                split, name, round(time.monotonic() - start, 2), ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
