"""Predict replies after 32 ticks, holding the three-player risk set fixed."""

import numpy as np
from crocoiteonairnet16 import ROOT, at, degrees, development, events, fit, g, prepare, sample, torch

FILE = ROOT / "crocoiteonairreact-return-local.npz"


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    p, _, make = prepare(z)
    a, u, i, c = [p[k] for k in ("a", "u", "i", "c")]
    x = at(z, 32)
    count = events(z)
    end = np.minimum(z["remaining"][a], z["plant"][a] - z["t"][a] - 1)

    def key(j):
        return (100 * z["r"][a].astype(np.int64) + 10 * u + j) * 10**7 + z["t"][a]

    keep = end >= 32
    for j in (i, c, u):
        keep &= x[a, j, 5] > 0
    for j in (i, c):
        keep &= count("pair", 0, 32, key(j)) == 0
    visible = z["view"][a, 4:, u, :].any(1)
    screened = ~visible[np.arange(len(a)), i] & ~visible[np.arange(len(a)), c]
    sel = np.tile(keep, 2)
    row = np.tile(a, 2)
    observer = np.tile(u, 2)
    opponent = np.r_[i, c]
    horizon = np.tile(np.minimum(end, 128), 2)
    actor = (100 * z["r"][row].astype(np.int64) + observer) * 10**7 + z["t"][row]
    pair = actor + 9 * observer * 10**7 + opponent * 10**7
    hit = count("pair", 32, horizon, pair) > 0
    y = np.c_[
        hit,
        count("give", 32, horizon, actor) > 0,
        count("shot", 32, horizon, actor) > 0,
        count("dead", 32, horizon, actor) > 0,
    ].astype("f")[sel]
    init = at(z, 0)
    orig = degrees(init)[row, observer, opponent]

    def change(h):
        v = init.copy()
        v[:, :, 3:5] = at(z, h)[:, :, 3:5]
        return orig - degrees(v)[row, observer, opponent]

    turn = np.c_[change(8), change(16), change(24), change(32)]
    angle = degrees(x)[row, observer, opponent]
    aim = np.c_[angle, np.exp(-angle / 12), turn]
    gap = np.linalg.norm(x[row, observer, :3] - x[row, opponent, :3], axis=1)
    features = np.c_[
        gap,
        z["view"][row, -1, observer, opponent],
        x[row, observer, 5],
        x[row, observer, 14] > 0,
        x[row, opponent, 5],
        count("shot", 0, 32)[row, observer],
        count("shot", 0, 32)[row, opponent],
    ]
    out = dict(a=a[keep], u=u[keep], i=i[keep], c=c[keep], screened=screened[keep], turn=turn[sel, -1], y=y)
    print(len(y), y.sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "noaim", "swap", "frozen", "direct", "current"):
            look = aim
            if mode == "swap":
                look = np.roll(aim, len(a), axis=0)
            if mode in ("noaim", "frozen"):
                look = aim * 0
            if mode == "current":
                look = np.c_[aim[:, :2], turn * 0]
            design = np.c_[make("full"), features * (mode != "frozen"), look].astype("f")[sel]
            label = y[:, :1] if mode == "direct" else y
            ids = row[sel]
            prob = np.mean([fit(design, label, tr[:, ids], te[:, ids], seed).sum(0) for seed in (681, 682, 683)], 0)
            out[split + "_" + mode] = prob
            print(split, mode, prob.mean(0), flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
