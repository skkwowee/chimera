"""Can the first report teach the model to forecast later danger?
Pool initial nonfatal and updated landmarks within training folds only.
Evaluate the same +16 cohort as the dedicated model, through +128.
"""

import numpy as np
from crocoitepulsenet16 import at, degrees, events, rays, refresh, rotate
from crocoitetempopair16 import ROOT, development, eligible, fit, g, outcomes, sample, tensor, torch


def initial(z):
    return z["dmg"] < at(z, -1)[np.arange(len(z["r"])), z["j"], 5]


FILE = ROOT / "crocoitetempopool-twin-local.npz"


def clock(z, update):
    q = np.flatnonzero(eligible(z) if update else initial(z))
    row = np.arange(len(q))
    i, j = z["i"][q], z["j"][q]
    slot = np.arange(10)
    roles = np.stack([slot == i[:, None], slot == j[:, None]], 2)
    count = events(z)
    side = slot // 5
    opposed = side[:, None] != side
    obs = refresh(z)[q] if update else rays(z)[q]

    def frame(h, k):
        a = at(z, h)[q].copy()
        if h == -1:
            a[row, j, 5] -= z["dmg"][q]
        live = a[:, :, 5] > 0
        dist = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
        aim = degrees(a)
        clear = obs[:, k, :, :, 0]
        visible = clear & opposed & (a[:, :, 14, None] <= 0)
        line = visible * np.exp(-aim / 10)
        fine = visible * np.exp(-aim / 2.5)
        edge = np.stack(
            [
                np.broadcast_to(opposed, dist.shape),
                np.exp(-dist / 850),
                np.exp(-aim / 10),
                np.exp(-aim.transpose(0, 2, 1) / 10),
                clear,
                obs[:, k, :, :, 1],
                line,
                line.transpose(0, 2, 1),
                fine,
                fine.transpose(0, 2, 1),
            ],
            3,
        )
        node = np.stack(
            [
                live,
                a[:, :, 5] / 100,
                a[:, :, 6] / 100,
                a[:, :, 7] / 4500,
                a[:, :, 8].clip(0, 30) / 30,
                a[:, :, 9],
                a[:, :, 10],
                a[:, :, 11],
                a[:, :, 14] > 0,
                np.broadcast_to(side, live.shape),
            ],
            2,
        )
        return node, edge

    n, e = frame(16 if update else -1, -1)
    end = 16 if update else -1

    def cues(t):
        return np.stack([count(k, t - 16, t)[q].clip(0, 4) / 2 for k in ("give", "take", "shot", "step")], 2)

    dmg = roles[:, :, 1] * z["dmg"][q, None] / 100
    zeros = np.zeros((*dmg.shape, 1))
    node = np.concatenate(
        [n, cues(end - 16), cues(end), dmg[:, :, None], zeros + float(update), zeros, zeros, roles, zeros], 2
    )
    if update:
        state, live = outcomes(z)
    else:
        live = n[:, :, 0] > 0
        early = count("dead", -1, 48)[q] > 0
        late = count("dead", 48, 128)[q] > 0
        hurt = count("take", 0, 128)[q] > 0
        state = np.where(early, 2, np.where(late, 3, hurt.astype(int)))
    labels = np.eye(4)[state] * live[:, :, None]
    duel = labels[row, i, :, None] * labels[row, j, None, :]
    labels[row, i] = 0
    labels[row, j] = 0
    y = np.c_[labels.reshape(len(q), 40), duel.reshape(len(q), 16)]
    return node, e, y, q


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    old = clock(z, False)
    new = clock(z, True)
    n = len(new[-1])
    x, e, y, q = [np.concatenate([a, b]) for a, b in zip(new, old, strict=True)]
    save = {k: z[k][q[:n]] for k in ("r", "t", "i", "j")}
    i, j = save["i"], save["j"]
    r = np.arange(n)
    order = rotate(x[:, :, 0] > 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][q]):
        te = te.copy()
        te[:, n:] = False
        for mode in ("dedicated", "pool", "noflag", "transfer", "wrong", "silent", "nosignal"):
            if split != "strict" and mode not in ("dedicated", "pool", "transfer", "silent"):
                continue
            train = tr.copy()
            node = x.copy()
            edge = e
            if mode == "dedicated":
                train[:, n:] = False
            if mode == "transfer":
                train[:, :n] = False
            if mode in ("transfer", "noflag"):
                node[:, :, 19] = 0
            if mode == "silent":
                node[:, :, [12, 13, 16, 17]] = 0
            if mode == "nosignal":
                node[:, :, 10:18] = 0
            if mode == "wrong":
                edge = e[np.arange(len(x))[:, None, None], order[:, :, None], order[:, None, :]]
            a, b, c = [tensor(v.astype("f")) for v in (node, edge, y)]
            p = np.mean([fit(a, b, c, train, te, seed, "joint")[:n] for seed in (222, 223)], 0)
            pair = p[:, 40:].reshape(n, 4, 4)
            unary = p[:, :40].reshape(n, 10, 4)
            unary[r, i] = pair.sum(2)
            unary[r, j] = pair.sum(1)
            np.testing.assert_allclose(unary.sum(2), 1, atol=1e-5)
            save[split + "_" + mode] = p
            print(split, mode, ((pair - y[:n, 40:].reshape(n, 4, 4)) ** 2).sum((1, 2)).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
