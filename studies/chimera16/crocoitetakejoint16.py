"""One row per side of the duel with no current allied line.
Predict first sampled recovery jointly with preplant casualty balance."""

import numpy as np
from crocoitecontestvalue16 import context
from crocoitetakenet16 import ROOT, at, development, events, fit, g, prepare, sample, torch

FILE = ROOT / "crocoitetakejoint-contact-local.npz"
NAMES = [
    "win",
    "original",
    "ally",
    "overlap",
    "none",
    "advantage",
    "loss",
    "survive",
    "kill",
    "help",
    "trade",
    "punish",
    "handoff",
    "aim",
    "teammate_death",
]


def assemble(z, d):
    a, make = prepare(z)
    q, w, v, p, s, y, vacant = [a[k] for k in ("q", "w", "v", "p", "s", "y", "vacant")]
    anchor = w == v
    ix = np.flatnonzero(vacant & anchor)
    assert np.array_equal(np.unique(q[vacant]), q[ix])
    group = np.searchsorted(q[ix], q)
    mate = vacant & ~anchor

    def pool(value, reduce=np.add):
        target = np.zeros((len(ix), *value.shape[1:]), dtype=value.dtype)
        reduce.at(target, group[mate], value[mate])
        return target

    orig = y[ix, 14] > 0
    n = pool(y[:, 14])
    cell = np.select([orig & (n > 0), n > 1, orig, n > 0], [3, 3, 1, 2], 0)
    s, p, v = s[ix], p[ix], v[ix]
    u = np.where(v == z["i"][s], p, v)
    _, pressure, win, _ = context(z, d, s, np.full_like(s, 32), u)
    x = at(z, 32)[s]
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    end = np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1))
    lost = events(z)("dead", 32, end[:, None], clock) > 0
    side = v < 5
    net = (lost[:, 5:].sum(1) - lost[:, :5].sum(1)) * np.where(side, 1, -1)
    margin = np.sign(net) + 1
    joint = margin * 4 + cell
    count = pool(np.ones(len(y)))
    covered = pool(y[:, 18]) > 0
    labels = np.c_[
        win == side,
        cell == 1,
        cell == 2,
        cell == 3,
        cell == 0,
        net > 0,
        net < 0,
        1 - y[ix, 9],
        y[ix, 10],
        pool(y[:, 7]) > 0,
        pool(y[:, 13]) > 0,
        pool(y[:, 8]) > 0,
        covered,
        pool(y[:, 5]) > 0,
        pool(y[:, 9]) > 0,
        np.eye(12)[joint],
    ].astype("f")
    assert np.all(~covered | (cell == 2))
    gap = np.linalg.norm(x[np.arange(len(s)), p, :3] - x[np.arange(len(s)), v, :3], axis=1)

    def design(mode):
        mat = make(mode)
        own = mat[ix]
        ally = mat[:, :13]
        attack = mat[:, -15:]
        partial = np.c_[np.exp(-mat[:, 3] / 600), np.exp(-mat[:, 10] / 20), ally[:, 4:8], attack]
        pooled = pool(partial, np.maximum)
        if mode == "self":
            pooled *= 0
        sign = np.where(side[:, None], 1, -1)
        return np.c_[own, count, pooled, gap, pressure * sign].astype("f")

    return dict(
        q=q[ix],
        ix=ix,
        s=s,
        v=v,
        p=p,
        y=labels,
        cell=cell,
        margin=margin,
        joint=joint,
        count=count,
        pressure=pressure,
        win=win,
    ), design


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, design = assemble(z, d)
    s = a["s"]
    print(len(s), a["y"].sum(0), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "none", "self", "peer", "direct", "event"):
            if split != "strict" and mode in ("peer", "event"):
                continue
            x = design(mode)
            y = a["y"]
            if mode == "direct":
                y = y[:, :1]
            if mode == "event":
                y = y[:, 1:5]
            p = np.mean([fit(x, y, tr[:, s], te[:, s], seed, True).sum(0) for seed in (805, 806)], 0)
            a[split + "_" + mode] = p
            print(split, mode, p.mean(0)[:3], flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
