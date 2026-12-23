"""Outer-training calibration and nonlinear interactions for pair openings."""

import numpy as np
from crocoiteeuclasewakeopen16 import SPLITS, design, load, path, store


def fit(x, y, i, tr, te):
    unique, group = np.unique(tr.T, axis=0, return_inverse=True)
    u = group[i]
    idx = np.argsort(u)
    xx = x[idx].astype(float)
    yy = y[idx]
    n = len(unique)
    d = x.shape[1]
    matrix = np.zeros((n, d, d))
    rhs = np.zeros((n, d, y.shape[1]))
    ends = np.r_[0, np.bincount(u, minlength=n).cumsum()]
    for h in range(n):
        block = xx[ends[h] : ends[h + 1]]
        matrix[h] = block.T @ block
        rhs[h] = block.T @ yy[ends[h] : ends[h + 1]]
    penalty = np.eye(d) * 6
    penalty[0, 0] = 0

    def total(m):
        return (unique.T @ m.reshape(n, -1)).reshape(len(tr), *m.shape[1:])

    w = np.linalg.solve(total(matrix) + penalty, total(rhs))
    assert (te.sum(0) == 1).all() and not (tr & te).any()
    # Calibrate each prediction on its own training fold with partial pooling.
    out = np.zeros_like(y)
    raw = np.zeros_like(y)
    edges = np.array(
        [-0.02, -0.005, 0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60]
    )
    for fold, read in enumerate(te):
        use = read[i]
        train = tr[fold, i]
        p = x @ w[fold]
        raw[use] = p[use]
        for j in range(y.shape[1]):
            key = np.searchsorted(edges, p[:, j])
            counts = np.bincount(key[train], minlength=len(edges) + 1)
            sums = np.bincount(key[train], weights=y[train, j], minlength=len(edges) + 1)
            prior = np.r_[0, (edges[1:] + edges[:-1]) / 2, 0.65].clip(0.001, 1)
            out[use, j] = ((sums + 30 * prior) / (counts + 30))[key[use]]
    return out, raw.clip(0, 1)


def interactions(X):
    a = X["aim"]
    m = X["motion"]
    aim = a[:, -5:-3]
    speed = a[:, -10:-8].clip(0, 1)
    r = a[:, 1:2]
    lead = m[:, -4:-2]
    cross = m[:, -8:-4]
    cols = [
        a,
        aim**2,
        np.sqrt(aim),
        speed * aim,
        speed[:, ::-1] * aim,
        speed.prod(1),
        a[:, -3:-2] * speed,
        aim * r**2,
        aim * a[:, 3:6].sum(1, keepdims=True),
    ]
    fixed = np.column_stack(cols)
    dynamic = np.column_stack(
        [
            fixed,
            m[:, a.shape[1] :],
            lead**2,
            lead * speed,
            lead * speed[:, ::-1],
            lead.prod(1),
            cross.clip(0),
            (-cross).clip(0),
            cross * np.tile(aim, (1, 2)),
            lead * aim,
            lead * r,
        ]
    )
    return dict(
        fixed=fixed,
        dynamic=dynamic,
        activity=np.c_[dynamic, X["cues"][:, -6:], X["cues"][:, -6:] * np.tile(aim, (1, 3))],
    )


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    X, y, data = design(b, z, a)
    out = {}
    for name, x in interactions(X).items():
        for split in SPLITS:
            key = split + "_" + name
            out[key], out[key + "raw"] = fit(x, y, data["i"], b[split + "_tr"], b[split + "_te"])
            print(key, x.shape)
    np.savez(store("curve"), **out)


if __name__ == "__main__":
    main()
