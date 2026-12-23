"""Forecast reopening for specific directed opponent pairs. Only the labels look past tick 16."""

import numpy as np
from crocoiteeuclaseopalinerace16 import SPLITS, order
from crocoiteeuclasequilldata16 import events, path
from crocoiteeuclasewakedata16 import follow, load, local, rotate, store


def design(b, z, a):
    s = b["s"]
    with np.load(store("data")) as f:
        i, j, k = np.where(f["16_active"] & a["16_valid"][:, None, None])

    def extract(x):
        return x[i, j, k]

    def frame(t):
        n = np.searchsorted(z["off"], t)
        assert z["off"][n] == z["hs"][n - 1] == t
        return z["x"][s, n], z["view"][s, n - 1], z["veil"][s, n - 1]

    prev, v0, _ = frame(0)
    mid, v8, _ = frame(8)
    x, v16, veil = frame(16)
    assert not extract(v16).any()

    def gap(y):
        return np.linalg.norm(y[i, j, :3] - y[i, k, :3], axis=1)

    r = np.exp(-gap(x) / 850)
    flash = {}
    with np.load(local("data")) as f:
        for t in (16, 24, 32):
            flash[t] = 1 - (f[str(t) + "_remain"] / 2).clip(0, 1)
    w = flash[16]
    killer = a["killer"][i]
    ally = (np.arange(10)[:, None] // 5 == np.arange(10)[None, :] // 5) & ~np.eye(10, dtype=bool)
    helpview = extract((ally.astype(float) @ (v16 * w[:, :, None])).clip(0, 1))
    static = np.column_stack(
        [
            np.ones(len(i)),
            r,
            r * r,
            extract(v0),
            extract(v8),
            extract(veil),
            helpview,
            w[i, j],
            w[i, k],
            j == killer,
            k == killer,
            j < 5,
            x[i, j, 5] / 100,
            x[i, k, 5] / 100,
        ]
    )
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    rot = rotate(a["live"])

    def activity(h, wrong=False):
        cols = []
        for name in ("step", "shot", "give"):
            e = count(name, h - 16, h) > 0
            for slot in (j, k):
                cols.append(e[i, rot[i, slot] if wrong else slot])
        return np.column_stack(cols)

    action = activity(16)

    def align(eye, target, heading):
        m = follow(eye, target, heading[:, :, 3:5])
        # m indexes all opponents, select the same pair before reducing.
        return np.column_stack([m[i, j, k] * w[i, j], m[i, k, j] * w[i, k]])

    now = align(x, x, x)
    old = align(x, x, prev)
    future = x.copy()
    future[:, :, :3] += x[:, :, :3] - prev[:, :, :3]
    drift = align(future, future, x)
    swap = x.copy()
    swap[:, :, 3:5] = x[np.arange(len(s))[:, None], rot, 3:5]
    fake = align(x, x, swap)
    speed = np.linalg.norm(x[:, :, :3] - prev[:, :, :3], axis=2) / 64
    closing = ((gap(prev) - gap(x)) / 64).clip(-2, 2)
    move = np.column_stack([speed[i, j], speed[i, k], closing, closing.clip(0), np.abs(gap(mid) - gap(x)) / 32])

    def orient(p):
        return np.c_[p, p[:, 0] * p[:, 1], p * r[:, None]]

    core = np.c_[static, move, orient(now)]
    extra = np.c_[now - old, now - align(x, prev, x), now - align(prev, x, x), drift, drift - now]
    X = dict(
        state=static,
        travel=np.c_[static, move],
        locked=np.c_[static, move, orient(old)],
        rotated=np.c_[static, move, orient(fake)],
        aim=core,
        motion=np.c_[core, extra],
        cues=np.c_[core, extra, action],
        wrong=np.c_[core, extra, activity(16, True)],
        stale=np.c_[core, extra, activity(0)],
    )
    opened = np.zeros(len(i), bool)
    cone = opened.copy()
    first = np.zeros(len(i), int)
    for t in (24, 32):
        y, view, _ = frame(t)
        valid = a[str(t) + "_valid"][i]
        clear = valid & extract(view)
        first[~opened & clear] = t
        opened |= clear
        cone |= clear & (extract(follow(y, y, y[:, :, 3:5])) > np.exp(-52 / 22)) & (flash[t][i, j] > 0.75)
    _, guns, _, _, _ = order(b)
    pair = a["y"][i, k] & (guns[i, 0] == j)
    target = np.column_stack([opened, cone, pair]).astype(float)
    print(len(i), target.sum(0))
    return X, target, dict(i=i, j=j, k=k, first=first, recent=extract(v0 | v8), veil=extract(veil), cue=action.any(1))


def ridge(x, y, i, tr, te):
    # Compress pair sufficient statistics by identical fold membership.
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
    penalty = np.eye(d) * 12
    penalty[0, 0] = 0

    def total(m):
        return (unique.T @ m.reshape(n, -1)).reshape(len(tr), *m.shape[1:])

    w = np.linalg.solve(total(matrix) + penalty, total(rhs))
    assert (te.sum(0) == 1).all() and not (tr & te).any()
    out = np.zeros_like(y)
    for fold, read in enumerate(te):
        use = read[i]
        out[use] = x[use] @ w[fold]
    return out.clip(0, 1)


def main():
    b, z, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    X, y, out = design(b, z, a)
    out["y"] = y
    for split in SPLITS:
        for name, x in X.items():
            assert np.isfinite(x).all()
            out[split + "_" + name] = ridge(x, y, out["i"], b[split + "_tr"], b[split + "_te"])
        print(split)
    np.savez(store("open"), **out)


if __name__ == "__main__":
    main()
