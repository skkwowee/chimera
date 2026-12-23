"""Outer-held-out continuation value from inner held-series decisions."""

import numpy as np
from crocoiteeuclasereednet16 import rotate
from crocoiteeuclaseumbernet16 import SPLITS, dest, load, local, path

CUTS = (0.15, 0.20, 0.25, 0.30)


def continuation(r, t, s, a, p, q, slot, m, cut):
    n = len(r)
    # First later crossing in the same round, excluding simultaneous decisions.
    ok = np.r_[a["16_valid"], a["32_valid"]]
    tick = np.r_[t + 16, t + 32]
    rows = np.tile(np.arange(n), 2)
    v = np.r_[p, q]
    order = np.flatnonzero(ok & (v >= cut))
    order = order[np.lexsort((s[rows[order]], -v[order], tick[order], r[rows[order]]))]
    rr = r[rows[order]]
    base = r.astype(np.int64) * 10**7
    idx = np.searchsorted(np.r_[base[rows[order]] + tick[order], 10**18], base + t + 16, side="right")
    valid = (idx < len(order)) & (np.r_[rr, -1][idx] == r)
    j = np.r_[order, 0][idx]
    out = (v[j] - cut) * valid
    same = a["32_valid"]
    direct = (q - cut).clip(0) * same
    actual = (a["y"][np.arange(n), slot] & (a["lag"] >= 32 + m)).astype(float)
    realized = (actual - cut) * (q >= cut) * same
    return np.c_[direct, realized, out, same]


def features(x, p, w, live):
    i = np.arange(len(p))
    person = x[i, w]
    pool = (x * live[:, :, None]).max(1)
    return np.c_[p, p * p, np.maximum(p - 0.2, 0), person, p[:, None] * person, pool, live.sum(1) / 10]


def fit(x, y, tr, te):
    train = x[tr]
    mu = train.mean(0)
    scale = train.std(0).clip(0.05)
    u = (train - mu) / scale
    avg = y[tr].mean(0)
    beta = np.linalg.solve(u.T @ u + np.eye(u.shape[1]) * 250, u.T @ (y[tr] - avg))
    return avg + (x[te] - mu) / scale @ beta


def main():
    b, z, _, _ = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    with np.load(path("data")) as f:
        a = dict(f)
    out = {}
    rot = rotate(a["live"])
    i = np.arange(len(s))
    assert not (a["32_valid"] & ~a["16_valid"]).any()
    with np.load(dest("net")) as f, np.load(local("flash")) as bank:
        for split in SPLITS:
            for tag in ("dosemotion", "response"):
                k = split + "_16_32_" + tag + "_"
                x = bank["16_" + tag].astype(float)
                start = f[k + "test"]
                ps = f[k + "p"]
                ws = f[k + "w"]
                data = {}
                for m in (16, 32):
                    j = f"{split}_32_{m}_{tag}_"
                    data[m] = (f[j + "p"], f[j + "w"])
                pred = {key: np.zeros((len(s), 2, len(CUTS), 4)) for key in ("full", "score", "wrong")}
                for fold, (tr, te) in enumerate(zip(b[split + "_tr"], b[split + "_te"], strict=True)):
                    assert not np.intersect1d(r[tr], r[te]).size
                    p = ps[fold].astype(float)
                    w = ws[fold].copy()
                    assert not p[te].any()
                    y = np.hstack(
                        [
                            continuation(r, t, s, a, p, q[fold], slot[fold], m, cut)
                            for m, (q, slot) in data.items()
                            for cut in CUTS
                        ]
                    )
                    # Test inputs use only the current frame and its forecast.
                    p[te] = start[te].max(1)
                    w[te] = start[te].argmax(1)
                    tr = tr & a["16_valid"]
                    v = features(x, p, w, a["live"])
                    wrong = features(x, p, rot[i, w], a["live"])
                    for key, state in dict(full=v, score=v[:, :3], wrong=wrong).items():
                        pred[key][te] = fit(state, y, tr, te).reshape(-1, 2, len(CUTS), 4)
                for key, y in pred.items():
                    assert np.isfinite(y).all()
                    out[k + key] = y
                print(split, tag)
    np.savez(dest("value"), **out)


if __name__ == "__main__":
    main()
