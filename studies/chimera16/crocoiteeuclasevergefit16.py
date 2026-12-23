"""Fit context-dependent revisions using only fold-local features and cross-fitted risks."""

import numpy as np
from crocoiteeuclasevergenet16 import SPLITS, load, local, path, store
from scipy.special import expit


def train(x, y, off, tr, penalty):
    u = x[tr]
    w = np.zeros(u.shape[1])
    reg = np.eye(len(w)) * penalty
    for _ in range(18):
        p = expit(off[tr] + u @ w)
        step = np.linalg.solve(u.T @ (u * (p * (1 - p))[:, None]) + reg, u.T @ (p - y[tr]) + reg @ w)
        w -= step
        if abs(step).max() < 1e-7:
            break
    assert abs(step).max() < 1e-5
    return w


def profile(v):
    total = v.sum(1)
    share = v[:, 1] / total.clip(1e-10)
    signed = v[:, 1] - v[:, 0]
    return total, share, signed


def changes(a, h):
    base = a["0_base"]
    end = a[str(h) + "_base"]

    def team(x):
        return x[:, :5].sum(1) - x[:, 5:].sum(1)

    hp = team(end[:, :, 3:5] - base[:, :, 3:5])
    damage = (end[:, :, 3] < base[:, :, 3]).any(1)
    active = a[str(h) + "_shot"].any(1)
    sight = end[:, :, 14].max(1)
    return hp, np.c_[damage, active, sight]


def main():
    b, _, _, _ = load()
    y = b["win"]
    out = {}
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("net")) as f, np.load(store("gate")) as g, np.load(local("flash")) as bank:
        for split in SPLITS:
            for h in (16, 32):
                k = f"{split}_{h}_"
                hp, activity = changes(a, h)
                keep = g[k + "keep"]
                old = bank["0_dosemotion"].astype(float)
                new = bank[str(h) + "_dosemotion"].astype(float)
                change = (new - old) * a["live"][:, :, None]
                direct = change[:, :5].sum(1) - change[:, 5:].sum(1)
                for tag in ("dosemotion", "response"):
                    x = f[k + "0_" + tag].astype(float)
                    z = f[k + str(h) + "_" + tag].astype(float)
                    for fold, (tr, te) in enumerate(zip(b[split + "_tr"], b[split + "_te"], strict=True)):
                        tr = tr & keep
                        off = b[split + "_offset"][fold]
                        m, p, s = profile(x[fold])
                        n, q, t = profile(z[fold])
                        d = m * (q - p) * 2
                        mass = (n - m) * (2 * q - 1)
                        u = np.c_[np.ones(len(m)), off, s, s * m, m]
                        shapes = dict(
                            side=d[:, None],
                            combined=np.c_[d, mass],
                            actual=(t - s)[:, None],
                            fresh=(n * (q - p) * 2)[:, None],
                            linear=np.c_[d, d * (m - 0.5) * 2],
                            nonlinear=np.c_[d, d * (m - 0.5) * 2, d * (n - m), d[:, None] * activity],
                            direct=direct[:, 9:],
                            health=np.zeros((len(m), 0)),
                        )
                        for name, extra in shapes.items():
                            v = np.c_[hp, extra]
                            features = np.c_[u, v]
                            for penalty in (2, 20) if name in ("nonlinear", "combined", "side", "direct") else (10,):
                                w = train(features, y, off, tr, penalty)
                                delta = v[te] @ w[u.shape[1] :]
                                key = k + tag + "_" + name + str(penalty)
                                if key not in out:
                                    out[key] = np.zeros(len(m))
                                out[key][te] = delta
                    print(k, tag)
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(store("fit"), **out)


if __name__ == "__main__":
    main()
