"""Train direct and factored second-event probabilities. Calibrate on inner held-out series."""

import numpy as np
import torch
from crocoiteeuclaseembersequence16 import load_data
from crocoiteeuclaseglintrate16 import SPLITS, data, gpu, load, store
from scipy.special import expit, logit


def pooled(f, s, flags):
    mask = f["mask"][:, :, None]

    def agg(x):
        q = x * mask
        p = q.reshape(len(x), 10, 5, -1).max(2)
        a = np.sort(p, axis=1)
        return np.c_[a[:, -1], a[:, -2], p.sum(1)]

    action = f["action"]
    state = f["state"][:, :, [2, 3, 4, 5, 11, 12]]
    n = f["mask"].reshape(len(s), 2, 25).sum(2)
    base = np.c_[s, n, agg(state)]
    active = np.c_[base, flags, agg(action), agg(f["edge"][:, :, :2])]
    sight = np.c_[
        active,
        agg(f["geometry"][:, :, :6]),
        agg(f["motion"][:, :, :3]),
        agg(f["sense"][:, :, [0, 2, 8, 10, 12]]),
        agg(f["aimhelp"]),
    ]
    return base, active, sight


def fit(x, y, tr, state):
    # Predict every row for each training mask. Caller selects only disjoint predictions.
    x = gpu(np.c_[np.ones(len(x)), x])
    y = gpu(y)
    scores = []
    for start in range(0, len(tr), 8):
        m = gpu(tr[start : start + 8])
        n = m.sum(1, keepdim=True)
        scale = (m @ x.square() / n - (m @ x / n).square()).clamp_min(0.0025)
        scale[:, 0] = 0
        scale[:, 1 : state + 1] *= 40
        scale[:, state + 1 :] *= 300
        w = torch.zeros_like(scale)
        for _ in range(25):
            p = torch.sigmoid(w @ x.T)
            grad = ((p - y) * m) @ x + scale * w
            h = x.T @ ((p * (1 - p) * m)[:, :, None] * x) + torch.diag_embed(scale)
            step = torch.linalg.solve(h, grad[:, :, None])[:, :, 0]
            w -= step
            if step.abs().max().item() < 1e-6:
                break
        assert step.abs().max().item() < 1e-5
        scores.append(torch.sigmoid(w @ x.T).cpu().numpy())
    return np.vstack(scores)


def calibrate(x, y, q):
    w = np.zeros(x.shape[1])
    reg = np.diag([0.1] + [12.0] * (len(w) - 1))
    for _ in range(25):
        p = expit(x @ w)
        h = x.T @ ((p * (1 - p))[:, None] * x) + reg
        step = np.linalg.solve(h, x.T @ (p - y) + reg @ w)
        w -= step
        if abs(step).max() < 1e-7:
            break
    assert abs(step).max() < 1e-6
    return expit(q @ w)


def main():
    b, z, d, _ = load()
    f = data()
    _, designs = load_data()
    s, flags = designs["flags"]
    base, active, sight = pooled(f, s, flags)
    keep = f["keep"]
    first, second = f["times"].T < 193
    series = np.unique(d.iloc[z["r"][b["s"]]]["series"], return_inverse=True)[1]
    block = np.random.default_rng(1642).permutation(series.max() + 1)[series] % 3
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"] & keep
        te = b[split + "_te"]
        assert not (tr & te).any()
        keys = split + "_"
        for name, x in (("base", base), ("active", active)):
            out[keys + name] = (fit(x, second, tr, s.shape[1]) * te).sum(0)
        train = np.vstack([tr] + [tr & (block != k) for k in range(3)])
        vals = []
        for target, at in ((second, keep), (first, keep), (second, first)):
            a = fit(sight, target, train & at, s.shape[1]).reshape(4, len(tr), -1)
            vals.append(a)
        direct, hit, conditional = vals
        product = hit * conditional
        for name, v in (("direct", direct), ("hit", hit), ("conditional", conditional), ("product", product)):
            out[keys + name] = (v[0] * te).sum(0)
        pred = np.zeros(len(s))
        for i, (u, v) in enumerate(zip(tr, te, strict=True)):
            ix = np.where(u)[0]
            inner = block[ix] + 1
            assert not train[inner * len(tr) + i, ix].any()

            def design(h, i=i, direct=direct, product=product):
                a, c = [logit(t[:, i].clip(1e-7, 1 - 1e-7)) for t in (direct, product)]
                return np.column_stack([np.ones(len(h[1])), a[h], c[h]])

            pred[v] = calibrate(design((inner, ix)), second[u], design((0, np.flatnonzero(v))))
        out[keys + "nested"] = pred
        print(split)
    np.savez(store("count"), **out)


if __name__ == "__main__":
    main()
