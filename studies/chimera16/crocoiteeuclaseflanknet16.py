"""Joint return-gun-death model with an explicit no-reply class.
Batched exact Newton updates for ridge multinomial logistic regression."""

import numpy as np
from crocoiteeuclaseflankdata16 import FILE as DATA
from crocoiteeuclaseflankdata16 import ROOT, development, sample
from crocoitefeednet16 import g, torch

FILE = ROOT / "crocoiteeuclaseflanknet-local.npz"


def fit(x, live, y, tr, te, penalty=3, independent=False, *, iterations=15, limit=2):
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    assert not y[~live].any() and (y.sum(1) <= 1).all()

    def gpu(x):
        return torch.as_tensor(x, device="cuda", dtype=torch.float64)

    x = gpu(x)
    lab = gpu(y)
    mask = gpu(live)
    m = x.shape[-1]
    ridge = torch.eye(m, dtype=x.dtype, device=x.device) * penalty
    ridge[0, 0] = 0
    out = np.zeros_like(y, dtype=float)
    for ids in np.array_split(np.arange(len(tr)), 1 + (len(tr) - 1) // 10):
        train = gpu(tr[ids])[:, :, None]
        w = gpu(np.zeros((len(ids), m, 1)))
        w[:, 0] = -3

        def predict(w=w, ids=ids):
            eta = (x.flatten(0, 1) @ w).reshape(len(ids), len(x), -1)
            if independent:
                return eta.sigmoid() * mask
            a = eta.exp() * mask
            return a / (1 + a.sum(2, keepdim=True))

        for _ in range(iterations):
            p = predict()
            grad = x.flatten(0, 1).T @ ((p - lab) * train).flatten(1).unsqueeze(2) + ridge @ w
            scale = p * (1 - p) if independent else p
            weighted = x * (scale * train).unsqueeze(3)
            h = x.flatten(0, 1).T @ weighted.flatten(1, 2) + ridge
            if not independent:
                mean = weighted.sum(2)
                h = h - mean.transpose(1, 2) @ mean
            step = torch.linalg.solve(h, grad)
            norm = step.abs().amax((1, 2), keepdim=True)
            w -= step / (norm / limit).clamp_min(1)
            if norm.max().item() < 1e-7:
                break
        assert norm.max().item() < 1e-6
        out[te[ids].any(0)] = predict().cpu().numpy()[te[ids]][np.argsort(np.where(te[ids])[1])]
    assert np.isfinite(out).all()
    return out


def features(b):
    live = b["live"]
    dist, aim, view, _, _ = b["now"].transpose(2, 0, 1)
    old, prior, _, _, _ = b["prev"].transpose(2, 0, 1)
    back, earlier = b["old"][:, :, :2].transpose(2, 0, 1)
    near = np.stack(
        [np.ones_like(dist), np.broadcast_to(live.sum(1, keepdims=True) / 5, live.shape), np.log1p(dist / 300)], 2
    )
    full = np.dstack([near, np.log1p(aim / 10), view])

    def change(x, y):
        return np.stack([x / 30, y / 20], 2).clip(-2, 2)

    motion = change(old - dist, prior - aim)
    direct = change(b["own"] - dist, b["bearing"] - aim)
    drift = change(old - b["own"], prior - b["bearing"])
    stale = change(back - old, earlier - prior)

    def wrong(x):
        return np.take_along_axis(x, b["order"][:, :, None], axis=1)

    return dict(
        near=near,
        full=full,
        move=np.dstack([full, motion]),
        independent=np.dstack([full, motion]),
        turn=np.dstack([full, motion[:, :, 1]]),
        close=np.dstack([full, motion[:, :, 0]]),
        own=np.dstack([full, direct]),
        drift=np.dstack([full, drift]),
        split=np.dstack([full, direct, drift]),
        yaw=np.dstack([full, direct[:, :, 1]]),
        walk=np.dstack([full, direct[:, :, 0]]),
        stale=np.dstack([full, stale]),
        wrong=np.dstack([full, wrong(motion)]),
        history=np.dstack([full, motion, stale]),
    )


def experiment(make, file):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(DATA) as f:
        b = dict(f)
    s = b["s"]
    out = {}
    modes = make(b)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, x in modes.items():
            out[split + "_" + name] = fit(x, b["live"], b["y"], tr[:, s], te[:, s], independent=name == "independent")
            print(split, name, flush=True)
    np.savez(file, **out)


if __name__ == "__main__":
    experiment(features, FILE)
