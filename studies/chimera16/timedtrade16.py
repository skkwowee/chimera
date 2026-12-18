"""Predict a first-kill time distribution for every ordered pair, then conditional trades."""

import numpy as np
import torch
from competition16 import degrees
from firstrike16 import fit
from history16 import OUT, development, folds, load_forecasts
from pathtrade16 import I, J, build, truth
from sklearn.linear_model import LogisticRegression


def bins(r, e):
    when = np.load(OUT / "outcomes-local.npz")["when"][r, J[e]]
    assert ((when > 0) & (when <= 320)).all()
    return np.searchsorted([64, 192], when)


def inputs(h):
    x = h[:, -1]
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    aim = degrees(x)
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -1]
    speed = np.linalg.norm(x[:, :, :2] - h[:, -2, :, :2], axis=-1) / 125
    path = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    z = [np.exp(-np.linalg.norm(x[:, I, :3] - x[:, J, :3], axis=-1) / 600)]
    for a, b in [(I, J), (J, I)]:
        z.extend(
            [
                seen[:, -1, a, b],
                seen[:, -2, a, b],
                np.exp(-aim[:, a, b] / 5),
                speed[:, a],
                shot[:, a] / 5,
                x[:, a, 5] / 100,
                x[:, a, 7] / 5000,
                path[:, a * 5 + b % 5, 0].mean((-1, -2), dtype="f"),
            ]
        )
    return np.dstack(z).astype("f")


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, ok, base, modes = build(h)
    r, e, y = truth(valid, ok)
    time = bins(r, e)
    z = inputs(h)
    mask = torch.as_tensor(ok.reshape(-1, 4), device="cuda")
    target = torch.as_tensor(y.reshape(-1, 5), device="cuda")
    idx = r * 50 + e
    for split in ("maps", "teams"):
        parts = list(folds(d, split == "maps"))
        prior = np.full((n, 3), np.nan)
        clock = np.full((n, 50, 3), np.nan)
        for _, _, tr, te in parts:
            use = np.isin(r, tr)
            prior[te] = np.bincount(time[use]) / use.sum()
            clf = LogisticRegression(C=0.5, max_iter=300).fit(z[r[use], e[use]], time[use])
            clock[te] = clf.predict_proba(z[te].reshape(-1, z.shape[2])).reshape(-1, 50, 3)
        np.testing.assert_allclose(clock.sum(2), 1)
        out = dict(clock=clock, prior=prior)
        for key in ("forward", "state", "rotate"):
            feat = base if key == "state" else np.concatenate([base, modes[key]], -1)
            x = torch.as_tensor(feat.reshape(-1, 4, feat.shape[-1]), device="cuda")
            p = np.full((n, 50, 3, 4), np.nan, dtype="f")
            for t in range(3):
                for _, _, tr, te in parts:
                    train = idx[np.isin(r, tr) & (time == t)]
                    test = (te[:, None] * 50 + np.arange(50)).ravel()
                    p[te, :, t] = fit(x, mask, target, train, test)[:, :4].reshape(-1, 50, 4)
                print(split, key, t, flush=True)
            assert np.isfinite(p).all() and p.transpose(0, 1, 3, 2)[~ok[:n]].max() < 1e-8
            out[key] = p
            del x
        np.savez(OUT / f"timedtrade-{split}-local.npz", **out)


if __name__ == "__main__":
    main()
