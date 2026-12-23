"""Conditional choice of the next victim or shooter among live slots given a gun death."""

import numpy as np
import torch
from crocoiteeuclaseopalinerace16 import OUT, order
from crocoiteeuclasewakeduel16 import SPLITS, batches, features, gpu, load, local, pack, path
from crocoiteeuclasewakeduel16 import store as wake


def store(key):
    return OUT / ("crocoiteeuclasexylem" + key + "-local.npz")


def predict(x, mask, w):
    z = (x.flatten(0, 1) @ w).reshape(len(w), len(x), 10)
    return torch.softmax(z.masked_fill(mask == 0, -torch.inf), 2)


def solve(x, live, y, tr, penalty=8):
    m = x.shape[2]
    ridge = torch.eye(m, device=x.device, dtype=x.dtype) * penalty
    w = gpu(np.zeros((len(tr), m, 1)))
    train = gpu(tr)[:, :, None]
    for _ in range(30):
        p = predict(x, live, w)
        grad = x.flatten(0, 1).T @ ((p - y) * train).flatten(1).unsqueeze(2) + ridge @ w
        weighted = x * (p * train).unsqueeze(3)
        mean = weighted.sum(2)
        h = x.flatten(0, 1).T @ weighted.flatten(1, 2) + ridge - mean.transpose(1, 2) @ mean
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 1.25).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w


def targets(b, a):
    _, guns, _, _, _ = order(b)
    hit = a["y"].any(1)
    marks = (np.arange(10) == guns[:, 0, None]) & hit[:, None]
    assert not marks[~a["live"]].any()
    return dict(victim=a["y"], shooter=marks)


def fit(out, b, x, live, y, keep, tag):
    for split in SPLITS:
        p = np.zeros_like(b["alive"], float)
        for tr, te in batches(b, split):
            w = solve(x, live, y, tr & keep)
            pack(p, predict(x, live, w), te)
        np.testing.assert_allclose(p.sum(1), 1)
        assert not p[~b["alive"]].any()
        out[split + "_" + tag] = p
    print(tag)


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    keep = a["32_valid"] & a["ok"] & a["y"].any(1)
    print(keep.sum())
    out = {}
    with np.load(local("flash")) as f, np.load(wake("data")) as data, np.load(wake("link")) as link:
        g = {**data, **link}
        for tick in (0, 32):
            for name in ("base", "combo", "crossfire"):
                x = gpu(f[str(tick) + "_dosemotion"] if name == "base" else features(f, g, tick, name))
                for role, y in targets(b, a).items():
                    fit(out, b, x, live, gpu(y), keep, f"{tick}_{name}_{role}")
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
