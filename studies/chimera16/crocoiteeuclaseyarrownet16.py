"""Check cue source and timing. Newton curvature in float32, score and gradient in float64."""

import numpy as np
import torch
from crocoiteeuclasexylemnet16 import OUT, SPLITS, batches, gpu, load, pack, path
from crocoiteeuclasexylemnet16 import store as prev


def predict(x, mask, w):
    z = (x.flatten(0, 1) @ w).reshape(len(w), len(x), x.shape[1])
    a = z.exp() * mask
    return a / (1 + a.sum(2, keepdim=True))


def solve(x, live, y, tr, penalty=8):
    m = x.shape[2]
    ridge = torch.eye(m, device=x.device, dtype=x.dtype) * penalty
    w = gpu(np.zeros((len(tr), m, 1)))
    ridge[0, 0] = 0
    w[:, 0] = -5
    train = gpu(tr)[:, :, None]
    narrow = x.float()
    for _ in range(35):
        p = predict(x, live, w)
        grad = x.flatten(0, 1).T @ ((p - y) * train).flatten(1).unsqueeze(2) + ridge @ w
        weighted = narrow * (p * train).float().unsqueeze(3)
        mean = weighted.sum(2)
        h = (narrow.flatten(0, 1).T @ weighted.flatten(1, 2)).double() + ridge - (mean.transpose(1, 2) @ mean).double()
        del weighted
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 1.25).clamp_min(1)
        if norm.max().item() < 1e-7:
            break
    assert norm.max().item() < 1e-6
    return w


from crocoiteeuclasexylempair16 import features


def fit(b, f, x, keep):
    out = {}
    live = gpu(f["mask"])
    train = x[keep]
    m = live[keep]
    y = gpu(f["y"][keep])
    for split in SPLITS:
        p = np.zeros_like(f["y"], float)
        for tr, te in batches(b, split):
            for ix in range(0, len(tr), 4):
                part = tr[ix : ix + 4]
                w = solve(train, m, y, part[:, keep])
                pack(p, predict(x, live, w), te[ix : ix + 4])
        assert (p.sum(1) < 1).all() and np.isfinite(p).all()
        assert not p[~f["mask"]].any()
        out[split] = p
    return out


def store(key):
    return OUT / ("crocoiteeuclaseyarrow" + key + "-local.npz")


def blocks(data):
    core = features(data, 32, "help")
    cue = data["32_cue"]
    for name, extra in dict(
        cue=cue,
        shuffle=data["32_shuffle"],
        stale=data["32_stale"],
        step=cue[:, :, :4],
        shot=cue[:, :, 4:8],
        damage=cue[:, :, 8:],
        nostep=cue[:, :, 4:],
        flags=cue[:, :, [0, 1, 4, 5, 8, 9, 12, 13]],
    ).items():
        yield name, np.dstack([core, extra])


def run(factory, name):
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        keep = f["32_valid"] & f["ok"]
    with np.load(prev("data")) as f:
        cache = dict(f)
    out = {}
    for tag, raw in factory(cache):
        x = gpu(np.dstack([np.ones_like(raw[:, :, :1]), raw]))
        for split, p in fit(b, cache, x, keep).items():
            if tag == "cue":
                with np.load(prev("race")) as ref:
                    np.testing.assert_allclose(p, ref[split + "_32_cue"], atol=1e-7)
            out[split + "_" + tag] = p
        print(tag, torch.cuda.max_memory_allocated())
    np.savez(store(name), **out)


if __name__ == "__main__":
    run(blocks, "net")
