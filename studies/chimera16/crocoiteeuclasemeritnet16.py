"""Separate shot and damage incidence from conditional target choice for quiet actors."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import SPLITS, fit, gpu
from crocoiteeuclasemeritquiet16 import load, store
from scipy.special import expit, softmax


def choice(x, y, m, tr):
    w = gpu(np.zeros((len(tr), x.shape[2], 1)))
    x, y, m, tr = gpu(x), gpu(y), gpu(m).bool(), gpu(tr)
    flat = x.flatten(0, 1)
    eye = torch.eye(x.shape[2], device=x.device, dtype=x.dtype) * 10
    for _ in range(30):
        logits = (flat @ w).reshape(len(w), len(x), 10).masked_fill(~m, -torch.inf)
        p = torch.softmax(logits, 2)
        grad = flat.T @ ((p - y) * tr[:, :, None]).flatten(1).unsqueeze(2) + eye @ w
        a = (p * tr[:, :, None])[:, :, :, None] * x
        avg = a.sum(2)
        h = flat.T @ a.flatten(1, 2) - avg.transpose(1, 2) @ avg + eye
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 0.8).clamp_min(1)
        if norm.max().item() < 1e-5:
            break
    assert norm.max().item() < 0.001
    return w.cpu().numpy()[:, :, 0]


def designs(v):
    e = v["enemy"]
    a = v["aim"]
    pool = np.concatenate([e, a[:, :, :3]], 2)
    yield "range", pool
    yield "axis", np.concatenate([pool, a[:, :, 3:5]], 2)
    for name in ("wrong", "lag", "aim"):
        q = v[name]
        yield name, np.concatenate([e, q], 2)
    yield "link", np.concatenate([e, a, a[:, :, 5, None] * e[:, :, 4:]], 2)


def main():
    b, _, _, _ = load()
    with np.load(store("quiet")) as f:
        v = dict(f)
    row = v["q"][v["i"]]
    m = v["mask"]
    y = v["order"]
    select = (y.sum(1) == 1) & (m.sum(1) > 1)
    out = {}
    for name, x in designs(v):
        a = np.c_[v["base"], (x * m[:, :, None]).max(1)]
        for split in SPLITS:
            tr = b[split + "_tr"][:, row]
            te = b[split + "_te"][:, row].argmax(0)
            key = split + "_" + name
            w = np.vstack(
                [
                    choice(x[select], y[select], m[select], u[:, select])
                    for u in np.array_split(tr, (len(tr) + 11) // 12)
                ]
            )
            logits = np.einsum("ijk,ik->ij", x, w[te])
            out[key + "_target"] = softmax(np.where(m, logits, -np.inf), axis=1)
            for tag, target in (("shot", v["shot"] <= 8), ("hit", v["time"] <= 32), ("long", v["time"] <= 64)):
                if tag == "long" and name not in ("range", "aim", "wrong"):
                    continue
                w = fit(a, target, tr, 65)[te]
                out[key + "_" + tag] = expit(w[:, 0] + (w[:, 1:] * a).sum(1))
        print(name)
    np.savez(store("net"), **out)


if __name__ == "__main__":
    main()
