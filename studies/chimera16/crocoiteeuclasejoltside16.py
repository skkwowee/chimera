"""Learn first casualty side by combining ordered-pair and side likelihoods."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import OUT, SPLITS, G, V, data, gpu, load
from crocoiteeuclaseinletchoice16 import store as inlet


def store(k):
    return OUT / ("crocoiteeuclasejolt" + k + "-local.npz")


def fields(f, h):
    sign = np.broadcast_to((G < 5) * 2 - 1, f["mask"].shape)
    base = np.dstack([sign, f["state"][:, :, [2, 3, 4, 5, 6, 7, 11, 12, 13, 14]]])
    action = np.dstack([base, f["action"], f["edge"][:, :, :4]])
    yield "base", base
    yield "action", action
    scale = h["decay"]
    a = h["focus"]
    view = h["view"]
    valid = h["clarity"] * view
    rev = 5 * G + V % 5
    q = (
        np.dstack([h["near"], a, h["change"], view, h["smoke"], valid * a, h["ready"] * a, a * h["near"]])
        * scale[:, :, None]
    )
    geo = np.dstack([q, q[:, rev, 1:]])
    yield "wrong", np.dstack([base, f["wrong"], f["edge"][:, :, :4], geo])
    yield "context", np.dstack([action, geo])
    cue = h["cue"]
    response = np.dstack([cue * h["change"][:, :, None], cue * a[:, :, None]]) * scale[:, :, None]
    yield "response", np.dstack([action, geo, response, response[:, rev]])


def solve(x, mask, y, tr, alpha):
    k = x.shape[2]
    eye = torch.eye(k, dtype=x.dtype, device=x.device) * 8
    w = gpu(np.zeros((len(tr), k, 1)))
    m = gpu(tr)[:, :, None]
    flat = x.flatten(0, 1)
    side = y.reshape(len(y), 2, 25).sum(2).repeat_interleave(25, dim=1).bool()
    for _ in range(32):
        logits = (flat @ w).reshape(len(w), len(x), 50).masked_fill(~mask, -torch.inf)
        p = torch.softmax(logits, 2)
        target = y if not alpha else (1 - alpha) * y + alpha * torch.softmax(logits.masked_fill(~side, -torch.inf), 2)
        grad = flat.T @ ((p - target) * m).flatten(1).unsqueeze(2) + eye @ w
        weighted = (p * m).float()[:, :, :, None] * x.float()
        mean = weighted.sum(2)
        h = (flat.float().T @ weighted.flatten(1, 2) - mean.transpose(1, 2) @ mean).double() + eye
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 0.6).clamp_min(1)
        if norm.max().item() < 1e-5:
            break
    assert norm.max().item() < 0.001
    return w.cpu().numpy()[:, :, 0]


def train(b, f, x, alpha=0):
    r = np.flatnonzero(f["y"].any(1) & f["keep"])
    mask = gpu(f["mask"][r]).bool()
    y = gpu(f["y"][r])
    a = gpu(x[r])
    for split in SPLITS:
        tr = b[split + "_tr"][:, r]
        w = np.vstack([solve(a, mask, y, t, alpha) for t in np.array_split(tr, (len(tr) + 5) // 6)])
        logits = np.einsum("ijk,ik->ij", x, w[b[split + "_te"].argmax(0)])
        q = np.exp(logits) * f["mask"]
        yield split, q / q.sum(1, keepdims=True).clip(1e-20)


def main():
    b, _, _, _ = load()
    f = data()
    with np.load(inlet("field")) as h:
        h = dict(h)
    out = {}
    for name, x in fields(f, h):
        for alpha in (0, 0.5) if name in ("action", "context", "response") else (0,):
            for split, p in train(b, f, x, alpha):
                out[split + "_" + name + ("Side" if alpha else "")] = p
            print(name, alpha)
    np.savez(store("side"), **out)


if __name__ == "__main__":
    main()
