"""Forecast which two players meet given a first gun kill, ignoring who wins it."""

import numpy as np
import torch
from crocoiteeuclasehingeduel16 import SPLITS, G, R, T, V, data, gpu, labels, load, store
from crocoiteeuclasehingefield16 import lookup, rotate


def solve(x, mask, y, tr):
    k = x.shape[2]
    eye = torch.eye(k, dtype=x.dtype, device=x.device) * 8
    w = gpu(np.zeros((len(tr), k, 1)))
    m = gpu(tr)[:, :, None]
    flat = x.flatten(0, 1)
    for _ in range(35):
        p = torch.softmax((flat @ w).reshape(len(w), len(x), 25).masked_fill(~mask, -torch.inf), 2)
        grad = flat.T @ ((p - y) * m).flatten(1).unsqueeze(2) + eye @ w
        weighted = (p * m)[:, :, :, None] * x
        mean = weighted.sum(2)
        h = flat.T @ weighted.flatten(1, 2) - mean.transpose(1, 2) @ mean + eye
        step = torch.linalg.solve(h, grad)
        norm = step.abs().amax((1, 2), keepdim=True)
        w -= step / (norm / 0.6).clamp_min(1)
        if norm.max().item() < 1e-6:
            break
    assert norm.max().item() < 1e-5
    return w.cpu().numpy()[:, :, 0]


def blocks(b, z, f):
    a, h, age = lookup(b, z)
    x = z["x"][a, h].astype(float)
    o = z["x"][a, np.searchsorted(z["off"], z["off"][h] - 8)].astype(float)
    pos = x[:, :, :3].copy()
    pos[:, :, 2] += 64 - 18 * x[:, :, 11]
    dz = pos[:, V] - pos[:, G]
    dist = np.linalg.norm(dz, axis=2).clip(1)
    near = np.exp(-dist / 850)
    alive = f["mask"].reshape(len(a), 10, 5).any(2)

    def sight(u, wrong=False):
        yaw, pitch = np.deg2rad(u[:, :, 3:5]).transpose(2, 0, 1)
        axis = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
        if wrong:
            axis = axis[np.arange(len(a))[:, None], rotate(alive)]
        return np.arccos(np.clip((axis[:, G] * dz).sum(2) / dist, -1, 1))

    aim = sight(x)
    old = sight(o)

    def pool(v):
        return np.dstack([v[:, T] + v[:, R], np.abs(v[:, T] - v[:, R])])

    raw = np.dstack([f["state"][:, :, [4, 5, 6, 7]], f["action"][:, :, :8], f["edge"][:, :, :2]])
    base = np.dstack([pool(raw), f["geometry"][:, T, :7], f["motion"][:, T], f["sense"][:, T, 12:]])
    yield "base", base
    scale = np.exp(-age[:, None, None] / 96)
    for tag, v in (("wrong", sight(x, True)), ("old", old), ("aim", aim)):
        extra = pool(np.dstack([near, np.exp(-v * 3), np.exp(-v * 10), np.exp(-v * 25), np.exp(-v * 7) * near]) * scale)
        yield tag, np.dstack([base, extra])
    turn = np.exp(-aim * 7) - np.exp(-old * 7)
    motion = pool(np.dstack([turn, turn.clip(0), turn * f["action"][:, :, 5]]) * scale)
    yield "turn", np.dstack([base, extra, motion])


def main():
    b, z, _, _ = load()
    f = data()
    r, j, _ = labels(f)
    mask = f["mask"][:, T]
    y = gpu(np.eye(25)[j])
    out = {}
    for name, x in blocks(b, z, f):
        a = gpu(x[r])
        valid = gpu(mask[r]).bool()
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            w = np.vstack([solve(a, valid, y, t) for t in np.array_split(tr, (len(tr) + 4) // 5)])
            logits = np.einsum("ijk,ik->ij", x, w[b[split + "_te"].argmax(0)])
            q = np.exp(logits) * mask
            out[split + "_" + name] = q / q.sum(1, keepdims=True).clip(1e-20)
        print(name)
    np.savez(store("match"), **out)


if __name__ == "__main__":
    main()
