"""Learn who meets given a first gun kill, independent of no-contact pressure."""

import numpy as np
import torch
from crocoiteeuclasepivotfield16 import T, rotate
from crocoiteeuclasepivotnet16 import SPLITS, gpu, north, panel, store
from scipy.special import softmax


def solve(x, mask, y, tr):
    d = x.shape[2]
    reg = torch.eye(d, dtype=x.dtype, device=x.device) * 12
    w = gpu(np.zeros((len(tr), d, 1)))
    train = gpu(tr)[:, :, None]
    flat = x.flatten(0, 1)
    for _ in range(20):
        logits = (flat @ w).reshape(len(tr), len(x), 25)
        p = torch.softmax(logits.masked_fill(~mask, -torch.inf), 2)
        grad = flat.T @ ((p - y) * train).flatten(1).unsqueeze(2) + reg @ w
        weighted = x.float() * (p * train).float().unsqueeze(3)
        mu = weighted.sum(2)
        h = (flat.float().T @ weighted.flatten(1, 2) - mu.transpose(1, 2) @ mu).double() + reg
        step = torch.linalg.solve(h, grad)
        w -= step
        if step.abs().max().item() < 1e-6:
            break
    assert step.abs().max().item() < 1e-5
    return w[:, :, 0].cpu().numpy()


def options(f, n, carrier):
    live = n["live"]
    alt = rotate(live)

    def carrier_state(slot):
        v = carrier[:, None] == slot
        return np.stack([np.repeat(v[:, None], 2, 1), v[:, None] * f["path"][:, :, :, 0]], 3)

    carry = carrier_state(T)
    wrong = carrier_state(alt[:, T])
    core = np.concatenate([f["state"], f["range"]], 3)
    path = np.concatenate([core, f["path"]], 3)

    def cat(*args):
        return np.concatenate(args, 3)

    yield "stock", f["state"]
    yield "range", core
    yield "path", path
    yield "wrong", cat(core, f["wrong"])
    yield "carry", cat(path, carry)
    yield "fake", cat(path, wrong)
    yield "move", cat(path, carry, f["move"])
    yield "lane", cat(path, carry, f["move"], f["lane"], f["view"])
    yield "cue", cat(path, carry, f["action"])
    yield "swap", cat(path, carry, f["swap"])


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(store("field")) as a,
        np.load(store("event")) as e,
        np.load(north("net")) as net,
        np.load(north("nav")) as n,
        np.load(north("bomb")) as c,
    ):
        f = dict(a)
        mask = f["mask"]
        idx = np.flatnonzero(keep & (e["kill"] >= 0) & (mask.sum(1) > 1))
        y = gpu(e["kill"][idx, None] % 25 == np.arange(25))
        valid = gpu(mask[idx]).bool()
        out = {}
        for name, x in options(f, n, c["carrier"]):
            train = gpu(x[idx, site[idx] - 1])
            for split in SPLITS:
                k = split + "_"
                tr = b[k + "tr"][:, q[idx]]
                te = b[k + "te"][:, q].argmax(0)
                w = np.vstack([solve(train, valid, y, t) for t in np.array_split(tr, (len(tr) + 7) // 8)])
                s = np.einsum("isjd,id->isj", x, w[te])
                dest = net[k + "guard"][:, 2]
                p = softmax(np.where(mask[:, None], s, -1e6), 2)
                out[k + name] = np.einsum("isj,is->ij", p, np.c_[dest, 1 - dest]) * mask
            print(name)
        np.savez(store("choice"), **out)


if __name__ == "__main__":
    main()
