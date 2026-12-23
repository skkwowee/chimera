"""Outer-fold multinomial teacher with a no-event reference; return fold parameters."""

import numpy as np
from crocoiteeuclasepearlnet16 import SPLITS, torch
from crocoiteeuclasequilldata16 import CLOCKS, load, path


def features(a, h, name):
    k = str(h) + "_"
    x = a[k + "base"]
    if name == "base":
        return x
    x = np.dstack([x, a[k + "move"]])
    if name == "move":
        return x
    x = np.dstack([x, a[k + ("sham" if name == "sham" else "help")]])
    if name in ("help", "sham"):
        return x
    if name == "change":
        return np.dstack([x, a[k + "cue"], a[k + "base"][:, :, [3, 9, 12, 14]] - a["0_base"][:, :, [3, 9, 12, 14]]])
    return np.dstack([x, a[k + name]])


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float64)


def predict(x, mask, w):
    a = (x.flatten(0, 1) @ w).reshape(len(w), len(x), 10).exp() * mask
    return a / (1 + a.sum(2, keepdim=True))


def solve(x, live, y, tr, penalty=8):
    m = x.shape[2]
    ridge = torch.eye(m, device=x.device, dtype=x.dtype) * penalty
    ridge[0, 0] = 0
    w = gpu(np.zeros((len(tr), m, 1)))
    w[:, 0] = -3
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


def batches(b, split):
    tr = b[split + "_tr"]
    te = b[split + "_te"]
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    for start in range(0, len(tr), 8):
        yield tr[start : start + 8], te[start : start + 8]


def pack(out, p, te):
    rows, cols = np.where(te)
    out[cols] = p[rows, cols].cpu().numpy()


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(a["y"])
    out = {}
    for h in CLOCKS:
        valid = a[str(h) + "_valid"] & a["ok"]
        for name in (
            ("base", "cue") if h in (8, 24) else ("base", "move", "help", "sham", "cue", "prior", "wrong", "change")
        ):
            if not h and name == "change":
                continue
            x = gpu(features(a, h, name))
            for split in SPLITS:
                key = split + "_" + str(h) + "_" + name
                dest = np.zeros_like(a["y"], float)
                coef = []
                for tr, te in batches(b, split):
                    w = solve(x, live, y, tr & valid)
                    pack(dest, predict(x, live, w), te)
                    coef.append(w.cpu().numpy())
                dest[~valid] = 0
                out[key] = dest
                out[key + "_beta"] = np.concatenate(coef)
            print(h, name, torch.cuda.max_memory_allocated())
    np.savez(path("net"), **out)


if __name__ == "__main__":
    main()
