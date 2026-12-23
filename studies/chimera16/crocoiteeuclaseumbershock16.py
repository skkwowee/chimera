"""Learn expected changes before observing the refresh. Reprice deviations from those changes."""

import numpy as np
import torch
from crocoiteeuclasereednet16 import rotate
from crocoiteeuclasetalcnet16 import cache
from crocoiteeuclaseumbernet16 import SPLITS, batches, dest, gpu, load, local, path, solve


def expectation(x, target, train, live):
    # Shared regression for a living player's feature change, trained inside each fold.
    use = train[:, :, None] * live
    cross = x.flatten(0, 1).T @ (x * use[:, :, :, None]).flatten(1, 2)
    xy = x.flatten(0, 1).T @ (target * use[:, :, :, None]).flatten(1, 2)
    beta = torch.linalg.solve(cross + torch.eye(x.shape[2], device=x.device) * 20, xy)
    return (x.flatten(0, 1) @ beta).reshape(len(train), len(live), 10, -1)


def side(x):
    return x[:, :, :5].sum(2) - x[:, :, 5:].sum(2)


def price(x, offset, train, y, penalty):
    w = x.new_zeros(len(x), x.shape[2], 1)
    eye = torch.eye(x.shape[2], device=x.device, dtype=x.dtype)
    for _ in range(12):
        p = torch.sigmoid(offset + (x @ w).squeeze(-1))
        gradient = x.transpose(1, 2) @ ((p - y) * train).unsqueeze(2) + penalty * w
        hessian = x.transpose(1, 2) @ (x * (p * (1 - p) * train).unsqueeze(2))
        step = torch.linalg.solve(hessian + penalty * eye, gradient)
        w -= step
        if step.abs().max().item() < 1e-7:
            break
    assert step.abs().max().item() < 1e-5
    return (x @ w).squeeze(-1)


def main():
    b, _, _, _ = load()
    with np.load(path("data")) as f:
        a = dict(f)
    live = gpu(a["live"])
    y = gpu(b["win"])
    rot = torch.as_tensor(rotate(a["live"]), device="cuda")
    out = {}
    with np.load(local("flash")) as f, np.load(cache("graph")) as graph:
        start = f["0_dosemotion"].astype(float)
        context = gpu(np.dstack([f["0_response"], graph["0_real"], graph["0_history"], graph["0_speed"]]))
        base = gpu(start)
        for h in (16, 32):
            keep = a["ok"] & a[str(h) + "_valid"]
            now = gpu(f[str(h) + "_dosemotion"])
            delta = (now - base) * live[:, :, None]
            for split in SPLITS:
                ix = 0
                key = f"{split}_{h}_"

                def save(tag, v, rows, cols, key=key):
                    name = key + tag
                    if name not in out:
                        out[name] = np.zeros((len(live), *v.shape[2:]))
                    out[name][cols] = v.cpu().numpy()[rows, cols]

                for tr, te in batches(b, split):
                    rows, cols = np.where(te)
                    train = gpu(tr & keep)
                    off = gpu(b[split + "_offset"][ix : ix + len(tr)])
                    ix += len(tr)
                    exp = expectation(context, delta, train, live) * live[:, :, None]
                    basic = expectation(base, delta, train, live) * live[:, :, None]
                    wrong = torch.gather(exp, 2, rot[None, :, :, None].expand_as(exp))
                    w = solve(now, live, gpu(a["y"]), tr & keep)
                    for name, expected in dict(
                        raw=torch.zeros_like(exp), expected=exp, wrong=wrong, basic=basic
                    ).items():
                        residual = delta - expected
                        logit = (residual.flatten(1, 2) @ w).reshape(len(tr), len(live), 10)
                        save(name + "_logit", logit, rows, cols)
                        if name == "wrong":
                            continue
                        v = side(residual)
                        for tag, x in dict(
                            full=v,
                            hp=v[:, :, [3, 4]],
                            pose=v[:, :, 9:],
                            body=v[:, :, 9:20],
                            aim=v[:, :, 12:16],
                            turn=v[:, :, 20:],
                        ).items():
                            save(name + "_" + tag, price(x, off, train, y, 10), rows, cols)
                        save(name + "_ridge", price(v, off, train, y, 100), rows, cols)
                        save(name + "_mse", residual.square().sum(2) / live.sum(1).clip(min=1)[:, None], rows, cols)
                print(h, split, torch.cuda.max_memory_allocated())
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez(dest("shock"), **out)


if __name__ == "__main__":
    main()
