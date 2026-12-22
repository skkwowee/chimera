"""Arfvedsonite. Compare shot clocks using every live training actor.

Same current features as Riebeckite time with full-fold rather than
subsampled fits. Evaluate an additional nonlinear basis at the
eight-tick forecast boundary and its interactions with recent fire.
The timer is empirical and cannot establish mechanical eligibility.
Train all splits in independent CUDA batches with double precision
Newton steps. No regularization on intercept. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
import torch
from riebeckitetime16 import CACHE, bank, columns, context, development, groups, gun, loadkit, local, read

FILE = CACHE / "arfvedsonitelogit-fire-local.npz"


def fit(x, y, tr, te):
    def gpu(a):
        return torch.as_tensor(a, device="cuda", dtype=torch.float64)

    out = np.zeros(len(x))
    x, y = gpu(x), gpu(y)[None, :, None]
    d = x.size(1) + 1
    pen = torch.eye(d, dtype=x.dtype, device=x.device) * 10
    pen[0, 0] = 0
    assert (te.sum(0) == 1).all() and not (te & tr).any()
    for start in range(0, len(tr), 5):
        w = gpu(tr[start : start + 5])
        test = te[start : start + 5]
        frac = w / w.sum(1, keepdim=True)
        u = frac @ x
        sd = (frac @ x.square() - u.square()).clamp_min(0.04**2).sqrt()
        a = ((x[None] - u[:, None]) / sd[:, None]).clamp_(-4, 4)
        a = torch.nn.functional.pad(a, (1, 0), value=1)
        b = a.new_zeros((len(w), d, 1))
        t = a.transpose(1, 2)
        w = w[..., None]
        for step in range(14):
            q = (a @ b).sigmoid()
            grad = t @ (w * (q - y)) + pen @ b
            if step >= 7 and grad.abs().max().item() < 1e-5:
                break
            h = t @ (a * (w * q * (1 - q))) + pen
            b -= torch.linalg.solve(h, grad)
        else:
            raise ValueError(grad.abs().max().item())
        out[np.where(test)[1]] = q[:, :, 0].cpu().numpy()[test]
    return out


def main():
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    m = z["dt"] == 16
    fr = d.iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m], frame=fr)
    y = (gun(z, m) < 999).astype(float)
    slots = local(z)[m]
    valid = z["state"][m][np.arange(len(fr))[:, None], slots, 5] > 0
    kit = loadkit(z)
    i, j = np.where(valid)
    shared = context(z, bank(z), m)[i, j]
    extra = {k: columns(z, kit, k)[m][i, slots[i, j]] for k in ("kit", "timing", "family", "stale", "peer", "drop")}
    now = kit[0][m, 1][i, slots[i, j]]
    delay = np.maximum(now[:, 3] * 0.5 - now[:, 0] * 64, (now[:, 4] - now[:, 0]) * 64).clip(0, 128)
    recent = (64 * (now[:, 0] - now[:, 6])).clip(0, 256)
    ready = (delay[:, None] <= np.array([0, 4, 6, 7, 8, 9, 10, 12, 16])) * extra["kit"][:, 8, None]
    extra["edge"] = np.c_[extra["kit"], ready, ready * (recent[:, None] <= 8), ready * (recent[:, None] <= 16)]
    extra["base"] = shared[:, :0]
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    for s, (tr, te) in groups(d, here):
        for key, v in extra.items():
            if s != "strict" and key not in ("kit", "edge", "base"):
                continue
            q = np.zeros_like(y)
            q[i, j] = fit(np.c_[shared, v], y[i, j], tr[:, i], te[:, i])
            assert np.isfinite(q).all()
            print(s, key, len(tr), len(i), ((q - y) ** 2).sum(1).mean(), round(time.monotonic() - start, 2), flush=True)
            save[s + "_" + key] = q
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
