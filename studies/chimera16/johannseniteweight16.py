"""Johannsenite. How much tactical loss should the win head carry?

Use the same network and training draws as Net. Scale gradients entering
the shared representation from rival labels relative to round prediction.
Report a fixed blend averaging the direct and auxiliary win heads as well.
Support0 removes the auxiliary task while keeping the extra teammate cues.
Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from johannsenitenet16 import BATCH, ROOT, STEPS, F, Net, data, development, g, tensor, torch
from johannsenitenet16 import FILE as ORIGINAL

FILE = ROOT / "johannseniteweight-win-local.npz"


def fit(data, y, w, tr, te, weight, seed):
    torch.manual_seed(seed)
    net = Net(len(tr), data["real"].shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.18, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p, q = net(data["real"][h])
        target = y[h]
        ll = p.gather(-1, target[..., None]).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(q, w[h], reduction="sum") - ll.sum() * weight
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        size = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(t), size) for t in te]))
        valid = tensor(np.arange(size)[None] < te.sum(1)[:, None])
        result = {}
        for key, x in data.items():
            out = []
            for h in ix.split(256, 1):
                p, q = net(x[h])
                out.append(torch.cat([p.exp().flatten(2), q.sigmoid()[..., None]], 2))
            result[key] = torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    x, z = data(d)
    with np.load(ORIGINAL) as f:
        for k in ("r", "t", "u", "y", "win"):
            np.testing.assert_array_equal(z[k], f[k])
    y = tensor(z["y"])
    w = tensor(z["win"].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for label, key, weight in (
            ("light", "real", 0.05),
            ("medium", "real", 0.25),
            ("support0", "support", 0.0),
            ("support05", "support", 0.05),
            ("support25", "support", 0.25),
        ):
            features = dict(real=tensor(x[key]))
            pred = np.mean([fit(features, y, w, tr, te, weight, seed)["real"] for seed in (461, 462)], axis=0)
            save[split + "_" + label] = pred
            print(split, label, round(time.monotonic() - start, 1), ((pred[:, -1] - z["win"]) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
