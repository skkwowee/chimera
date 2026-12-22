"""Bustamite. Which forecast horizon translates to a round advantage?

Use the Field architecture and folds with cumulative death targets
at one, two, five and ten seconds. Same pre-query inputs as Field.
Use separate binary heads as a reference and conditional hazards
with exposure ending on death. Retain early round ends as absorbing
states. No information after query enters forecasts. Development only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import BATCH, ROOT, STEPS, F, Field, development, g, prepare, tensor, torch

FILE = ROOT / "bustamitetime-cumulative-local.npz"
TIMES = np.array([64, 128, 320, 640])


def fit(x, y, w, tr, te, seed, hazard):
    torch.manual_seed(seed)
    net = Field(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p, q = net(x[ix])
        loss = F.binary_cross_entropy_with_logits(q, w[ix], reduction="sum")
        target = y[ix]
        weight = None
        if hazard:
            weight = F.pad(1 - target[..., :3], (1, 0), value=1.0)
        loss = loss + 0.25 * F.binary_cross_entropy_with_logits(p, target, weight=weight, reduction="sum")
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
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(80, 1):
            p, q = net(x[h])
            risk = p.sigmoid()
            if hazard:
                a, b, c, d = (1 - risk).unbind(-1)
                risk = 1 - torch.stack((a, a * b, a * b * c, a * b * c * d), -1)
            out.append(torch.cat([risk.flatten(2), q.sigmoid()[..., None]], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    label = (z["die"][:, :, None] <= TIMES) & z["live"][:, :, None]
    np.testing.assert_array_equal(label[:, :, 0], z["labels"][:, :, 3])
    y = tensor(label.astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    w = tensor((z["win"] == (z["u"] < 5)).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any()
        for name in ("hazard", "flat", "current"):
            x = inputs["current" if name == "current" else "stride"]
            p = np.mean([fit(x, y, w, tr, te, seed, name != "flat") for seed in (761, 762)], 0)
            p[:, -1] = np.where(z["u"] < 5, p[:, -1], 1 - p[:, -1])
            assert np.isfinite(p).all()
            if name != "flat":
                assert (np.diff(p[:, :40].reshape(-1, 10, 4), axis=2) >= -1e-6).all()
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), ((p[:, -1] - z["win"]) ** 2).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
