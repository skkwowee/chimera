"""Wollastonite. Who dies first, and who else falls within a second?

Bustamite development misses. Predict no death or one earliest victim
within 64 ticks. Break simultaneous deaths by lowest slot. Then assign
death probabilities to the nine others, conditional on that first
victim. These remaining deaths are conditionally independent. Marginal
fits the death indicators directly and also learns the first victim.
Shared fits subsequent deaths without the identity of the first victim.
Chain links both sides using the particular pair representation for a
first victim and opposing candidate. Relay first sends mean messages
between duels sharing a participant. All outcomes are labels only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import BATCH, ROOT, STEPS, F, development, g, prepare, tensor, torch

FILE = ROOT / "wollastonitenet-sequence-local.npz"


def labels(z):
    dead = z["labels"][:, :, 3]
    tick = np.where(dead, z["die"], 999)
    first = np.where(dead.any(1), 1 + tick.argmin(1), 0)
    return first, dead


class Chain(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 10)
        self.msg = layer(48, 32)
        self.eye = tensor(np.eye(10, dtype=bool))

    def forward(self, x):
        n, t = x.shape[:2]
        valid = x[..., 0] > 0
        h = F.silu(x.flatten(1, 2) @ self.enc)
        v = h @ self.mix
        if self.mode == "relay":
            a = h.view(n, t, 5, 5, 48)
            msg = (a.sum(2, keepdim=True) + a.sum(3, keepdim=True) - 2 * a) / 6
            v = v + (msg.flatten(1, 3) @ self.msg) * valid[..., None].flatten(1, 2)
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 10)
        risk = raw[..., :8].masked_fill(~valid.view(n, t, 5, 5, 1), -90)
        p = torch.cat([risk[..., :4].logsumexp(3), risk[..., 4:].logsumexp(2)], 2) - 4
        first = F.pad(p[..., 0], (1, 0))
        other = p[..., 1].unsqueeze(2).expand(-1, -1, 10, -1)
        if self.mode in ("chain", "relay"):
            pair = torch.cat([F.pad(raw[..., 8], (5, 0)), F.pad(raw[..., 9].transpose(2, 3), (0, 5))], 2)
            other = other + pair
        return first, other, p[..., 2:]


def fit(x, y, first, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Chain(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h = net(x[ix])
        target = first[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        idx = (target - 1).clamp_min(0)
        pred = q.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        weight = None if mode == "marginal" else ((target > 0)[..., None] & ~net.eye[idx]).float()
        loss = loss + F.binary_cross_entropy_with_logits(pred, y[ix][..., 3], weight=weight, reduction="sum")
        loss = loss + 0.4 * F.binary_cross_entropy_with_logits(h, y[ix][..., :2], reduction="sum")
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
        for h in ix.split(64, 1):
            f, q, _ = net(x[h])
            v = q.sigmoid()
            v = v.masked_fill(net.eye, 1) if mode != "marginal" else v[:, :, :1]
            out.append(torch.cat([f.softmax(-1), v.flatten(2)], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    y = tensor(z["labels"].astype("f"))
    first, dead = labels(z)
    save = {k: z[k] for k in ("r", "t", "u")}
    print(len(first), np.bincount(dead.sum(1)), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any()
        for name in ("marginal", "shared", "chain", "relay", "current"):
            if split != "strict" and name == "shared":
                continue
            mode = "chain" if name == "current" else name
            x = inputs["current" if name == "current" else "stride"]
            p = np.mean([fit(x, y, tensor(first), tr, te, seed, mode) for seed in (761, 762)], 0)
            assert np.isfinite(p).all()
            np.testing.assert_allclose(p[:, :11].sum(1), 1, atol=1e-6)
            save[split + "_" + name] = p
            print(
                split,
                name,
                round(time.monotonic() - start, 2),
                ((p[:, :11] - np.eye(11)[first]) ** 2).sum(1).mean(),
                flush=True,
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
