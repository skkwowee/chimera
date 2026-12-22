"""Serandite. When does the first casualty arrive?

Two-second chain with two competing time windows. Train the first
victim and window together, followed by all remaining deaths. Compare
a shared continuation head with separate early and late heads. Keep
the first victim's pair interaction for both. All forecasts start at
the original miss and are marginalized over future branches.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from seranditenet16 import ROOT, development, equipment, g, outcomes, prepare, tensor, torch
from wollastonitenet16 import BATCH, STEPS, F

FILE = ROOT / "seranditephase-clock-local.npz"


class Phase(torch.nn.Module):
    def __init__(self, n, d, shared):
        super().__init__()
        self.shared = shared

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 16)
        self.eye = tensor(np.eye(10, dtype=bool))

    def forward(self, x):
        n, t = x.shape[:2]
        valid = x[..., 0] > 0
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 16)
        risk = raw[..., :12].masked_fill(~valid.view(n, t, 5, 5, 1), -90)
        p = torch.cat([risk[..., :6].logsumexp(3), risk[..., 6:].logsumexp(2)], 2) - 4
        first = F.pad(p[..., :2].transpose(2, 3).flatten(2), (1, 0))
        other = p[..., 2:4].transpose(2, 3).unsqueeze(3)
        pair = torch.cat(
            [F.pad(raw[..., 12:14], (0, 0, 5, 0)), F.pad(raw[..., 14:].transpose(2, 3), (0, 0, 0, 5))], 2
        ).permute(0, 1, 4, 2, 3)
        follow = other + pair
        if self.shared:
            follow = follow.mean(2, keepdim=True).expand_as(follow)
        return first, follow.flatten(2, 3), p[..., 4:]


def train(x, y, first, tr, te, seed, shared):
    torch.manual_seed(seed)
    net = Phase(len(tr), x.shape[-1], shared)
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
        weight = ((target > 0)[..., None] & ~net.eye[idx % 10]).float()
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
            v = q.sigmoid().masked_fill(net.eye.repeat(2, 1), 1)
            out.append(torch.cat([f.softmax(-1), v.flatten(2)], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = equipment(inputs, z)("ready")
    save = {k: z[k] for k in ("r", "t", "u")}
    first, dead = outcomes(z, 128)
    target = z["labels"].astype("f")
    target[:, :, 3] = dead
    y = tensor(target)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for cut in (16, 32, 64):
            early = outcomes(z, cut)[0]
            label = tensor(first + 10 * ((first > 0) & (early == 0)))
            for shared in (True, False):
                if shared and cut != 32:
                    continue
                name = "shared" if shared else str(cut)
                p = np.mean([train(x, y, label, tr, te, seed, shared) for seed in (761, 762)], 0)
                assert np.isfinite(p).all()
                np.testing.assert_allclose(p[:, :21].sum(1), 1, atol=1e-6)
                save[split + "_" + name] = p
                print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
