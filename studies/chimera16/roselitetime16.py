"""Roselite. Do early and late opening kills need different reply heads?
Predict 100 opening pair and time combinations plus null. Score by
integrating both time branches. Swap reply heads at inference for a
timing control. Use equal width and paired seeds across cut points.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from roselitechain16 import BATCH, ROOT, STEPS, F, development, g, prepare, support, targets, tensor, torch

FILE = ROOT / "roselitetime-phase-local.npz"


class Exchange(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 18)
        self.eye = tensor(np.eye(5, dtype=bool))[None, None, None, :, None, :]

    def forward(self, x):
        n, t = x.shape[:2]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 18)
        r = torch.stack([raw[..., :9], raw[..., 9:].transpose(2, 3)], 2)
        first = F.pad((r[..., :2] - 4).masked_fill(~valid[..., None], -90).movedim(-1, 2).flatten(2), (1, 0))
        aux = r[..., 6:].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        score = r[..., 2:4].movedim(-1, 2)
        q = score.transpose(4, 5).unsqueeze(4) + r[..., 4:6].movedim(-1, 2).unsqueeze(-1)
        if self.mode == "shared":
            q = q.mean(2, keepdim=True).expand_as(q)
        q = (q - 3).masked_fill(self.eye | ~valid.transpose(3, 4).unsqueeze(3).unsqueeze(2), -90)
        return first, F.pad(q, (1, 0)), aux


def train(x, y, a, b, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Exchange(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h = net(x[ix])
        target = a[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        reply = b[ix]
        idx = (target - 1).clamp_min(0)
        pred = q.flatten(2, 5).gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        slot = torch.where(reply > 0, 1 + (reply - 1) % 5, 0)
        err = -pred.log_softmax(-1).gather(-1, slot[..., None]).squeeze(-1)
        risk = (err * (target > 0)).sum()
        loss = loss + risk + 0.4 * F.binary_cross_entropy_with_logits(h, y[ix], reduction="sum")
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for u, v in zip(avg, net.parameters(), strict=True):
                    u.add_(v)
    net.eval()
    with torch.no_grad():
        for u, v in zip(avg, net.parameters(), strict=True):
            v.copy_(u / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for j in ix.split(64, 1):
            f, q, _ = net(x[j])
            w = f.softmax(-1)[..., 1:].view(*f.shape[:2], 2, 2, 5, 5, 1)
            prob = q.softmax(-1)[..., 1:]
            out.append(torch.cat([(w * u).sum((2, 4, 5)).flatten(2) for u in (prob, prob.flip(2))], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, _, _, lead, _, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for cut in (16, 32, 64, 0):
            if split != "strict" and cut not in (32, 0):
                continue
            mode = "shared" if cut == 0 else str(cut)
            target = tensor(a + 50 * ((a > 0) & (lead > (cut or 32))))
            p = np.mean([train(x, y, target, tensor(b), tr, te, seed, mode) for seed in (761, 762)], 0)
            assert np.isfinite(p).all() and (p[:, :10].sum(1) < 1.00001).all()
            if cut == 0:
                np.testing.assert_allclose(p[:, :10], p[:, 10:], atol=1e-6)
            save[split + "_" + mode] = p
            print(
                split, mode, round(time.monotonic() - start, 2), ((p[:, :10].sum(1) - (b > 0)) ** 2).mean(), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
