"""Roselite. Predict the opening kill and the reply as linked actions.

Two seconds from an eligible development miss. First death uses slot
order on ties. A non-opposing or already dead killer falls in the null
branch. Train reply identity only for living candidates other than
the victim. Two posthumous replies count against forecasts at scoring.
At inference sum over all 50 possible opening pairs, never the realized
kill. Direct predicts reply identity without conditioning on the opener.
Pooled supervises reply occurrence only. Wrong permutes the prospective
killer's column among living rivals in the response model only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from crocidolitevalue16 import rotate
from seranditeaudit16 import replies
from seranditecover16 import support
from seranditenet16 import ROOT, development, g, outcomes, prepare, tensor, torch
from wollastonitenet16 import BATCH, STEPS, F

FILE = ROOT / "roselitechain-pair-local.npz"


def targets(z):
    first, dead = outcomes(z, 128)
    v, k, a, lead, end, trade = replies(z, first)
    r = np.arange(len(v))
    ok = (first > 0) & (k >= 0) & (k // 5 != v // 5) & z["live"][r, k]
    assert not (trade & ~ok).any()
    valid = trade & z["live"][r, a]
    opener = np.where(ok, 1 + 5 * v + k % 5, 0)
    reply = np.where(valid, a + 1, 0)
    return opener, reply, trade, a, lead, end, dead


class Exchange(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 12)
        self.eye = tensor(np.eye(5, dtype=bool))[None, None, None, :, None, :]

    def forward(self, x, rot):
        n, t = x.shape[:2]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 12)
        r = torch.stack([raw[..., :6], raw[..., 6:].transpose(2, 3)], 2)
        first = F.pad((r[..., 0] - 4).masked_fill(~valid, -90).flatten(2), (1, 0))
        aux = r[..., 3:].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        score = r[..., 1]
        if self.mode == "wrong":
            score = score.gather(4, rot.unsqueeze(3).expand_as(score))
        if self.mode == "direct":
            q = score.masked_fill(~valid, -90).logsumexp(4).flatten(2)
            return first, F.pad(q - 6, (1, 0)), aux
        # Same team as victim, targeting the killer. Mask the victim.
        q = score.transpose(3, 4).unsqueeze(3)
        if self.mode != "isolated":
            q = q + r[..., 2, None]
        q = (q - 3).masked_fill(self.eye | ~valid.transpose(3, 4).unsqueeze(3), -90)
        return first, F.pad(q, (1, 0)), aux


def train(x, y, a, b, rot, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Exchange(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h = net(x[ix], rot[ix])
        target = a[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        reply = b[ix]
        if mode == "direct":
            risk = -q.log_softmax(-1).gather(-1, reply[..., None]).sum()
        else:
            idx = (target - 1).clamp_min(0)
            pred = q.flatten(2, 4).gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
            if mode == "pooled":
                err = F.binary_cross_entropy_with_logits(
                    pred[..., 1:].logsumexp(-1), (reply > 0).float(), reduction="none"
                )
            else:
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
            f, q, _ = net(x[j], rot[j])
            p = f.softmax(-1)
            if mode == "direct":
                r = q.softmax(-1)[..., 1:]
            else:
                w = p[..., 1:].view(*p.shape[:2], 2, 5, 5, 1)
                r = (w * q.softmax(-1)[..., 1:]).sum((3, 4)).flatten(2)
            out.append(torch.cat([p, r], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    rot = tensor((rotate(z["live"]) % 5).reshape(-1, 2, 5)[:, ::-1].copy())
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("direct", "chain", "wrong", "pooled", "isolated"):
            if split != "strict" and name in ("isolated", "pooled"):
                continue
            p = np.mean([train(x, y, tensor(a), tensor(b), rot, tr, te, seed, name) for seed in (761, 762)], 0)
            assert np.isfinite(p).all() and (p[:, 51:].sum(1) < 1.00001).all()
            assert p[:, 51:][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(
                split, name, round(time.monotonic() - start, 2), ((p[:, 51:].sum(1) - (b > 0)) ** 2).mean(), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
