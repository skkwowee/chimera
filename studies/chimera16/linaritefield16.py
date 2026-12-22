"""Linarite. What happens to the other players after a trade?

Two-second opening pairs as in Roselite. Explicitly integrate reply
and non-reply branches, with the killer certainly dead on reply.
Compare common follow-up risk, a different risk on reply, and a
reply risk excluding the slain killer from the victim team's threats.
The original victim is always dead. Conditional independence within
each branch is an approximation. A trade does not have to precede the
other deaths, so this is an outcome factorization only.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from roselitechain16 import BATCH, ROOT, STEPS, F, development, g, prepare, support, targets, tensor, torch

FILE = ROOT / "linaritefield-death-local.npz"


class Roster(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 20)
        self.eye = tensor(np.eye(5, dtype=bool))
        v = np.arange(50) // 5
        k = (1 - v // 5) * 5 + np.arange(50) % 5
        self.victim = tensor(np.arange(10) == v[:, None])
        self.killer = tensor(np.arange(10) == k[:, None])

    def forward(self, x):
        n, t = x.shape[:2]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 20)
        r = torch.stack([raw[..., :10], raw[..., 10:].transpose(2, 3)], 2)
        first = F.pad((r[..., 0] - 4).masked_fill(~valid, -90).flatten(2), (1, 0))
        aux = r[..., 1:4].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        ans = r[..., 7].transpose(3, 4).unsqueeze(3) + r[..., 8, None] - 3
        ans = ans.masked_fill(self.eye[:, None, :] | ~valid.transpose(3, 4).unsqueeze(3), -90)
        reply = F.pad(ans.flatten(2, 4), (1, 0))
        same = r[..., 5].transpose(3, 4).unsqueeze(3).expand_as(ans)
        other = r[..., 4].unsqueeze(4).expand_as(ans)
        if self.mode == "shared":
            same = torch.zeros_like(same)
        else:
            other = other + r[..., 6, None] * self.eye
        tside = torch.cat([same[:, :, 0], other[:, :, 0]], -1)
        cside = torch.cat([other[:, :, 1], same[:, :, 1]], -1)
        risk = aux[..., 2].unsqueeze(2) + torch.cat([tside.flatten(2, 3), cside.flatten(2, 3)], 2)
        if self.mode == "split":
            conditional = risk
        else:
            hazard = r[..., 9].masked_fill(~valid, -90)
            # At each possible opening killer, pool remaining threats
            # to each surviving member of the victim's side.
            same = hazard.unsqueeze(3).expand(-1, -1, -1, 5, -1, -1)
            if self.mode == "exclude":
                same = same.masked_fill(self.eye[:, None, :], -90)
            same = same.logsumexp(-1).unsqueeze(3).expand_as(ans) - 4
            rival = hazard.flip(2).logsumexp(4)[:, :, :, None, None, :].expand_as(ans) - 4
            tside = torch.cat([same[:, :, 0], rival[:, :, 0]], -1)
            cside = torch.cat([rival[:, :, 1], same[:, :, 1]], -1)
            conditional = torch.cat([tside.flatten(2, 3), cside.flatten(2, 3)], 2)
        return first, reply, risk, aux[..., :2], conditional

    def summarize(self, x):
        f, q, h, _, later = self(x)
        f = f.softmax(-1)
        w = f[..., 1:]
        traded = q.softmax(-1)[..., 1:].sum(-1)
        total = (w * traded).sum(-1, keepdim=True)
        w = torch.cat([w * (1 - traded), w * traded], 2)
        death = torch.cat(
            [h.sigmoid().masked_fill(self.victim, 1), later.sigmoid().masked_fill(self.victim | self.killer, 1)], 2
        )
        rates = (w[..., None] * death).sum(2)
        both = (w * (1 - (1 - death[..., :5]).prod(-1)) * (1 - (1 - death[..., 5:]).prod(-1))).sum(2)
        # T-side advantage equals CT deaths minus T deaths.
        probs = torch.cat([1 - death[..., :5], death[..., 5:]], -1)
        mass = torch.ones_like(probs[..., :1])
        for p in probs.split(1, -1):
            mass = F.pad(mass * (1 - p), (0, 1)) + F.pad(mass * p, (1, 0))
        margin = (mass * w[..., None]).sum(2)
        margin[..., 5] += f[..., 0]
        return torch.cat([rates, margin, both[..., None], total], 2)


def train(x, y, a, b, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Roster(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h, aux, later = net(x[ix])
        target = a[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        idx = (target - 1).clamp_min(0)
        pred = q.gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
        reply = b[ix]
        slot = torch.where(reply > 0, 1 + (reply - 1) % 5, 0)
        err = -pred.log_softmax(-1).gather(-1, slot[..., None]).squeeze(-1)
        loss = loss + (err * (target > 0)).sum()
        logits = h.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        mask = (target > 0)[..., None] & ~net.victim[idx]
        answer = reply > 0
        extra = later.gather(2, idx[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
        logits = torch.where(answer[..., None], extra, logits)
        mask = mask & ~(answer[..., None] & net.killer[idx])
        loss = loss + F.binary_cross_entropy_with_logits(logits, y[ix][..., 2], weight=mask.float(), reduction="sum")
        loss = loss + 0.4 * F.binary_cross_entropy_with_logits(aux, y[ix][..., :2], reduction="sum")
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
            out.append(net.summarize(x[j]))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, *_, dead = targets(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("split", "branch", "exclude"):
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, name) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, 10:21].sum(1), 1, atol=2e-6)
            assert p[:, :10][~z["live"]].max() < 1e-6
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 21:].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
