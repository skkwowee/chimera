"""Linarite. Who trades, and does that trader fall in the next two seconds?
Read only through a missed shot. Integrate over all prospective opening
pairs and eligible respondents. Train the final death head on actual
living respondents only. Use the 128 ticks after the reply through
round end. Compare risk from the remaining rivals to risk from all,
the slain rival only, and a rotated teammate. Direct skips the opening
pair for reply and death scoring. Null and tie rules as in Roselite.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from roselitechain16 import BATCH, ROOT, STEPS, F, development, g, prepare, rotate, support, targets, tensor, torch

FILE = ROOT / "linaritenet-life-local.npz"


def labels(z):
    a, b, t, w, lead, end, dead = targets(z)
    dt = z["die"][np.arange(len(w)), w] - end
    assert (dt[t] > 0).all()
    return a, b, t, w, lead, end, dead, t & (dt <= 128)


class Exchange(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * 1.35 / a**0.5)

        self.enc = layer(d, 48)
        self.mix = layer(48, 32)
        self.head = layer(32, 14)
        self.eye = tensor(np.eye(5, dtype=bool))[None, None, None, :, None, :]

    def forward(self, x, rot):
        n, t = x.shape[:2]
        live = x[..., 0].view(n, t, 5, 5) > 0
        valid = torch.stack([live, live.transpose(2, 3)], 2)
        v = F.silu(x.flatten(1, 2) @ self.enc) @ self.mix
        raw = (F.dropout(F.silu(v), 0.12, self.training) @ self.head).view(n, t, 5, 5, 14)
        r = torch.stack([raw[..., :7], raw[..., 7:].transpose(2, 3)], 2)
        first = F.pad((r[..., 0] - 4).masked_fill(~valid, -90).flatten(2), (1, 0))
        aux = r[..., 3:6].masked_fill(~valid[..., None], -90).logsumexp(4).flatten(2, 3) - 4
        score = r[..., 1]
        hazard = r[..., 6].masked_fill(~valid, -90)
        if self.mode == "direct":
            q = score.masked_fill(~valid, -90).logsumexp(4).flatten(2)
            return first, F.pad(q - 6, (1, 0)), aux, hazard.logsumexp(4).flatten(2) - 3
        q = score.transpose(3, 4).unsqueeze(3) + r[..., 2, None]
        q = (q - 3).masked_fill(self.eye | ~valid.transpose(3, 4).unsqueeze(3), -90)
        # Rows index prospective killer, columns index responder.
        if self.mode == "only":
            death = hazard.transpose(3, 4)
        elif self.mode == "all":
            death = hazard.logsumexp(4).unsqueeze(3).expand_as(hazard)
        else:
            mask = self.eye.view(5, 5)
            death = hazard.unsqueeze(3).masked_fill(mask[:, None, :], -90).logsumexp(-1)
            if self.mode == "wrong":
                death = death.gather(4, rot.unsqueeze(3).expand_as(death))
        return first, F.pad(q, (1, 0)), aux, death - 3


def train(x, y, a, b, dead, rot, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Exchange(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        f, q, h, life = net(x[ix], rot[ix])
        target = a[ix]
        loss = -f.log_softmax(-1).gather(-1, target[..., None]).sum()
        reply = b[ix]
        if mode == "direct":
            risk = -q.log_softmax(-1).gather(-1, reply[..., None]).sum()
        else:
            idx = (target - 1).clamp_min(0)
            pred = q.flatten(2, 4).gather(2, idx[..., None, None].expand(-1, -1, 1, 6)).squeeze(2)
            slot = torch.where(reply > 0, 1 + (reply - 1) % 5, 0)
            err = -pred.log_softmax(-1).gather(-1, slot[..., None]).squeeze(-1)
            risk = (err * (target > 0)).sum()
        if mode == "direct":
            predlife = life.gather(-1, (reply - 1).clamp_min(0)[..., None]).squeeze(-1)
        else:
            which = (idx // 25) * 25 + (idx % 5) * 5 + (reply - 1).clamp_min(0) % 5
            predlife = life.flatten(2).gather(-1, which[..., None]).squeeze(-1)
        loss = loss + F.binary_cross_entropy_with_logits(
            predlife, dead[ix], weight=(reply > 0).float(), reduction="sum"
        )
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
            f, q, _, life = net(x[j], rot[j])
            p = f.softmax(-1)
            if mode == "direct":
                r = q.softmax(-1)[..., 1:]
                joint = r * life.sigmoid()
            else:
                w = p[..., 1:].view(*p.shape[:2], 2, 5, 5, 1)
                paths = w * q.softmax(-1)[..., 1:]
                r = paths.sum((3, 4)).flatten(2)
                joint = (paths * life.sigmoid().unsqueeze(3)).sum((3, 4)).flatten(2)
            out.append(torch.cat([r, joint], 2))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, *_, dead, fall = labels(z)
    y = tensor(np.concatenate([z["labels"][:, :, :2], dead[:, :, None]], 2).astype("f"))
    rot = tensor((rotate(z["live"]) % 5).reshape(-1, 2, 5))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("direct", "remaining", "wrong", "all", "only"):
            if split != "strict" and name in ("only", "wrong"):
                continue
            p = np.mean(
                [
                    train(x, y, tensor(a), tensor(b), tensor(fall.astype("f")), rot, tr, te, seed, name)
                    for seed in (761, 762)
                ],
                0,
            )
            assert np.isfinite(p).all() and (p[:, :10].sum(1) < 1.00001).all()
            assert p[:, :10][~z["live"]].max() < 1e-6
            assert (p[:, 10:] <= p[:, :10] + 1e-6).all()
            save[split + "_" + name] = p
            print(
                split, name, round(time.monotonic() - start, 2), ((p[:, :10].sum(1) - (b > 0)) ** 2).mean(), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
