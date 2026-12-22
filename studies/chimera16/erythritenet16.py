"""Erythrite. Forecast the joint counts of both sides' casualties.
Reproduce Linarite's two-second pair model. Each branch carries its
own two Poisson binomial laws. Average their outer products, including
the no-event branch. Compare resulting margins to the archived ones.
No realized casualties enter held inputs.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from linaritefield16 import (
    BATCH,
    ROOT,
    STEPS,
    F,
    development,
    g,
    prepare,
    support,
    targets,
    tensor,
    torch,
)
from linaritefield16 import FILE as REF
from linaritefield16 import Roster as Original

FILE = ROOT / "erythritenet-counts-local.npz"


def law(deaths):
    mass = torch.ones_like(deaths[..., :1])
    for p in deaths.split(1, -1):
        mass = F.pad(mass * (1 - p), (0, 1)) + F.pad(mass * p, (1, 0))
    return mass


class Roster(Original):
    def summarize(self, x):
        f, q, h, _, later = self(x)
        f = f.softmax(-1)
        w = f[..., 1:]
        traded = q.softmax(-1)[..., 1:].sum(-1)
        w = torch.cat([w * (1 - traded), w * traded], 2)
        death = torch.cat(
            [h.sigmoid().masked_fill(self.victim, 1), later.sigmoid().masked_fill(self.victim | self.killer, 1)], 2
        )
        t, c = law(death[..., :5]), law(death[..., 5:])
        joint = (t * w[..., None]).transpose(-2, -1) @ c
        joint[..., 0, 0] += f[..., 0]
        return joint.flatten(2)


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
        for name in ("split", "branch"):
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, name) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            t, c = np.indices((6, 6)).reshape(2, -1)
            with np.load(REF) as f:
                prior = f[split + "_" + name]
                for key in ("r", "t", "u"):
                    np.testing.assert_array_equal(z[key], f[key])
                np.testing.assert_allclose(p @ np.eye(11)[c - t + 5], prior[:, 10:21], atol=2e-6)
            assert (
                p[
                    (t[None, :] > z["live"][:, :5].sum(1)[:, None]) | (c[None, :] > z["live"][:, 5:].sum(1)[:, None])
                ].max()
                < 1e-6
            )
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
