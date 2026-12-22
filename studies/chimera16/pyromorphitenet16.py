"""Pyromorphite. Which players survive the next two seconds?
Replicate Mimetite's held four-seed casualty law, then integrate
the 32 possible death sets separately for each team. The joint count
law is preserved. Team marginals do not encode cross-side dependence.
"""

import time

import numpy as np
from erythritenet16 import BATCH, STEPS, F, law
from erythritenet16 import Roster as Original
from mimetiteseed16 import FILE as REF
from mimetiteweight16 import ROOT, build, designs, development, g, prepare, targets, tensor, torch

FILE = ROOT / "pyromorphitenet-rosters-local.npz"
SETS = (np.arange(32)[:, None] >> np.arange(5)) & 1


def subsets(p):
    mass = torch.ones_like(p[..., :1])
    for q in p.split(1, -1):
        mass = torch.cat([mass * (1 - q), mass * q], -1)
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

        def mix(d):
            out = (subsets(d) * w[..., None]).sum(2)
            out[..., 0] += f[..., 0]
            return out

        return torch.cat(
            [
                joint.flatten(2),
                mix(death[..., :5]),
                mix(death[..., 5:]),
                f[..., 1:].reshape(*x.shape[:2], 10, 5).sum(-1),
                w[..., 50:].sum(-1, keepdim=True),
            ],
            -1,
        )


def train(x, y, a, b, tr, te, seed, weight):
    torch.manual_seed(seed)
    net = Roster(len(tr), x.shape[-1], "split")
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
        loss = loss + weight * F.binary_cross_entropy_with_logits(aux, y[ix][..., :2], reduction="sum")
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
    x = build(inputs, z)("full")
    a, b, *_, dead = targets(z)
    save = {key: z[key] for key in ("r", "t", "u")}
    y = tensor(np.concatenate([designs(z)["base"], dead[:, :, None]], 2).astype("f"))
    with np.load(REF) as f:
        for key in save:
            np.testing.assert_array_equal(z[key], f[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = np.mean([train(x, y, tensor(a), tensor(b), tr, te, seed, 0.0) for seed in (761, 762, 861, 862)], 0)
            joint = p[:, :36].reshape(-1, 6, 6)
            np.testing.assert_allclose(p[:, :36], f[split + "_none"], atol=2e-6)
            for j in (0, 1):
                v = p[:, 36 + j * 32 : 68 + j * 32]
                np.testing.assert_allclose(v @ np.eye(6)[SETS.sum(1)], joint.sum(2 - j), atol=2e-6)
                assert (v @ SETS)[~z["live"][:, j * 5 : j * 5 + 5]].max() < 1e-6
            save[split] = p[:, 36:]
            print(split, round(time.monotonic() - start, 2), p[:, -1].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
