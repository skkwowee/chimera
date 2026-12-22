"""Erythrite. Price the composition of each possible roster.

Read the last eligible pose and refresh health using only damage through
the query. Approximate equipment by current value, ignoring future
pickups. Train a separate survivor damage fraction in place of the
second auxiliary injury head. Conditional on individual survival, this
fraction is shared over branches. Compute the joint first moment of
surviving health and equipment with every pair of casualty counts.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitefield16 import RAYS, m
from erythritenet16 import BATCH, ROOT, STEPS, F, Original, development, g, prepare, support, targets, tensor, torch

FILE = ROOT / "erythritehealth-assets-local.npz"


def resources(z):
    r, t, u = z["r"], z["t"], z["u"]
    with np.load(RAYS) as f:
        ix = np.searchsorted((f["r"] * 10 + f["u"]) * 10**7 + f["t"], (r * 10 + u) * 10**7 + t)
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key][ix], z[key])
        x = f["pose"][ix]
        age = f["age"][ix]
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tick, _, dst, _, kind, amount = f["events"].T
    ok = (kind == 0) & (dst >= 0)
    keys = (100 * rr[ok].astype(np.int64) + dst[ok]) * 10**7 + tick[ok]
    order = np.argsort(keys)
    total = np.r_[0, np.cumsum(amount[ok][order])]
    keys = keys[order]
    at = (100 * r[:, None] + np.arange(10)) * 10**7 + t[:, None]

    def hp(q):
        return total[np.searchsorted(keys, q, side="right")]

    current = hp(at)
    health = (x[:, :, 5] - current + hp(at - age[:, None])).clip(0, 100) * z["live"]
    future = (hp(at + 128) - current).clip(min=0)
    lost = np.minimum(health, future)
    kit = x[:, :, 7] * z["live"] / 4500
    return np.stack([health / 100, kit], -1).astype("f"), (lost / health.clip(min=1)).astype("f")


def moments(deaths, stock):
    # Polynomial coefficient j gives Pr(j deaths) and the corresponding
    # unnormalized expected sum of each resource on surviving players.
    mass = torch.ones_like(deaths[..., :1])
    value = torch.zeros_like(mass[..., None] * stock[:, :, None, :1, :])
    for i, p in enumerate(deaths.split(1, -1)):
        saved = value + mass[..., None] * stock[:, :, None, i : i + 1, :]
        value = F.pad(saved * (1 - p[..., None]), (0, 0, 0, 1)) + F.pad(value * p[..., None], (0, 0, 1, 0))
        mass = F.pad(mass * (1 - p), (0, 1)) + F.pad(mass * p, (1, 0))
    return mass, value


class Roster(Original):
    def summarize(self, x, stock):
        f, q, h, aux, later = self(x)
        f = f.softmax(-1)
        w = f[..., 1:]
        traded = q.softmax(-1)[..., 1:].sum(-1)
        w = torch.cat([w * (1 - traded), w * traded], 2)
        death = torch.cat(
            [h.sigmoid().masked_fill(self.victim, 1), later.sigmoid().masked_fill(self.victim | self.killer, 1)], 2
        )
        w = torch.cat([f[..., :1], w], 2)
        death = F.pad(death, (0, 0, 1, 0))
        lost = stock[..., 0] * aux[..., 1].sigmoid()
        stock = torch.cat([stock, lost[..., None]], -1)
        t, tx = moments(death[..., :5], stock[:, :, :5])
        c, cx = moments(death[..., 5:], stock[:, :, 5:])

        def product(a, b):
            return ((a * w[..., None]).transpose(-2, -1) @ b).flatten(2)

        values = [product(t, c)]
        for j in range(3):
            values.append(product(tx[..., j], c) - product(t, cx[..., j]))
        return torch.cat(values, -1)


def train(x, stock, y, a, b, tr, te, seed, mode):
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
        loss = loss + 0.4 * F.binary_cross_entropy_with_logits(aux[..., 0], y[ix][..., 0], reduction="sum")
        keep = (1 - y[ix][..., 2]) * y[ix][..., 3]
        loss = loss + 0.6 * F.binary_cross_entropy_with_logits(aux[..., 1], y[ix][..., 1], weight=keep, reduction="sum")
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
            out.append(net.summarize(x[j], stock[j]))
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    x = support(inputs, z)("joint")
    a, b, *_, dead = targets(z)
    stock, damage = resources(z)
    y = tensor(np.stack([z["labels"][:, :, 0], damage, dead, z["live"]], 2).astype("f"))
    stock = tensor(stock)
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("split",):
            p = np.mean([train(x, stock, y, tensor(a), tensor(b), tr, te, seed, name) for seed in (761, 762)], 0)
            np.testing.assert_allclose(p[:, :36].sum(1), 1, atol=2e-6)
            assert np.isfinite(p).all()
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), p[:, 0].mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
