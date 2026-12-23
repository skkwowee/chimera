"""Competing teammate identity and timing from +16. Ties split mass."""

import numpy as np
from crocoiteonsetnet16 import degrees
from crocoitepulseally16 import prepare
from crocoitepulsepath16 import ROOT, at, development, eligible, exchange, g, sample, tensor, torch
from crocoitepulsepathscore16 import log
from crocoitepulserays16 import refresh

F = torch.nn.functional
FILE = ROOT / "crocoiterelaynet-first-local.npz"
STEPS = 250
BATCH = 64


def truth(z):
    use = eligible(z)
    a = at(z, 16)
    slot = np.arange(10)
    ally = (slot // 5 == z["j"][:, None] // 5) & (slot != z["j"][:, None]) & (a[:, :, 5] > 0)
    key = (100 * z["r"][:, None].astype(np.int64) + 10 * slot + z["i"][:, None]) * 10**7 + z["t"][:, None]
    pair = log.events()["pair"]
    first = np.append(pair, 10**17)[np.searchsorted(pair, key + 17)] - key
    t = np.where(ally, first, 129)[use].clip(17, 129)
    hit = (t <= 128) & (t == t.min(1, keepdims=True))
    mass = hit / hit.sum(1, keepdims=True).clip(1)
    credit = (exchange(z)[0] & ally)[use]
    assert (credit.sum(1) <= 1).all()
    bins = np.eye(5)[np.searchsorted([31, 48, 80, 128], t)][:, :, :4]
    return t, credit, mass[:, :, None] * bins, bins


def inputs(z):
    use = eligible(z)
    arms, masks, _ = prepare(z)
    r, u = np.where(masks["all"])
    a = at(z, 16)
    q = np.arange(len(a))
    i, j = z["i"], z["j"]
    aim = degrees(a)
    line = refresh(z)[:, 1, :, :, 0]
    visible = line * np.exp(-aim / 10) * (a[:, :, 14, None] <= 0)
    extra = np.c_[
        a[q, j, 5] / 100,
        a[q, j, 7] / 5000,
        visible[q, i, j],
        visible[q, j, i],
        line[q, i, j],
        (a[:, :, 5] > 0).sum(1) / 10,
    ]

    def make(mode):
        v = arms.get(mode, arms["full"]).copy()
        v[:, [0, 2, 9, 10, 12]] /= np.array([100, 30, 100, 4, 100])
        v[:, [1, 13]] /= 5000
        if mode != "still":
            v[:, 27:30] /= np.array([64, 45, 64])
        d = np.c_[v.clip(-3, 3), extra[r] if mode != "local" else 0 * extra[r], np.ones(len(r))]
        x = np.zeros((len(a), 10, d.shape[1]), "f")
        x[r, u] = d
        return tensor(x[use])

    return make


class Respond(torch.nn.Module):
    def __init__(self, n, d, mode):
        super().__init__()
        self.mode = mode

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.35 / a**0.5))

        self.base = param(d, 32)
        self.mix = param(64, 24)
        self.head = param(24, 5)

    def forward(self, x):
        n, t = x.shape[:2]
        ok = x[:, :, :, -1] > 0
        h = F.silu(x.flatten(1, 2) @ self.base).reshape(n, t, 10, 32)
        other = (h.sum(2, keepdim=True) - h) / 3
        if self.mode == "solo":
            other = other * 0
        hidden = F.silu(torch.cat([h, other], 3).flatten(1, 2) @ self.mix)
        v = (F.dropout(hidden, 0.14, self.training) @ self.head).reshape(n, t, 10, 5) - 3
        return v.masked_fill(~ok.unsqueeze(-1), -90)


def prob(logits, independent):
    race = logits[:, :, :, :4]
    trade = logits[:, :, :, 4]

    def normalize(x):
        return F.pad(x, (0, 1)).log_softmax(-1)

    hit = normalize(race if independent else race.flatten(2, 3))
    return hit, normalize(trade)


def target(y):
    return torch.cat([y, (1 - y.sum(-1, keepdim=True)).clamp_min(0)], -1)


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    ind = mode == "independent"
    net = Respond(len(tr), x.shape[-1], mode)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.55, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(f), (STEPS, BATCH)) for f in tr]))
    hit = target(y[:, :, :4] if ind else y[:, :, :4].flatten(1, 2))
    trade = target(y[:, :, 4])
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        a, b = prob(net(x[ix]), ind)
        loss = -((a * hit[ix]).sum() + (b * trade[ix]).sum()) / BATCH
        loss.backward()
        opt.step()
        if step >= 125:
            with torch.no_grad():
                for u, v in zip(avg, net.parameters(), strict=True):
                    u.add_(v)
    net.eval()
    with torch.no_grad():
        for u, v in zip(avg, net.parameters(), strict=True):
            v.copy_(u / 125)
        out = np.zeros(tuple(y.shape), "f")
        for start in range(0, te.sum(1).max(), 128):
            ix = [np.flatnonzero(f)[start : start + 128] for f in te]
            ids = tensor(np.stack([np.resize(j, 128) for j in ix]))
            a, b = prob(net(x[ids]), ind)
            p = (
                torch.cat([a[..., :-1].exp().reshape(len(te), 128, 10, 4), b[:, :, :-1].exp().unsqueeze(-1)], 3)
                .cpu()
                .numpy()
            )
            for j, h in enumerate(ix):
                out[h] = p[j, : len(h)]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    use = eligible(z)
    make = inputs(z)
    _, trade, first, anyhit = truth(z)
    save = {k: z[k][use] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"][use]):
        for mode in ("full", "independent", "solo", "local", "sequence", "stale", "wrong", "mute", "still"):
            if split != "strict" and mode not in ("full", "independent", "solo", "sequence"):
                continue
            x = make(mode)
            y = tensor(np.concatenate([anyhit if mode == "independent" else first, trade[:, :, None]], 2).astype("f"))
            p = np.mean([fit(x, y, tr, te, seed, mode) for seed in (113, 114, 115)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + mode] = p
            print(split, mode, p.sum(1).mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
