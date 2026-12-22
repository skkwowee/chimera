"""Jadeite. Does predicting actual sight samples help predict damage?

For each ordered opposing pair at a development reading with
scheduled grid coverage classify the three subsequent samples of
the attacker's estimated sightline (+8, +16 and +24 ticks) as
one of eight patterns. Also label the attacker's gun damage to
that recipient through the original kill plus 96 ticks, with four
levels. No damage, damage without a kill, kill and stay alive,
or kill and die by any cause by a further 96 ticks. Round end
stops all labels. Terminal samples count as closed. A kill may
itself end the opportunity.

Chain forecasts the pattern, then the result. Reverse forecasts
the result first. Flat jointly normalizes all 32 paths. Direct
fits independent outcomes per seed. Predict every path without
revealing the future pattern. Wrong, mute and borrow perturb the
same features as Augite, in the Chain arm. Spectator estimates.
"""

import time

import numpy as np
from arfvedsonitechain16 import F, records
from augitescale16 import CACHE, SEEDS, inputs, setup, tensor, torch
from enstatitefan16 import reverse
from jadeiterays16 import FILE as RAYS

FILE = CACHE / "jadeitewindow-opportunity-local.npz"
MAIN = ("chain", "reverse", "flat", "direct")
TEST = ("wrong", "mute", "borrow")
BATCH = 36
STEPS = 360
BITS = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype("f")


def labels(z):
    with np.load(RAYS) as f:
        for k in ("r", "tick", "dt", "killer"):
            np.testing.assert_array_equal(f[k], z[k])
        use = f["use"]
        sight = f["y"]
    _, _, hit, kill, end = records(z)
    level = (hit < 999).astype(int) + (kill < 999) + ((kill < 999) & (end[..., None] <= kill + 96))
    code = (sight[..., 1:] * np.array([1, 2, 4])).sum(3)
    np.testing.assert_array_equal(BITS[code], sight[..., 1:])
    return use, sight, code, reverse(level), reverse(hit), reverse(kill)


class Pair(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, s):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (s / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 24, 0.42)
        self.view = tensor(np.array([-5.0, -6.0, -5.4, -5.0, -6.5, -5.1, -4.0], "f"))
        self.cost = tensor(np.array([-4.3, -4.5, -6.4], "f"))
        self.offset = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 7, 3, device="cuda"))
        self.key = key

    def forward(self, x, live, _):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 12)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        a = z[..., :7] + z[..., 7:8] + self.view
        b = z[..., 8:11] + z[..., 11:] + self.cost
        a = F.pad(a.masked_fill(~live[..., None], -90.0), (1, 0))
        b = F.pad(b.masked_fill(~live[..., None], -90.0), (1, 0))
        delta = F.pad(self.offset, (1, 0, 1, 0)) * float(self.key != "direct")
        a = a[..., None]
        b = b.unsqueeze(4)
        if self.key == "flat":
            p = (a + b + delta).flatten(4).log_softmax(-1)
        elif self.key == "reverse":
            p = (b.log_softmax(-1) + (a + delta).log_softmax(4)).flatten(4)
        else:
            p = (a.log_softmax(4) + (b + delta).log_softmax(-1)).flatten(4)
        return p


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Pair(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], None)
        loss = -l.gather(-1, y[h])
        (loss.sum() / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, w in zip(avg, net.parameters(), strict=True):
                    v.add_(w)
    net.eval()
    with torch.no_grad():
        for v, w in zip(avg, net.parameters(), strict=True):
            w.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        p = torch.cat([net(x[h], live[h], None).exp() for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    use, _, code, level, _, _ = labels(z)
    j = code * 4 + level
    assert not j[~mask].any()
    y = tensor(j[..., None])
    live = tensor(mask)
    save["use"] = use[m]
    take = m & use
    print("rows", use.sum(), take.sum(), flush=True)
    for key in MAIN + TEST:
        x = inputs(z, b, kit, key if key in TEST else "flat")
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = (
                torch.stack([fit(x, live, y, tr & use[None], te & take[None], key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(q.sum(3), 1, atol=2e-6)
            assert (q[~mask[take], 0] > 0.999).all()
            save[s + "_" + key] = q
            loss = (q * q).sum(3) + 1 - 2 * np.take_along_axis(q, j[take, ..., None], axis=3)[..., 0]
            print(s, key, round(time.monotonic() - start, 2), loss.sum((1, 2)).mean(), flush=True)
        del x
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
