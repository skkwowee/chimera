"""Omphacite. Does a settled firing position predict a later hit?

At pause plus 16 ticks classify each live directed pair by whether
the shooter fired anywhere in the intervening ticks and one of four
conditions. Closed, open and moving, open and slow, or one participant
gone. Slow means at most 7.2 map units in the last eight ticks.
Open uses Jadeite probes. An earlier shot can have a different target.
Then predict gun damage to this opponent strictly after that sample
through the initial kill plus 96 ticks, including a gun kill and
whether the killer dies by any cause in a further 96 ticks. Round end
truncates all events. Keep interrupted opportunities. All action and
future pose information is supervision only. Development, spectator.

Each model fits the same joint cross entropy. Direct independently
estimates the two marginals per seed. Rule gates off later damage for
interrupted pairs. Sequence additionally learns conditional logit
changes for the eight action classes. Wrong, Mute and Borrow change
movement projections, cue channels or activity inputs in Sequence.
"""

import time

import numpy as np
from arfvedsonitechain16 import OUT, local, records, window
from jadeiterays16 import source
from jadeitewindow16 import CACHE, SEEDS, F, inputs, setup, tensor, torch
from jadeitewindow16 import labels as prior

FILE = CACHE / "omphacitephase-results-local.npz"
MAIN = ("sequence", "rule", "direct")
TEST = ("wrong", "mute", "borrow")
BATCH = 36
STEPS = 360


def labels(z):
    use, sight, _, _, first, kill = prior(z)
    take, x, _, row = source(z)
    np.testing.assert_array_equal(use, take)
    _, shot, _, _, end = records(z)
    slots = local(z)
    current = x[row[:, 2, None], slots[use]]
    previous = x[row[:, 1, None], slots[use]]
    slow = np.zeros_like(shot, bool)
    absent = end <= 16
    absent[use] |= current[:, :, 5] <= 0
    slow[use] = np.linalg.norm(current[:, :, :3] - previous[:, :, :3], axis=2) <= 7.2
    opp = np.arange(5) + 5 * (np.arange(10)[:, None] < 5)
    gone = absent[:, :, None] | absent[:, opp]
    fire = shot[:, opp] <= 16
    code = np.where(gone, 3, np.where(sight[..., 2], 1 + slow[:, opp], 0)) + 4 * fire
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] + 16, 80)
    _, tick, i, j, g, k, hp = e.T
    lag = tick - z["tick"][a]
    hit = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (g == 1) & (k == 0) & (hp > 0) & (lag <= 96 - z["age"][a])
    dest = (j + 5 * (z["killer"][a] < 5)) % 10
    after = np.full_like(kill, 999)
    np.minimum.at(after, (a[hit], dest[hit], i[hit] % 5), lag[hit])
    np.testing.assert_array_equal(after[first > 16], first[first > 16])
    lethal = (kill > 16) & (kill < 999)
    lost = lethal & (end[:, opp] <= kill + 96)
    level = ((after < 999) | lethal).astype(int) + lethal + lost
    valid = z["state"][np.arange(len(shot))[:, None], slots, 5] > 0
    pair = valid[:, :, None] & valid[:, opp]
    code[~pair] = 0
    assert not (gone & (level > 0) & use[:, None, None]).any()
    assert not (level[~pair] > 0).any()
    return use, sight, code, level, after, kill


class Pair(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, s):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (s / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 24, 0.42)
        self.view = tensor(np.array([-5.0, -5.0, -3.0, -2.0, -5.0, -5.0, -4.0], "f"))
        self.cost = tensor(np.array([-4.3, -4.5, -6.4], "f"))
        self.offset = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 7, 3, device="cuda"))
        self.key = key
        bad = (np.arange(8) % 4 == 3)[:, None] & (np.arange(4) > 0)
        self.bad = tensor(bad)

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
        gate = self.bad if self.key != "direct" else torch.zeros_like(self.bad)
        effect = delta * float(self.key != "rule")
        p = (a.log_softmax(4) + (b + effect).masked_fill(gate, -90.0).log_softmax(-1)).flatten(4)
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
            if key != "direct":
                assert q.reshape(-1, 8, 4)[:, 3::4, 1:].max() < 1e-6
            save[s + "_" + key] = q
            loss = (q * q).sum(3) + 1 - 2 * np.take_along_axis(q, j[take, ..., None], axis=3)[..., 0]
            print(s, key, round(time.monotonic() - start, 2), loss.sum((1, 2)).mean(), flush=True)
        del x
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
