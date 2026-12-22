"""Enstatite. Separate firing without damage from dying without a shot.

Score all live slots on the joint event of their first subsequent
discharge bin and five outcomes through the common deadline.
Death with no outgoing damage, damage to own killer, damage only
to others before death, non-gun-death with damage and without.
This is an association model. Incoming gun damage can occur
before a recorded shot. Missing reports remain a valid category.

Clock predicts time then fate. Reverse predicts fate then time.
Direct uses independent tasks and the same shared encoder. Compare
timing, wrong actor and movement controls in the Clock arm.
Preserve the Hedenbergite cadence block and training schedule.
Development only. Save held predictions at the 250 ms reading.
"""

import time

import numpy as np
from augitescale16 import CACHE, SEEDS, extras, setup, tensor, torch
from enstatitescore16 import exchange, terms
from hedenbergitemodel16 import F, features, history, pulse
from hedenbergitepair16 import BATCH, STEPS

FILE = CACHE / "enstatiteclock-response-local.npz"
MAIN = ("clock", "reverse", "direct")
TEST = ("wrong", "mute", "shift", "peer")


def truth(z):
    y, _, shot, _, _ = exchange(z)
    state = terms(y)["fate"]
    code = np.searchsorted([4, 8, 16, 32, 96], shot)
    t = np.eye(6, dtype="f")[code]
    return t[..., None] * state[:, :, None, :]


class Coupled(torch.nn.Module):
    def __init__(self, n, width, key, d):
        super().__init__()

        def layer(a, b, s):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (s / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 20, 0.42)
        self.pulse = torch.nn.Parameter(torch.zeros(n, d, 5, device="cuda"))
        self.clock = tensor(np.array([-4.3, -4.3, -4.1, -3.9, -3.5], "f"))
        self.cost = tensor(np.array([-4.7, -5.8, -6.7, -4.1], "f"))
        init = np.zeros((n, 1, 1, 6, 5), "f")
        init[:, :, :, 5, 1:4] = -5.0
        init[:, :, :, :5, 1:4] = 0.8
        self.offset = torch.nn.Parameter(tensor(init))
        self.key = key

    def forward(self, x, live, u):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 10)
        z = torch.cat([v[:, :, :, :, 0], v[:, :, :, :, 1].transpose(2, 3)], 2)
        clock = z[..., :5].masked_fill(~live[..., None], -90.0).logsumexp(3) + self.clock
        prior = F.pad(clock + (u.flatten(1, 2) @ self.pulse).view(n, t, 10, 5), (0, 1))
        raw = (z[..., 5:9] + z[..., 9:10]).masked_fill(~live[..., None], -90.0)
        fate = F.pad(raw.logsumexp(3) + self.cost, (0, 1))
        offset = self.offset * float(self.key != "direct")
        if self.key == "reverse":
            return fate.log_softmax(-1).unsqueeze(3) + (prior.unsqueeze(-1) + offset).log_softmax(3)
        return prior.log_softmax(-1).unsqueeze(-1) + (fate.unsqueeze(3) + offset).log_softmax(-1)


def fit(x, live, u, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Coupled(len(tr), x.shape[-1], key, u.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], u[h])
        loss = -(l * y[h]).sum((-2, -1))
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
        p = torch.cat([net(x[h], live[h], u[h]).exp() for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    actual = truth(z)
    np.testing.assert_allclose(actual.sum((2, 3)), 1, atol=1e-6)
    live = tensor(mask)
    y = tensor(actual)
    extra = extras(z, b)
    hist = history(z)
    for key in MAIN + TEST:
        u = pulse(z, kit, hist, key)
        x = tensor(features(z, b, kit, extra, key if key in ("wrong", "mute") else "chain"))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, u, y, tr, te & m[None], key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            save[s + "_" + key] = q
            print(s, key, round(time.monotonic() - start, 2), ((q - actual[m]) ** 2).sum((1, 2, 3)).mean(), flush=True)
        del x
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
