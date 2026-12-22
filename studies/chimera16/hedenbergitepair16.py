"""Hedenbergite. Who gets damage onto the most aligned opponent first?

Select one opponent for each living actor with the same alignment
rule as Score. Predict the actor's next discharge bin, the first
source to damage the selected opponent (actor, teammate, neither),
and both players' opposing gun deaths by the original deadline.
Split tied sources. A teammate can follow a miss or start the
exchange. Another opponent may have killed the actor. Clock
allows the selected actor's firing bin to shift the ten outcome
logits. Direct drops the shifts. Flat normalizes all 60 paths
together. Development spectator forecasts only.
"""

import time

import numpy as np
from augitescale16 import extras, setup
from crocidolitefinish16 import injury
from hedenbergitemodel16 import CACHE, SEEDS, F, features, history, pulse, records, tensor, torch
from hedenbergitescore16 import problem

FILE = CACHE / "hedenbergitepair-events-local.npz"
MAIN = ("clock", "direct", "flat")
TEST = ("wrong", "mute", "borrow", "shift", "peer")
STEPS = 360
BATCH = 40
SELF = np.eye(5, dtype="f")[np.arange(10) % 5]
FOE = (np.arange(10) < 5) * 5


def path(q, j):
    v = q[np.arange(len(q))[:, None], j, :, :]
    d = q[..., 2].sum(2)
    home = (v * SELF[None, :, :, None]).sum(2)
    away = (v * (1 - SELF)[None, :, :, None]).sum(2)
    return np.stack(
        [1 - v.sum((2, 3)), home[:, :, :2].sum(2), home[:, :, 2], away[:, :, :2].sum(2), away[:, :, 2]], 2
    ), d


def truth(z, j, ok):
    h = injury(z)[0][:, :, :15].reshape(-1, 10, 5, 3)
    event, fallen = path(h, j)
    target = event[..., None] * np.stack([1 - fallen, fallen], 2)[:, :, None]
    shot = records(z)[0].sum(3)
    y = shot[..., None] * target.reshape(-1, 10, 1, 10) * ok[..., None, None]
    np.testing.assert_allclose(y.sum((2, 3)), ok, atol=1e-6)
    return y.astype("f")


class Pair(torch.nn.Module):
    def __init__(self, n, width, key, d):
        super().__init__()

        def layer(a, b, s):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (s / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 22, 0.42)
        self.pulse = torch.nn.Parameter(torch.zeros(n, d - 10, 5, device="cuda"))
        self.clock = tensor(np.array([-4.3, -4.3, -4.1, -3.9, -3.5], "f"))
        self.mask = tensor(SELF > 0)
        init = np.zeros((n, 1, 1, 6, 5, 2), "f")
        init[:, :, :, :, 1:3, :] = np.array([1.0, 1.0, 0.8, 0.5, 0.0, -4.5])[None, None, None, :, None, None]
        self.offset = torch.nn.Parameter(tensor(init.reshape(n, 1, 1, 6, 10)))
        self.key = key

    def forward(self, x, live, u):
        n, t = x.shape[:2]
        m = u[..., :10]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 11)
        z = torch.cat([v[:, :, :, :, 0], v[:, :, :, :, 1].transpose(2, 3)], 2)
        clock = z[..., :5].masked_fill(~live[..., None], -90.0).logsumexp(3) + self.clock
        prior = F.pad(clock + (u[..., 10:].flatten(1, 2) @ self.pulse).view(n, t, 10, 5), (0, 1))
        # Convert outgoing cells to recipient-major order for pooling.
        a = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        risk = (a[..., 7] - 4.5).masked_fill(~live, -90.0).logsumexp(3)
        attack = (a[..., 5:7] + a[..., 8:9] - 4.5).masked_fill(~live[..., None], -90.0)
        p = (m @ attack.flatten(3)).view(n, t, 10, 5, 2)
        me = p.masked_fill(~self.mask[..., None], -90.0).logsumexp(3)
        mate = p.masked_fill(self.mask[..., None], -90.0).logsumexp(3)
        base = F.pad(torch.cat([me, mate], 3), (1, 0))
        corr = (m @ a[..., 9:11].flatten(3)).view(n, t, 10, 5, 2)
        extra = (corr * self.mask[..., None]).sum(3)
        adjust = F.pad(extra.repeat_interleave(2, dim=-1), (1, 0))
        logits = torch.stack([base, base + risk[..., None] + adjust], 4).flatten(3)
        joint = logits.unsqueeze(3) + self.offset * float(self.key != "direct")
        if self.key == "flat":
            return (prior.unsqueeze(-1) + joint).flatten(3).log_softmax(-1).view(n, t, 10, 6, 10)
        return prior.log_softmax(-1).unsqueeze(-1) + joint.log_softmax(-1)


def fit(x, live, u, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Pair(len(tr), x.shape[-1], key, u.shape[-1])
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
    ref, _, masks = problem(z, np.ones(len(m), bool))
    j = ref + FOE
    ok = masks["live"]
    y = tensor(truth(z, j, ok))
    live = tensor(mask)
    match = tensor(np.eye(10, dtype="f")[j] * ok[..., None])
    extra = extras(z, b)
    hist = history(z)
    save["ref"] = ref[m]
    for key in MAIN + TEST:
        u = torch.cat([match, pulse(z, kit, hist, key)], 2)
        x = tensor(features(z, b, kit, extra, key if key in ("wrong", "mute", "borrow") else "chain"))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, u, y, tr, te & m[None], key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            save[s + "_" + key] = q
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                q[masks["miss"][m], :2, :].sum() / masks["miss"][m].sum(),
                flush=True,
            )
        del x
    np.savez(FILE, **save)


if __name__ == "__main__":
    run()
