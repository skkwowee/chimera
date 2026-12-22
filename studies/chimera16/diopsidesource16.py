"""Diopside. Who else damages the same opponent?

Learn the first two distinct damage sources per living recipient
over the same 96-tick window. Repeated hits by the first source
do not affect the ranking. If the player being evaluated dealt
the first hit, only the second distinct source can be the first
helper. Otherwise use the first source. Ties are uniform with
the first source removed before the next draw. Verify that this
projection recovers the helper labels for all ten selected pairs.

Stage learns the first distribution and a second conditional on
each first. Flat normalizes all 31 paths at once. Alone trains
only on the first source. All inputs stop at the pause. Keep
the 960-step budget, seeds and draws of Augite. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from augitescale16 import BATCH, CACHE, SEEDS, batches, inputs, predict, setup, tensor, torch
from crocidolitefinish16 import F, injury
from diopsiderelay16 import SELF, choose, events, records

FILE = CACHE / "diopsidesource-pairs-local.npz"
MAIN = ("stage", "flat", "alone")
TEST = ("wrong", "mute", "borrow")
STEPS = 960


def paths(z):
    hit = records(z)[2]
    t = np.concatenate([hit[:, 5:].transpose(0, 2, 1), hit[:, :5].transpose(0, 2, 1)], 1)

    def first(v):
        m = v.min(-1, keepdims=True)
        a = (v == m) & (m < 999)
        return np.concatenate([a / a.sum(-1, keepdims=True).clip(1), m == 999], -1)

    a = first(t)
    gold = injury(z)[0]
    np.testing.assert_allclose(a[:, :, :5], gold[:, :, :15].reshape(-1, 10, 5, 3).sum(3), atol=1e-6)
    follow = first(np.where(np.eye(5, dtype=bool), 999, t[:, :, None, :]))
    p = a[:, :, :5, None] * follow
    return np.concatenate([p.reshape(len(t), 10, 30), a[:, :, 5:]], 2).astype("f")


def start(q):
    return np.concatenate([q[:, :, :30].reshape(-1, 10, 5, 6).sum(3), q[:, :, 30:]], 2)


def project(q, j, ok):
    a = q[np.arange(len(q))[:, None], j]
    u = start(a)[:, :, :5] * (1 - SELF)
    second = a[:, :, :30].reshape(-1, 10, 5, 6)[:, :, :, :5]
    v = (second * SELF[None, :, :, None]).sum(2)
    return (u + v) * ok[..., None]


class Sources(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 10, 0.45)
        self.key = key
        self.eye = tensor(np.eye(5, dtype=bool))

    def forward(self, x, live, _):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 5)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (z[..., 0] + z[..., 1] - 4.1).masked_fill(~live, -90.0)
        if self.key == "alone":
            return F.pad(raw, (0, 1)).log_softmax(-1), None
        follow = (z[..., 2].unsqueeze(-1) + z[..., 3].unsqueeze(3) - 5.2).masked_fill(
            self.eye | ~live.unsqueeze(3), -90.0
        )
        follow = F.pad(follow, (0, 1))
        if self.key == "flat":
            return F.pad((raw[..., None] + follow).flatten(3), (0, 1)).log_softmax(-1), None
        p = F.pad(raw, (0, 1)).log_softmax(-1)
        q = p[..., :5, None] + follow.log_softmax(-1)
        return torch.cat([q.flatten(3), p[..., 5:]], 3), None


def fit(x, live, y, tr, te, seed, key):
    torch.manual_seed(seed)
    net = Sources(len(tr), x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(batches(tr, seed, STEPS).unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, _ = net(x[h], live[h], None)
        loss = -(l * y[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        return predict(net, x, live, live, te)


def run():
    begin = time.monotonic()
    z, b, kit, _, mask, splits, m, save = setup()
    j, match = choose(z, b, kit)
    y = paths(z)
    help_ = events(z, j, match)[0][:, :, :15].reshape(-1, 10, 5, 3).sum(3)
    ok = match.sum(2)
    np.testing.assert_allclose(project(y, j, ok), help_, atol=1e-6)
    print("second", y[m, :, :30].reshape(-1, 10, 5, 6)[:, :, :, :5].sum(), flush=True)
    live = tensor(mask)
    digest = sha256()
    for key in MAIN + TEST:
        x = inputs(z, b, kit, key if key in TEST else "flat")
        target = tensor(start(y) if key == "alone" else y)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, target, tr, te & m[None], seed, key) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            p = q if key == "alone" else start(q)
            assert (p[:, :, :5][~mask[m]] < 1e-6).all()
            save[s + "_" + key] = q
            digest.update(q.tobytes())
            print(s, key, round(time.monotonic() - begin, 2), ((p - start(y[m])) ** 2).sum((1, 2)).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - begin, 2))


if __name__ == "__main__":
    run()
