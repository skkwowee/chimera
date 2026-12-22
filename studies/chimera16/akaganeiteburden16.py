"""Akaganeite. Does the order of wounds matter for both teams' losses?

Use the same 31,693 overlapping development readings. For each
side distinguish no enemy gun damage, only light wounds, any heavy
wound with no gun death, one gun death alone, one gun death plus
another player wounded, and two or more gun deaths. Heavy means
one player loses at least 40 HP to opposing gunfire. Group damage
before the fixed kill +96 deadline or earlier round end.

Condition the 36 states on the side hurt first or on the side
losing a player to a gun first. Random selects a hurt side
without regard to order. Multi fits the first side task alongside
the outcomes. Direct fits just the final law. Marginalize at
test time without observing future actions. Controls keep the
risk sets and classifiers fixed and alter available information.
Spectator data only. No claims about intent or hearing.
"""

import time
from hashlib import sha256

import numpy as np
from akaganeiteinjury16 import (
    BATCH,
    CACHE,
    EDGES,
    SEEDS,
    STEPS,
    F,
    bank,
    development,
    groups,
    injury,
    inputs,
    players,
    read,
    tensor,
    times,
    torch,
)

FILE = CACHE / "akaganeiteburden-team-local.npz"
MAIN = ("wound", "direct", "death", "multi", "random")
TEST = ("empty", "mute", "wrong", "stale", "alone", "frozen")
A, B = np.arange(36) // 6, np.arange(36) % 6
DROP = np.array([0, 0, 0, 1, 1, 2])


def label(z, y, first):
    states = y[:, :, :15].reshape(-1, 2, 5, 5, 3).sum(3)
    lost = states[:, :, :, 2].sum(2).round().astype(int)
    heavy = states[:, :, :, 1].sum(2) > 0
    injured = states[:, :, :, :2].sum((2, 3)) > 0
    use = np.select([lost >= 2, lost == 1, heavy, injured], [5, 3 + injured, 2, 1], 0)
    idx = use[:, 0] * 6 + use[:, 1]
    n = (players(z)[:, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    legal = ((A < 4) | (n[:, :1] > 1)) & ((B < 4) | (n[:, 1:] > 1))
    assert legal[np.arange(len(use)), idx].all()
    wound = first.reshape(-1, 2, 5).min(2)
    death = times(z)[:, 1, EDGES].reshape(-1, 2, 25).min(2)
    np.testing.assert_array_equal(wound < 999, use > 0)
    np.testing.assert_array_equal(death < 999, use >= 3)
    return idx, wound, death, legal


class Balance(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 12, 0.47)
        self.base = tensor(np.array([-4.1, -5.7, -6.2, -5.4, -7.4, -8.0], "f"))
        self.coupling = torch.nn.Parameter(torch.zeros(n, 1, 36, device="cuda"))
        bound = 3 if key == "death" else 1
        self.block = tensor(~np.stack([bound <= A, bound <= B, (bound > A) & (bound > B)]))
        self.aux = key in ("direct", "multi")
        self.shift = torch.nn.Parameter(torch.zeros(n, 3, 36, device="cuda"))
        self.row = tensor(np.arange(n))[:, None]

    def forward(self, x, live, legal):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        u = (h @ self.out).view(n, t, 25, 2, 6)
        v = u.masked_fill(~live.flatten(2)[:, :, :, None, None], -80.0).logsumexp(2) + self.base
        first = F.pad(v[:, :, :, 0], (0, 1))
        p = F.pad(v[:, :, :, 1:], (1, 0))
        score = (p[:, :, 0, :, None] + p[:, :, 1, None, :]).flatten(2) + self.coupling
        return first, score.masked_fill(~legal, -90.0)

    def conditional(self, v, parent):
        if self.aux:
            return v
        return (v + self.shift[self.row, parent]).masked_fill(self.block[parent], -torch.inf)

    def predict(self, x, live, legal):
        raw, v = self.forward(x, live, legal)
        prior = raw.softmax(-1)
        if self.aux:
            return v.softmax(-1)
        cond = (v.unsqueeze(2) + self.shift[:, None]).masked_fill(self.block, -torch.inf).softmax(-1)
        return (cond * prior[..., None]).sum(2)


def fit(x, valid, legal, idx, lag, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Balance(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    ranked = (lag if key != "random" else (lag == 999) * 999) + rng.random(lag.shape)
    parent = tensor(np.where(lag.min(1) == 999, 2, ranked.argmin(1)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        raw, v = net(x[h], valid[h], legal[h])
        a = parent[h]
        v = net.conditional(v, a)
        first = F.cross_entropy(raw.flatten(0, 1), a.flatten(), reduction="sum")
        full = F.cross_entropy(v.flatten(0, 1), idx[h].flatten(), reduction="sum")
        loss = full + first * (0.0 if key == "direct" else 1.0)
        (loss / BATCH).backward()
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
        p = torch.cat([net.predict(x[h], valid[h], legal[h]) for h in ix.split(44, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    y, first, _ = injury(z)
    idx, wound, death, legal = label(z, y, first)
    b = bank(z)
    ok = tensor(b["possible"])
    feasible = tensor(legal)
    target = tensor(idx)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(inputs(z, b, key))
        lag = death if key == "death" else wound
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = (
                torch.stack([fit(x, ok, feasible, target, lag, tr, te, key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
            assert (q[~legal] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - np.eye(36)[idx]) ** 2).sum(1)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
