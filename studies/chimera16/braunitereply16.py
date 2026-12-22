"""Braunite. Forecast which side loses first and who recovers.

Use seven mutually exclusive outcomes through five seconds after
the reading. No death, or team of the earliest casualty crossed with
T advantage, parity or CT advantage in additional deaths including
the first. Recovery includes catching up. A single death therefore
never counts as recovery. Train an unordered set distribution and a
separate choice of who dies earliest among the named casualties.
Marginalize the earliest choice over all 1,024 held possibilities,
including the empty set. Use all causes. Ties use split credit.

Direct learns the seven-way outcome via 31 classes retaining victim
identity and a no-loss class. The third model conditions on first
victim before predicting other losses. Use matched features and
522 steps. Also compare to ignoring the death order, a version
without the recent reports and swapped teammate movement. All
geometry is spectator information from development readings.
"""

import time
from hashlib import sha256

import numpy as np
from braunitestage16 import (
    BATCH,
    CACHE,
    SEEDS,
    F,
    Order,
    design,
    development,
    features,
    groups,
    labels,
    read,
    tensor,
    torch,
)
from columbitebranch16 import BITS, GAIN

FILE = CACHE / "braunitereply-order-local.npz"
STEPS = 522


def target(lag, idx):
    first = (lag == lag.min(1, keepdims=True)) & (lag <= 320)
    score = first / first.sum(1, keepdims=True).clip(1)
    return np.c_[(score[:, :, None] * GAIN[idx, None]).reshape(len(idx), 30), idx == 0].astype("f")


class Branch(Order):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.gain = tensor(GAIN)
        self.bit = tensor(BITS)
        self.direct = torch.nn.Parameter(torch.randn(n, 40, 3, device="cuda") * 0.07)
        self.prior = tensor(np.array([[-3.35, -3.95, -5.15]] * 5 + [[-5.15, -3.95, -3.35]] * 5, "f"))

    def scores(self, x, live):
        if self.key != "direct":
            return super().forward(x, live)
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.pair + self.bias), 0.14, self.training)
        a = live.unflatten(-1, (2, 5))
        good = a[..., None] & a.flip(2).unsqueeze(-2)
        v = (h @ self.direct).view(*x.shape[:2], 2, 5, 5, 3)
        g = v.masked_fill(~good[..., None], -80.0).logsumexp(-2).flatten(2, 3) + self.prior
        return torch.cat([g.flatten(2), self.empty.expand(-1, x.shape[1], -1)], 2), None

    def loss(self, x, live, y, t):
        q, p = self.scores(x, live)
        if self.key == "direct":
            return -(q.log_softmax(-1) * t).sum()
        # At training only, normalize the risk over the observed set.
        hazard = torch.cat([t[:, :, :30].view(*y.shape, 10, 3).sum(-1), t[:, :, 30:]], 2)
        if self.key == "before":
            # Conditional probability for ties is averaged over all
            # legitimate first victims, expressed by block sums.
            l = q.log_softmax(-1)
            torch.backends.cuda.matmul.allow_tf32 = False
            logmass = (l.exp() @ self.bit).clamp_min(1.0e-25).log()
            torch.backends.cuda.matmul.allow_tf32 = True
            ce = -l.gather(-1, y[..., None]).squeeze(-1)
            return ((ce * (y > 0)) + (logmass * hazard[:, :, :10]).sum(-1) - (p.log_softmax(-1) * hazard).sum(-1)).sum()
        allowed = torch.cat([self.bit[y] > 0, (y == 0)[..., None]], 2)
        risk = p.masked_fill(~allowed, -1000.0).log_softmax(-1)
        return F.cross_entropy(q.flatten(0, 1), y.flatten(), reduction="sum") - (risk * hazard).sum()

    def forecast(self, x, live):
        q, p = self.scores(x, live)
        if self.key == "direct":
            return q.softmax(-1)
        if self.key == "before":
            v = q.unsqueeze(2).masked_fill(self.block[:10], -torch.inf).softmax(-1)
            h = p.softmax(-1)
            return torch.cat([(h[:, :, :10, None] * (v @ self.gain)).flatten(2), h[:, :, 10:]], 2)
        law = q.softmax(-1)
        # Each set distributes its probability over its members in
        # proportion to their estimated first-casualty hazards.
        weights = p[:, :, :10].softmax(-1)
        scale = law / (weights @ self.bit.T).clamp_min(1.0e-25)

        def collapse(a, w):
            joint = (a @ (self.bit[:, :, None] * self.gain[:, None]).flatten(1)).view(*a.shape[:2], 10, 3)
            return torch.cat([(joint * w[..., None]).flatten(2), law[:, :, :1]], 2)

        result = collapse(scale, weights)
        if self.key == "after":
            uniform = collapse(law / self.bit.sum(1).clamp_min(1), torch.ones_like(weights))
            result = torch.cat([result, uniform], 2)
        return result


def train(x, live, y, t, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Branch(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        (net.loss(x[h], live[h], y[h], t[h]) / BATCH).backward()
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
        torch.backends.cuda.matmul.allow_tf32 = False
        a = torch.cat([net.forecast(x[h], live[h]) for h in ix.split(40, 1)], 1)[good][
            tensor(np.argsort(np.where(te)[1]))
        ]
        torch.backends.cuda.matmul.allow_tf32 = True
        return a


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, lag = labels(z)
    t = target(lag, idx)
    y = tensor(idx)
    actual = tensor(t)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in ("after", "direct", "before", "mute", "swapped"):
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key in ("mute", "swapped"):
                continue
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            both = torch.stack([train(x, live, y, actual, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            digest.update(both.tobytes())
            for name, q in zip([key, "uniform"], np.split(both, both.shape[1] // 31, axis=1), strict=False):
                assert np.isfinite(q).all() and (q >= 0).all()
                np.testing.assert_allclose(q.sum(1), 1, atol=3.0e-6)
                save[s + "_" + name] = q
                print(s, name, round(time.monotonic() - start, 2), np.mean(((q - t[hold]) ** 2).sum(1)), flush=True)
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
