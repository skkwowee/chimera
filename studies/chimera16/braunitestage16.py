"""Braunite. Choose the first casualty, then complete the five-second set.

The first branch is ten competing risks and no loss. Given a victim,
renormalize the Rival distribution over all sets containing that player.
No loss determines an empty set. This lets the initial hazards differ
from the risk of dying later in the exchange. Auxiliary fits both
heads to exactly the same labels, but omits conditioning. Random picks
an arbitrary casualty in training, testing whether the order matters.
Ties in earliest death use a seeded random choice. Each seed marginalizes
all branches before averaging. Held labels enter scoring only. Retain
the integrated laws for subsequent conditional round pricing. Development
only, spectator information. Set BRAUNITE_CACHE for local scratch.
"""

import os
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
from columbiteset16 import (
    BATCH,
    BITS,
    OUT,
    PRICE,
    SEEDS,
    F,
    Rival,
    design,
    development,
    features,
    gather,
    groups,
    labels,
    read,
    summary,
    tensor,
    torch,
)

CACHE = Path(os.environ.get("BRAUNITE_CACHE", str(OUT)))
FILE = CACHE / "braunitestage-summary-local.npz"
MAIN = ("first", "aux", "random")
TEST = ("mute", "swapped", "rewind", "wrong", "path")
STEPS = 696


class Order(Rival):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.risk = torch.nn.Parameter(torch.randn(n, 40, 1, device="cuda") * 0.07)
        self.empty = tensor(np.zeros((n, 1, 1), "f"))
        self.block = tensor(np.vstack([1 - BITS.T, np.zeros((1, 1024), "f")]) > 0)

    def forward(self, x, live):
        # The two readouts share the matchup encoder. The first-event
        # head uses a separate dropout draw.
        state = super().forward(x, live)
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.pair + self.bias), 0.14, self.training)
        a = live.unflatten(-1, (2, 5))
        ok = a[..., None] & a.flip(2).unsqueeze(-2)
        v = (h @ self.risk).view(*x.shape[:2], 2, 5, 5)
        hazard = v.masked_fill(~ok, -80.0).logsumexp(-1).flatten(2) - 3.2
        return state, torch.cat([hazard, self.empty.expand(-1, x.shape[1], -1)], -1)

    def mixture(self, x, live):
        q, h = self.forward(x, live)
        p = h.softmax(-1)
        if self.key == "aux":
            return torch.cat([q.softmax(-1), p], 2)
        law = q.unsqueeze(2).masked_fill(self.block[:10], -torch.inf).softmax(-1)
        v = (law * p[:, :, :10, None]).sum(2)
        v[:, :, 0] = p[:, :, 10]
        return torch.cat([v, p], 2)


def fit(x, live, y, lag, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Order(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    ranked = (lag if key != "random" else (lag == 999) * 999) + rng.random(lag.shape)
    flags = tensor(np.where(lag.min(1) == 999, 10, ranked.argmin(1)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        q, p = net(x[h], live[h])
        i = flags[h]
        if key != "aux":
            q = q.masked_fill(net.block[i], -torch.inf)
        cost = F.cross_entropy(p.flatten(0, 1), i.flatten(), reduction="none")
        cond = F.cross_entropy(q.flatten(0, 1), y[h].flatten(), reduction="none")
        if key != "aux":
            cond = cond * (i.flatten() != 10)
        ((cost + cond).sum() / BATCH).backward()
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
        results = [net.mixture(x[h], live[h]) for h in ix.split(28, 1)]
        return torch.cat(results, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, lag = labels(z)
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    prices = {s: gather(PRICE, save, s) for s in splits}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    CACHE.mkdir(parents=True, exist_ok=True)
    for key in MAIN + TEST:
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            both = torch.stack([fit(x, live, truth, lag, tr, te, key, seed) for seed in SEEDS]).mean(0)
            q = both[:, :1024].contiguous()
            hazard = both[:, 1024:].cpu().numpy()
            out = summary(q, prices[s], truth[hold], z["live"][hold])
            if key != "aux":
                np.testing.assert_allclose(out[:, 0], hazard[:, 10], atol=1.0e-6)
                assert (hazard[:, :10] <= out[:, 36:46] + 2.0e-6).all()
            digest.update(both.cpu().numpy().tobytes())
            save[s + "_" + key] = np.c_[out[:, :46], out[:, 71:75], hazard]
            if key == "first":
                np.savez(CACHE / f"braunitestage-{s}-local.npz", q=q.cpu().numpy(), r=save["r"], tick=save["tick"])
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                out[:, 73].mean(),
                out[:, 74].mean(),
                np.mean((out[:, 71] - z["win"][hold]) ** 2),
                flush=True,
            )
        del x
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
