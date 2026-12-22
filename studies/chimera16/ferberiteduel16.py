"""Ferberite. Which direction will the next fight go?

Use the full development Hausmannite risk sets and Maghemite
opposing-player grid. Every pair can deal or receive gun damage
and make or suffer a gun kill. Include already firing players.
The two distributions cover 50 directed cells and no event by
original kill +96 ticks or round end. Label ties fractionally.
The Stage arm models the next damage then the next kill given
the damage pair. Learn shared offsets for repeating or reversing
the pair, sharing a participant, or a different fight. For tied
training damage draw one parent per seed. At test integrate over
all predicted parents, including no damage. Direct uses the same
encoder and losses without the conditioning. Controls keep masks,
elapsed time and the identity of the original killer in each cell.
Spectator development only. No inference about perception.
"""

import time
from hashlib import sha256

import numpy as np
from maghemitepair16 import BANK, BATCH, CACHE, OUT, SEEDS, STEPS, F, development, groups, read, tensor, torch, window

FILE = CACHE / "ferberiteduel-duels-local.npz"
MAIN = ("stage", "direct", "frozen")
TEST = ("mute", "stale", "wrong", "static", "pooled", "alone", "flip")
RIVAL = np.arange(50) % 25 // 5
ALLY = np.arange(50) % 5 + 5
SRC = np.where(np.arange(50) < 25, RIVAL, ALLY)
DST = np.where(np.arange(50) < 25, ALLY, RIVAL)


def local(z):
    return (np.arange(10)[None] + 5 * (z["killer"][:, None] < 5)) % 10


def times(z):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 96)
    _, t, i, j, g, k, hp = e.T
    delay = t - z["tick"][a]
    ok = (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (delay <= 96 - z["age"][a])
    side = i // 5 == z["killer"][a] // 5
    index = 25 * side + 5 * (np.where(side, j, i) % 5) + np.where(side, i, j) % 5
    slots = local(z)
    np.testing.assert_array_equal(slots[a[ok], SRC[index[ok]]], i[ok])
    np.testing.assert_array_equal(slots[a[ok], DST[index[ok]]], j[ok])

    def make(mask):
        use = ok & mask
        u = np.full((len(z["r"]), 50), 999)
        np.minimum.at(u, (a[use], index[use]), delay[use])
        return u

    lag = np.stack([make((k == 0) & (hp > 0)), make(k == 1)], 1)
    death = lag[:, 1]
    primary = z["killer"][:, None] % 5 + 5
    np.testing.assert_array_equal(np.where(primary == DST, death, 999).min(1), z["trade"])
    np.testing.assert_array_equal(np.where(primary == SRC, death, 999).min(1), z["second"])
    return lag


def labels(lag):
    first = lag.min(2, keepdims=True)
    same = (lag == first) & (lag < 999)
    return np.concatenate([same / same.sum(2, keepdims=True).clip(1), first == 999], axis=2).astype("f")


def bank(z):
    with np.load(BANK) as f:
        b = dict(f)
    for k in ("r", "tick", "killer"):
        np.testing.assert_array_equal(b[k], z[k])
    return b


def design(z, b, key):
    ix = z["anchor"] if key == "frozen" else slice(None)
    v = b["base"][ix]
    cue = b["cue"][ix]
    if key == "mute":
        cue = np.zeros_like(cue)
    forecast = b[key if key in ("stale", "wrong") else "fresh"][ix]
    if key == "static":
        forecast = np.zeros_like(forecast)
    if key == "flip":
        forecast = b["reverse"]
    m = b["possible"]
    meta = np.stack([z["age"] / 40, z["killer"] < 5, m.any(1).sum(1) / 5, m.any(2).sum(1) / 5], 1)
    ctx = np.broadcast_to(meta[:, None, None, :], (*m.shape, 4))
    grid = np.concatenate([v, forecast, cue, ctx], axis=3, dtype="f")
    grid *= m[..., None]
    if key == "pooled":
        grid[:, :, :, 1:-4] = grid[:, :, :, 1:-4].max(2, keepdims=True)
    if key == "alone":
        grid[:, :, :, 1:-4] *= grid[:, :, :, :1]
    assert np.isfinite(grid).all()
    return grid


def relation():
    i = SRC[:, None]
    j = DST[:, None]
    same = (i == SRC) & (j == DST)
    reverse = (i == DST) & (j == SRC)
    rel = np.select([same, reverse, j == DST, i == SRC, i == DST, j == SRC], [0, 1, 2, 3, 4, 5], 6)
    return np.vstack([rel, np.full(50, 7)])


class Duel(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 4, 0.52)
        self.base = tensor(np.array([-4.1, -5.2], "f"))[:, None]
        self.offset = torch.nn.Parameter(
            tensor(np.array([4.2, 1.7, 2.0, 0.1, 0.5, 0.0, -0.4, -7.0], "f")[None].repeat(n, 0))
        )
        self.condition = key != "direct"
        self.match = tensor(relation())
        self.index = tensor(np.arange(n))[:, None]

    def forward(self, x, live, observed=None):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 25, 2, 2).permute(0, 1, 3, 4, 2)
        mask = live.flatten(2)[:, :, None, None, :]
        score = F.pad(v.masked_fill(~mask, -90.0).flatten(3) + self.base, (0, 1))
        p = score[:, :, 0].log_softmax(-1)
        adj = F.pad(self.offset[:, self.match], (0, 1)) * float(self.condition)
        if observed is not None:
            q = score[:, :, 1] + adj[self.index, observed]
            return torch.stack([p, q.log_softmax(-1)], 2)
        hp = p.exp()
        q = (score[:, :, 1, None] + adj[:, None]).softmax(-1)
        return torch.stack([hp, (q * hp[..., None]).sum(2)], 2)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Duel(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    parent = (y[:, 0] * (1 + torch.rand_like(y[:, 0]))).argmax(-1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], parent[h])
        cost = -(l * y[h]).sum(-1)
        loss = cost[:, :, 1] + 0.7 * cost[:, :, 0]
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
        p = torch.cat([net(x[h], live[h]) for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    lag = times(z)
    actual = labels(lag)
    b = bank(z)
    possible = b["possible"]
    mask = np.tile(possible.reshape(-1, 25), 2)
    assert not ((lag < 999) & ~mask[:, None, :]).any()
    print("prior", (lag[:, 1].min(1) < lag[:, 0].min(1)).sum(), flush=True)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    y = tensor(actual)
    live = tensor(possible)
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(design(z, b, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            assert (q[:, :, :50].sum(1)[~mask] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - actual) ** 2).sum(2)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(0), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
