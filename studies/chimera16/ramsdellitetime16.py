"""Ramsdellite. When does the first responding rival fire, hit or trade?

From Hausmannite's zero, 125, 250 and 500 ms clocks forecast each
next event by the initial kill +96 ticks. Divide the remaining time
into six 16-tick intervals, shortening or masking the tail as needed.
For each event, compete over five rival slots and no event in the
interval. Hazards integrate interval survival before averaging seeds.
Direct uses a single normalization over the same 31 possibilities.
Compare with no auxiliary tasks, anonymous reports removed and old
positions. No event is forced to occur, even if the round ends early.

Next fire means any gunshot by a living rival. Next hit means gun HP
dealt to the killer by one of those rivals. Tied first actions share
credit. The trade target remains the enemy gun death of the killer.
The three marginals need not agree on identity or order. Development
only. Sight and sound are demo estimates for spectator forecasts.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitebank16 import window
from hausmannitebank16 import OUT
from hausmannitegate16 import CACHE, SEEDS, F, development, features, groups, read, tensor, torch

FILE = CACHE / "ramsdellitetime-hazard-local.npz"
MAIN = ("period", "direct", "trade")
TEST = ("frozen", "muted", "previous", "swapped", "lines", "isolated", "early", "plain")
BATCH = 36
STEPS = 280


def next_events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 96)
    _, t, i, j, gun, k, h = e.T
    delay = t - z["tick"][a]
    shooter = z["killer"][a]
    live = (i >= 0) & (i // 5 != shooter // 5) & (gun == 1) & (delay <= 96 - z["age"][a])
    live &= z["live"][a, i % 5]

    def earliest(ok):
        clocks = np.full((len(z["r"]), 5), 999)
        np.minimum.at(clocks, (a[ok], i[ok] % 5), delay[ok])
        return clocks

    fire = earliest(live & (k == 2))
    hit = earliest(live & (j == shooter) & (k == 0) & (h > 0))
    trade = earliest(live & (j == shooter) & (k == 1))
    np.testing.assert_array_equal(trade.min(1), z["trade"])
    np.testing.assert_array_equal(np.where(z["trade"] < 999, trade.argmin(1), 5), z["trader"])
    return np.stack([fire, hit, trade], 1)


def truth(times):
    first = times.min(2)
    p = (times == first[:, :, None]) & (times < 999)
    weights = p / p.sum(2, keepdims=True).clip(1)
    band = (first[:, :, None] - 1) // 16 == np.arange(6)
    a = (band[:, :, :, None] * weights[:, :, None]).reshape(len(times), 3, 30)
    return np.concatenate([a, (first == 999)[:, :, None]], 2).astype("f")


class Clock(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.encode = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.head = layer(48, 21, 0.38)
        self.scale = tensor(np.array([-2.5, -4.0, -4.6], "f"))[:, None, None]

    def forward(self, x, live, span):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.encode + self.bias), 0.16, self.training)
        v = (h @ self.head).view(n, t, 5, 3, 7).permute(0, 1, 3, 4, 2)
        raw = v[:, :, :, :1] + self.scale
        u = raw.expand(-1, -1, -1, 6, -1) if self.key == "plain" else raw + v[:, :, :, 1:]
        u = (u + span[:, :, None, :, None]).masked_fill(~live[:, :, None, None, :], -90.0)
        if self.key == "direct":
            return F.pad(u.flatten(3), (0, 1)).log_softmax(-1)
        hazard = F.pad(u, (0, 1)).log_softmax(-1)
        wait = hazard[..., 5].cumsum(-1)
        before = F.pad(wait[..., :5], (1, 0))
        return torch.cat([(before[..., None] + hazard[..., :5]).flatten(3), wait[..., 5:6]], 3)


def fit(x, live, span, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Clock(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], span[h])
        cost = -(l * y[h]).sum(-1)
        aux = 0 if key == "trade" else 0.35
        loss = cost[:, :, 2] + aux * cost[:, :, :2].sum(2)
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
        p = torch.cat([net(x[h], live[h], span[h]).exp() for h in ix.split(70, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    target = truth(next_events(z))
    span = ((96 - z["age"][:, None]) / 16 - np.arange(6)).clip(0, 1)
    assert (target[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 3))[span == 0] == 0).all()
    weights = tensor(np.where(span > 0, np.log(span.clip(0.001)), -90.0).astype("f"))
    y = tensor(target)
    live = tensor(z["live"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(features(z, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            a = tr if key != "early" else tr & (z["dt"] == 0)
            q = torch.stack([fit(x, live, weights, y, a, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            slots = q[:, :, :30].reshape(len(span), 3, 6, 5).sum((1, 2))
            assert (slots[~z["live"]] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q if key != "trade" else q[:, 2:3].copy()
            cost = ((q - target) ** 2).sum(2)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(0), flush=True)
        del x
    CACHE.mkdir(exist_ok=True, parents=True)
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
