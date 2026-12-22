"""Aragonite. Forecast first rival kill in three competing intervals
and a subsequent trade conditional on the pair and time, versus a
direct 101-class model. Primary summed victim and trade Brier at +2s.
Pool earlier samples for training matches only. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from aragonitebank16 import OUT, development, read
from aragonitefeatures16 import A, B, blocks
from rhodonitecue16 import groups
from tanzanitenet16 import SEEDS, F, tensor, torch

FILE = OUT / "aragonitefire-fights-local.npz"
STEPS = 146
BATCH = 26
MAIN = ("race", "direct")
CONTROL = ("state", "late", "wrong", "lag", "bare", "still", "reverse", "mute", "old", "ear")
PART = ("state", "action", "gaze", "cover", "move", "reports")


def design(f, k):
    keys = dict(action="wrong", gaze="lag", move="reverse")
    if k in ("old", "ear"):
        keys["reports"] = k

    def block(key):
        a = f[key]
        if (k == "state" and key != "state") or (k, key) in [("mute", "reports"), ("still", "move"), ("bare", "cover")]:
            return torch.zeros_like(a)
        return f[k] if keys.get(key) == k else a

    return torch.cat([block(key) for key in PART], -1)


class Fight(torch.nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.first = layer(width, 32, 1.6)
        self.hidden = torch.nn.Parameter(torch.zeros(n, 1, 32, device="cuda"))
        self.output = layer(32, 8, 0.5)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 8, device="cuda"))
        self.offset = tensor(np.array([-5.0, -5.0, -4.3, -2.0, -2.0, -2.0, -4.0, -6.0], "f"))

    def forward(self, x, valid):
        h = F.silu(x.flatten(1, 2) @ self.first + self.hidden)
        raw = F.dropout(h, 0.12, self.training) @ self.output + self.bias + self.offset
        return raw.unflatten(1, (x.shape[1], 50)).masked_fill(~valid.unsqueeze(-1), -60.0)


def target(z):
    edge = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    valid = z["live"][:, A] & z["live"][:, B]
    assert not (edge & ~valid).any()
    np.testing.assert_array_equal(edge.sum(1), z["src"] >= 0)
    bucket = np.searchsorted([32, 64, 128], z["lag"])
    pick = edge[:, :, None] & (bucket[:, None, None] == np.arange(3))
    return tensor(pick.astype("f")), tensor(z["trade"].astype("f")), tensor(valid)


def loss(r, y, t, k):
    if k == "direct":
        a = r[..., 6:].flatten(-2)
        event = y.sum(-1).unsqueeze(-1) * torch.stack([1 - t, t], -1).unsqueeze(-2)
        value = F.pad(a, (0, 1)).logsumexp(-1) - (a * event.flatten(-2)).sum(-1)
    else:
        a = r[..., :3]
        trade = r[..., 3:6]
        risk = 1 - F.pad(y.sum(-2)[..., :2].cumsum(-1), (1, 0))
        mass = (F.pad(a, (0, 0, 0, 1)).logsumexp(-2) * risk).sum(-1)
        price = F.softplus(trade) - t[..., None, None] * trade
        value = mass + ((price - a) * y).sum((-1, -2))
    return value.mean(1).sum()


def decode(r, k):
    if k == "direct":
        q = F.pad(r[..., 6:].flatten(-2), (0, 1)).softmax(-1)[..., :100]
        return q.unflatten(-1, (50, 2))
    a = F.pad(r[..., :3], (0, 0, 0, 1)).softmax(-2)
    survive = F.pad(a[..., 50, :2].cumprod(-1), (1, 0), value=1)
    event = a[..., :50, :] * survive.unsqueeze(-2)
    trade = event * r[..., 3:6].sigmoid()
    return torch.stack([(event - trade).sum(-1), trade.sum(-1)], -1)


def fit(x, live, y, truth, cv, k, seed):
    tr, te = cv
    n = len(tr)
    torch.manual_seed(seed)
    model = Fight(n, x.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.009, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(x[h], live[h]), y[h], truth[h], k).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for v, p in zip(avg, model.parameters(), strict=True):
                    v.add_(p)
    model.eval()
    with torch.no_grad():
        for v, p in zip(avg, model.parameters(), strict=True):
            p.copy_(v / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        result = []
        for h in ix.split(128, 1):
            result.append(decode(model(x[h], live[h]), k))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    y, t, valid = target(z)
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k][hold] for k in ("r", "tick")}
    f = {key: tensor(v) for key, v in blocks(z)}
    print("features ready", flush=True)
    for k in MAIN + CONTROL:
        x = design(f, k)
        for s, (tr, te) in splits.items():
            if k in CONTROL and s != "strict":
                continue
            a = tr & hold if k == "late" else tr
            b = te & hold
            assert not (a & b).any()
            np.testing.assert_array_equal(b.sum(0), hold)
            start = time.monotonic()
            q = torch.stack([fit(x, valid, y, t, (a, b), k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert q.shape == (hold.sum(), 50, 2) and np.isfinite(q).all() and q.min() >= 0
            assert q.sum((1, 2)).max() <= 1.00001 and q[~valid.cpu().numpy()[hold]].max() < 1.0e-6
            digest.update(q.tobytes())
            p = np.stack([q[:, j == B].sum(1) for j in range(10)], 1)
            target_v = (z["dst"][hold, None] == np.arange(10))[:, :, None] * (
                z["trade"][hold, None, None] == np.arange(2)
            )
            delta = p - target_v
            err = (delta**2).sum((1, 2)) + delta.sum((1, 2)) ** 2
            print(s, k, round(time.monotonic() - start, 2), round(err.mean(), 7), flush=True)
            save[s + "_" + k] = p
            if k in MAIN:
                save[s + "_" + k + "_edges"] = q
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
