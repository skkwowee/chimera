"""Anglesite. Who will next pick up C4, and who will plant by 20s?

One joint distribution over neither, plant without pickup by each T,
or first pickup (by five seconds or later) by each T followed by no
plant, the same player planting, or a teammate planting. A separate
teammate distribution resolves that rare last path. Compare to
direct six-way predictions with identical shared player inputs. The
loss also estimates whether the C4 will be dropped, and T win. Report
both training tasks under matched schedules and draws. The main test
is strict first-pickup identity including the no-pickup option.
"""

import time
from hashlib import sha256

import numpy as np
from anglesitebank16 import design, load
from orpimentbank16 import OUT
from rhodonitecue16 import development, groups
from tanzanitenet16 import SEEDS, F, tensor, torch

FILE = OUT / "anglesitefire-replay-local.npz"
STEPS = 200
BATCH = 48
MAIN = ("joint", "direct")
TEST = ("current", "still", "back", "shift", "wrong", "lost", "blind", "mute", "ear")


def targets(z):
    a, b, drop, _, t, k = z["future"].T[:6]
    pickup = t <= 1280
    plant = a <= 1280
    actor = np.where(pickup, k, b)
    slot = np.arange(5) == actor[:, None]
    role = np.where(pickup, 1 + (t > 320) * 3 + plant * (1 + (k != b).astype(int)), 0)
    state = slot[:, :, None] * (role[:, None, None] == np.arange(7)) * (pickup | plant)[:, None, None]
    for ok, who in [(pickup, k), (plant, b)]:
        assert (who[ok] >= 0).all() and (who[ok] < 5).all() and z["live"][ok, who[ok]].all()
    np.testing.assert_array_equal(plant, z["case"] == 0)
    q = np.eye(6)[np.where(pickup, k, 5)]
    p = np.eye(6)[np.where(plant, b, 5)]
    return np.c_[state.reshape(len(t), 35), q, p, drop <= 1280, z["win"]].astype("f")


class Roles(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def layer(a, b, t):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (t / a**0.5))

        self.input = layer(d, 48, 1.0)
        self.output = layer(48, 12, 0.35)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 12, device="cuda"))
        self.alternate = tensor(np.isin(np.arange(7), [3, 6]))
        self.offset = tensor(np.array([-3.0, -3.6, -4.8, -7.0, -3.6, -5.0, -7.0, 0.0, -2.7, -2.5, -1.0, 0.0], "f"))

    def forward(self, x, live):
        h = F.dropout(F.silu(x.flatten(1, -2) @ self.input), 0.18, self.training)
        r = h @ self.output + self.bias + self.offset
        r = r.reshape(*x.shape[:-1], 12)
        score = r[..., :10].masked_fill(~live.unsqueeze(-1), -50.0)
        # With a sole survivor no different T can plant after a pickup.
        rare = (live.sum(-1) < 2)[..., None, None] & self.alternate
        event = F.pad(score[..., :7].masked_fill(rare, -50.0).flatten(-2), (0, 1))
        other = score[..., 7].unsqueeze(-2).expand(*score.shape[:-1], 5)
        other = other.masked_fill(torch.eye(5, dtype=torch.bool, device="cuda"), -75.0)
        direct = F.pad(score[..., 8:10].transpose(-1, -2), (0, 1))
        return event, other, direct, r[..., 10:].mean(-2)


def loss(out, y, k):
    event, other, direct, final = out
    cost = (F.softplus(final) - final * y[..., 47:]).sum(-1) * 0.32
    simple = -(direct.log_softmax(-1) * y[..., 35:47].unflatten(-1, (2, 6))).sum((-2, -1))
    if k == "direct":
        return (cost + simple).mean(1).sum()
    target = y[..., :35]
    alt = target.unflatten(-1, (5, 7))
    next_actor = alt[..., 3] + alt[..., 6]
    resolve = (other.log_softmax(-1) * y[..., 41:46].unsqueeze(-2)).sum(-1)
    joint = event.logsumexp(-1) - (target * event[..., :35]).sum(-1) - (resolve * next_actor).sum(-1)
    return (cost + joint + 0.18 * simple).mean(1).sum()


def decode(out, k):
    event, other, direct, final = out
    p = event.softmax(-1)[..., :35].unflatten(-1, (5, 7))
    pickup = p[..., 1:].sum(-1)
    plant = p[..., 0] + p[..., 2] + p[..., 5] + (other.softmax(-1) * (p[..., 3] + p[..., 6]).unsqueeze(-1)).sum(-2)
    if k == "direct":
        pickup, plant = direct.softmax(-1)[..., :5].unbind(-2)
    early = p[..., 1:4].sum(-1)
    convert = p[..., 2] + p[..., 5]
    return torch.cat([pickup, plant, early, convert, final.sigmoid()], -1)


def fit(x, live, y, truth, cv, k, seed):
    tr, te = cv
    n = len(tr)
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    torch.manual_seed(seed)
    model = Roles(n, x.shape[-1])
    use = tensor(tr.astype("f"))
    use = use / use.sum(1, keepdim=True)
    train = x[torch.arange(len(x), device="cuda"), truth]
    mu = use @ train.mean(1)
    inv = ((use @ train.square().mean(1) - mu.square()).clamp_min(0.025**2)).rsqrt()

    def normalize(a):
        return ((a - mu[:, None, None]) * inv[:, None, None]).clamp(-4, 4)

    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(normalize(train[h]), live[h]), y[h], k).backward()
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
        for h in ix.split(32, 1):
            raw = model(normalize(x[h].flatten(1, 2)), live[h].repeat_interleave(16, 1))
            result.append(decode(raw, k).unflatten(1, (h.shape[1], 16)))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = load()
    y = tensor(targets(z))
    truth = tensor(z["truth"])
    live = tensor(z["live"][:, :5].copy())
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k] for k in ("r", "tick")}
    for k in MAIN + TEST:
        x = tensor(design(z, k))
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            start = time.monotonic()
            q = torch.stack([fit(x, live, y, truth, cv, k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert q.shape == (len(x), 16, 22) and np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            digest.update(q.tobytes())
            p = (q * z[s][:, :, None]).sum(1)
            for j in (0, 5):
                assert (p[:, j : j + 5].sum(1) < 1.00001).all()
                assert p[:, j : j + 5][~z["live"][:, :5]].max() < 1.0e-6
            plant = q[:, :, 5:10].sum(2)
            save[s + "_" + k] = p if k != "direct" else np.c_[p[:, :10], p[:, 20:]]
            if k in MAIN:
                save[s + "_" + k + "_plant"] = plant
            err = ((p[:, 5:10].sum(1) - (z["case"] == 0)) ** 2).mean()
            print(s, k, round(time.monotonic() - start, 2), round(err, 7), flush=True)
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
