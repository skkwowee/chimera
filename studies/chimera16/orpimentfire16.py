"""Orpiment. GPU competing risks of a plant or round ending.

Predict the first event by 2, 5, 10 and 20 s. The four events are a
plant, T elimination win, CT elimination win or other CT preplant win.
All T preplant wins here ended with no CT alive. Include an open
branch if none occurs by 20 s. A conditional T win head follows each
plant interval and the open branch. Endings already determine the win.
Compare a direct model with identical inputs, architecture and training
duration and a joint softmax over time and event. All refits use the
same preceding 16-state forecast. Primary strict 20 s plant Brier
versus direct. Development only. Inference integrates the forecasts
within each seed, enumerating survival scenarios rather than choosing
the realized one. Fixed clock +250 ms from the original wound.
"""

import time
from hashlib import sha256

import numpy as np
from orpimentbank16 import BINS, OUT, read
from orpimentfeatures16 import design
from rhodonitecue16 import development, groups
from tanzanitenet16 import SEEDS, F, tensor, torch

MAIN = ("race", "direct", "current", "flat")
TEST = ("static", "back", "shift", "mirror", "wrong", "noc4", "blank", "audio", "mute", "wrong_ear", "single")
FILE = OUT / "orpimentfire-replay-local.npz"
STEPS = 210
BATCH = 48


class Clock(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def weight(a, b, t=1):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (t / a**0.5))

        self.input = weight(d, 32)
        self.output = weight(32, 28, 0.36)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 28, device="cuda"))
        self.offset = tensor(
            np.array(
                [
                    -3.8,
                    -4,
                    -2.4,
                    -6,
                    -3.4,
                    -4,
                    -2.8,
                    -6,
                    -2.6,
                    -4,
                    -2.6,
                    -6,
                    -2,
                    -3.5,
                    -2.4,
                    -6,
                    0.5,
                    0.5,
                    0.5,
                    0.5,
                    0.0,
                    -0.55,
                    -1.8,
                    -0.55,
                    -3.0,
                    0.0,
                    -0.8,
                    0.0,
                ],
                "f",
            )
        )

    def forward(self, x):
        h = F.dropout(F.silu(x @ self.input), 0.22, self.training)
        return h @ self.output + self.bias + self.offset


def target(z):
    case = np.eye(5)[z["case"]]
    time = np.searchsorted(BINS, z["clock"])[:, None] == np.arange(4)
    event = time[:, :, None] * case[:, None, :4]
    assert (event.sum((1, 2)) == 1 - case[:, 4]).all()
    return tensor(np.c_[event.reshape(len(time), 16), case, z["win"]].astype("f"))


def loss(r, y, k):
    event = y[..., :16].unflatten(-1, (4, 4))
    cause = y[..., 16:21]
    win = y[..., 21:22]
    t = r[..., :16].unflatten(-1, (4, 4))
    j = r[..., 16:21]
    d = r[..., 21:26]
    b = r[..., 26:28]
    binary = F.softplus(b) - b * torch.cat([cause[..., :1], win], -1)
    direct = -(d.log_softmax(-1) * cause).sum(-1) + binary.sum(-1)
    if k == "single":
        return binary.sum(-1).mean(1).sum()
    if k == "direct":
        return direct.mean(1).sum()
    if k == "flat":
        mass = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        u = event.sum(-1)
        mass = (F.pad(t, (0, 1)).logsumexp(-1) * (1 - u.cumsum(-1) + u)).sum(-1)
    race = mass - (t * event).sum((2, 3))
    risk = torch.cat([event[..., 0], cause[..., 4:]], -1)
    decide = ((F.softplus(j) - win * j) * risk).sum(-1)
    return (race + decide + 0.35 * direct).mean(1).sum()


def decode(r, k):
    t = r[..., :16].unflatten(-1, (4, 4))
    if k == "flat":
        p = F.pad(r[..., :16], (0, 1)).softmax(-1)
    else:
        h = F.pad(t, (0, 1)).softmax(-1)
        tail = h[..., 4].cumprod(-1)
        a = h[..., :4] * F.pad(tail[..., :3], (1, 0), value=1).unsqueeze(-1)
        p = torch.cat([a.flatten(-2), tail[..., 3:]], -1)
    a = p[..., :16].unflatten(-1, (4, 4))
    cause = torch.cat([a.sum(-2), p[..., 16:]], -1)
    risk = torch.cat([a[..., 0], p[..., 16:]], -1)
    decide = (risk * r[..., 16:21].sigmoid()).sum(-1, keepdim=True)
    win = cause[..., 1:2] + decide
    return torch.cat([cause, win, p[..., :16], r[..., 21:26].softmax(-1), r[..., 26:28].sigmoid()], -1)


def fit(x, y, truth, law, cv, k, seed):
    tr, te = cv
    n = len(tr)
    assert not (tr & te).any() and (te.sum(0) == 1).all()
    torch.manual_seed(seed)
    model = Clock(n, x.shape[-1])
    use = tensor(tr.astype("f"))
    use = use / use.sum(1, keepdim=True)
    train = x[torch.arange(len(x), device="cuda"), truth]
    mu = use @ train
    inv = ((use @ train.square() - mu.square()).clamp_min(0.025**2)).rsqrt()

    def normalize(a):
        return ((a - mu[:, None]) * inv[:, None]).clamp(-4, 4)

    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(normalize(train[h])), y[h], k).backward()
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
            raw = model(normalize(x[h].flatten(1, 2))).unflatten(1, (h.shape[1], 16))
            values = decode(raw, k)
            result.append((values * law[h].unsqueeze(-1)).sum(2))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    y = target(z)
    t = tensor(z["truth"])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k] for k in ("r", "tick")}
    for k in MAIN + TEST:
        x = tensor(design(z, k))
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            start = time.monotonic()
            law = tensor(z[s].astype("f"))
            q = torch.stack([fit(x, y, t, law, cv, k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert q.shape == (len(x), 29) and np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            for j in [0, 22]:
                np.testing.assert_allclose(q[:, j : j + 5].sum(1), 1, atol=2e-6)
            assert (q[:, 5] + 1.0e-6 >= q[:, 1]).all() and (q[:, 5] + q[:, 2:4].sum(1) <= 1.00001).all()
            digest.update(q.tobytes())
            binary = q[:, 27:29] if k in ("direct", "single") else q[:, [0, 5]]
            err = ((binary - np.c_[z["case"] == 0, z["win"]]) ** 2).mean(0)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, err, flush=True)
            save[s + "_" + k] = q
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
