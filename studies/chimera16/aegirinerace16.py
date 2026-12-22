"""Aegirine. Who breaks through first and when?

Train on all eligible post-kill development clocks. Model each
victim's first gun damage source, severity, actual killer and
reply with the Riebeckite joint paths. Add five timing bins for
the first damage. Give each attacker a soft, learned penalty in
bins that precede the demo's estimate of their weapon readiness.
Pool the five unnormalized timing scores before normalizing all
paths. At inference recover the first-source distribution via
the path sum and multiply by conditional time probabilities.

Separate predicts the same timing without feeding its mass into
path logits. Plain omits timing supervision. Free has no penalty.
Stale and Peer change only that penalty. All train longer than
Riebeckite. Dead actors masked, ties split, no future shot input.
"""

import time
from hashlib import sha256

import numpy as np
from aegirinecover16 import (
    CACHE,
    SEEDS,
    augment,
    bank,
    development,
    extras,
    grid,
    groups,
    loadkit,
    pack,
    read,
    readiness,
    targets,
    tensor,
    torch,
)
from crocidolitefinish16 import F, injury

FILE = CACHE / "aegirinerace-paths-local.npz"
MAIN = ("race", "separate", "plain")
TEST = ("free", "stale", "peer")
STEPS = 480
BATCH = 48
EDGES = np.array([4, 8, 16, 32, 64])


def labels(z):
    first, lag, _ = injury(z)
    who = first[:, :, :15].reshape(-1, 10, 5, 3).sum(3)
    code = np.searchsorted(EDGES[:-1], lag)
    return who[..., None] * np.eye(5, dtype="f")[code][:, :, None]


def blocked(z, kit, key):
    loaded, delay = readiness(z, kit, key)
    available = (delay[..., None] <= EDGES) & loaded[..., None]
    away = np.concatenate([available[:, 5:], available[:, :5]], 1)
    return np.repeat((~away).reshape(-1, 2, 5, 5), 5, axis=1).astype("f")


def timed(path, u):
    wound = path[..., :10].unflatten(-1, (5, 2)).sum(-1)
    lethal = path[..., 10:60].unflatten(-1, (5, 10)).sum(-1)
    return (wound + lethal)[..., None] * u


class Race(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 24, 0.45)
        self.base = tensor(np.array([-1.0, -1.75, -0.55], "f"))
        self.same = tensor(np.eye(5, dtype="f"))
        self.penalty = torch.nn.Parameter(tensor(np.tile(np.array([1.6, 1.6, 1.2, 0.7, 0.2], "f"), (n, 1, 1, 1, 1))))
        self.key = key

    def forward(self, x, live, mask):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 12)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (z[..., 0] - 3.8).masked_fill(~live, -90.0)
        timer = z[..., 7:] - self.penalty * mask * float(self.key != "free")
        if self.key not in ("plain", "separate"):
            raw = raw + timer.logsumexp(-1) - 1.609438
        scores = raw[..., None] + z[..., 1:4] + self.base
        reply = F.pad((z[..., 6] - 1.7).unsqueeze(-1), (1, 0))
        to = z[..., 4].masked_fill(~live, -90.0)
        route = to[..., None, :] + self.same * (3.5 + z[..., 5])[..., None, :]
        path = scores[..., 2, None, None] + route[..., None] - 3.5 + reply.unsqueeze(3)
        p = F.pad(torch.cat([scores[..., :2].flatten(3), path.flatten(3)], 3), (0, 1)).log_softmax(-1)
        return p, timer.log_softmax(-1)


def fit(x, live, mask, y, clock, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Race(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l, u = net(x[h], live[h], mask[h])
        loss = -(l * y[h]).sum()
        if key != "plain":
            loss = loss - (u * clock[h]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, p in zip(avg, net.parameters(), strict=True):
                    a.add_(p)
    net.eval()
    with torch.no_grad():
        for a, p in zip(avg, net.parameters(), strict=True):
            p.copy_(a / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        pred = []
        for h in ix.split(32, 1):
            l, u = net(x[h], live[h], mask[h])
            p = l.exp()
            pred.append(torch.cat([p, timed(p, u.exp()).flatten(3)], 3))
        p = torch.cat(pred, 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    y = targets(z)[0]
    clock = labels(z)
    actual = pack(y)[:, :, :21]
    b = bank(z)
    kit = loadkit(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    m = z["dt"] == 16
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    original = grid(z, b, "flat", extras(z, b))
    x = tensor(np.concatenate([original, augment(z, b, "kit", kit)], 3))
    y = tensor(y)
    t = tensor(clock)
    for key in MAIN + TEST:
        block = tensor(blocked(z, kit, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = (
                torch.stack([fit(x, live, block, y, t, tr, te & m[None], key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            q = pack(v[:, :, :61])
            p = q[:, :, :21]
            first = v[:, :, 61:]
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            np.testing.assert_allclose(first.sum(2) + p[:, :, 20], 1, atol=2e-6)
            assert (p[:, :, :20].reshape(-1, 10, 2, 5, 2).sum((2, 4))[~mask[m]] < 1e-6).all()
            digest.update(v.tobytes())
            save[s + "_" + key] = q
            if key != "plain":
                save[s + "_time_" + key] = first.reshape(-1, 10, 5, 5)
            cost = ((p - actual[m]) ** 2).sum((1, 2))
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                cost.mean(),
                ((first - clock[m].reshape(-1, 10, 25)) ** 2).sum((1, 2)).mean(),
                flush=True,
            )
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
