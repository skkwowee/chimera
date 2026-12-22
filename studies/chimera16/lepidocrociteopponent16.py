"""Lepidocrocite. Learn associations between the fates of opponents.

Retain the Akaganeite risk set, deadline, feature grid and per-person
targets. For each living cross-team pair forecast 16 combinations
of no damage, light, heavy, and gun death. Summed loss includes the
two first-source predictions and a joint table scored once per
living pair. Marginal logits pool risks over all five opponents.
Learn nine association parameters per pair, with no gun damage as
the reference category on each axis. Keep the learned log odds
ratios separate from the per-player probabilities so the team
test can hold the prior Tempo forecasts exactly fixed.

Constant learns one table per training fold. Binary keeps only the
death-death interaction. Product removes association terms. Other
controls change the projections, activity or competition inputs.
Three-seed average in log odds ratio space. No future branches or
validation games in training. Development spectator probes only.
"""

import time
from hashlib import sha256

import numpy as np
from akaganeiteinjury16 import (
    BATCH,
    CACHE,
    SEEDS,
    STEPS,
    F,
    bank,
    development,
    groups,
    injury,
    inputs,
    read,
    tensor,
    torch,
)
from akaganeitetempo16 import extras, features

FILE = CACHE / "lepidocrociteopponent-pairs-local.npz"
MAIN = ("context", "constant", "binary")
TEST = ("product", "wrong", "stale", "mute", "empty", "borrow")


def grid(z, b, key, extra):
    mode = key if key in ("wrong", "stale", "mute", "empty", "borrow") else "direct"
    pulse = "borrowed" if key == "borrow" else "tempo"
    x = features(z, b, pulse, inputs(z, b, mode), extra)
    if key == "mute":
        # Tempo's final extra 40 columns have two blocks of 16
        # activity features followed by eight line changes.
        x[..., -26:-24] = 0
        x[..., -10:-8] = 0
    return x


class Opponents(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 8, 0.45)
        self.dep = layer(40, 9, 0.12)
        self.const = torch.nn.Parameter(torch.zeros(n, 1, 9, device="cuda"))
        self.base = tensor(np.array([-1.0, -1.75, -0.55], "f"))
        self.key = key
        self.mask = tensor(np.array([0.0] * 8 + [1.0], "f") if key == "binary" else np.ones(9, "f"))

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 4)
        both = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (both[..., 0] - 3.8).masked_fill(~live, -90.0)
        scores = raw[..., None] + both[..., 1:] + self.base
        actor = F.pad(scores.flatten(3), (0, 1)).log_softmax(-1)
        level = F.pad(scores.logsumexp(3), (1, 0))
        cross = ((h @ self.dep) * float(self.key not in ("constant", "product")) + self.const) * self.mask
        cross = cross.view(n, t, 5, 5, 3, 3) * float(self.key != "product")
        table = level[:, :, :5, None, :, None] + level[:, :, None, 5:, None, :] + F.pad(cross, (1, 0, 1, 0))
        return actor, table.flatten(-2).log_softmax(-1), cross

    def predict(self, x, live):
        p, _, cross = self.forward(x, live)
        return torch.cat([p.exp().flatten(2), cross.flatten(2)], 2)


def fit(x, live, y, joint, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Opponents(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        m = live[h]
        p, q, interaction = net(x[h], m)
        person = -(p * y[h]).sum((2, 3))
        pair = -q.gather(-1, joint[h].unsqueeze(-1)).squeeze(-1)
        cost = (pair * m[:, :, :5]).sum((2, 3))
        penalty = interaction.square().mean((2, 3, 4, 5))
        loss = 0.55 * person + 0.24 * cost + 0.003 * penalty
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
        p = torch.cat([net.predict(x[h], live[h]) for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    actual, _, _ = injury(z)
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    y = tensor(actual)
    live = tensor(mask)
    level = np.concatenate([actual[:, :, 15:], actual[:, :, :15].reshape(-1, 10, 5, 3).sum(2)], 2).argmax(2)
    joint = tensor(4 * level[:, :5, None] + level[:, None, 5:])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    for key in MAIN + TEST:
        x = tensor(grid(z, b, key, extra))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, joint, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            p = q[:, :160].reshape(-1, 10, 16)
            np.testing.assert_allclose(p.sum(2), 1, atol=2e-6)
            assert np.isfinite(q).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            h = z["dt"] == 16
            cost = ((p - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[h].mean(), q[h, -1].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
