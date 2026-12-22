"""Lepidocrocite. Do two teammates compete for one shooter's attention?

Fit the per-player Tempo network and train a separate association
model for each living teammate pair from detached logits. For each
of nine pairs of injury classes, compute the chance that the two
first sources coincide conditional on those two classes under
independent predictions. Estimate symmetric offsets in the joint
table, using that overlap as a covariate. Compare to an intercept
and to the mean overlap with the second distribution shifted one
slot in either direction. Shift can map to a dead slot. Auxiliary
gradients never update the first-source model. All fits confined
to the training part of each development split.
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
    read,
    tensor,
    torch,
)
from akaganeitetempo16 import extras
from lepidocrociteopponent16 import Opponents, grid

FILE = CACHE / "lepidocrociteally-common-local.npz"
MAIN = ("common", "constant")
TEST = ("shift",)
A, B = np.triu_indices(5, 1)
LEFT = np.r_[A, A + 5]
RIGHT = np.r_[B, B + 5]


class Allies(Opponents):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        del self.dep
        self.slope = torch.nn.Parameter(torch.zeros_like(self.const))
        self.left = tensor(LEFT)
        self.right = tensor(RIGHT)

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 4)
        both = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (both[..., 0] - 3.8).masked_fill(~live, -90.0)
        scores = raw[..., None] + both[..., 1:] + self.base
        actor = F.pad(scores.flatten(3), (0, 1)).log_softmax(-1)
        scores = scores.detach()
        level = F.pad(scores.logsumexp(3), (1, 0))
        shares = scores.softmax(3)
        x1 = shares[:, :, self.left]
        x2 = shares[:, :, self.right]
        if self.key == "shift":
            x2 = (x2.roll(1, 3) + x2.roll(-1, 3)) / 2
        overlap = (x1[:, :, :, :, :, None] * x2[:, :, :, :, None, :]).sum(3)

        def symmetric(p):
            u = p.view(n, 1, 1, 3, 3)
            return u + u.transpose(-1, -2)

        cross = symmetric(self.const) + symmetric(self.slope) * overlap * float(self.key != "constant")
        table = level[:, :, self.left, :, None] + level[:, :, self.right, None, :] + F.pad(cross, (1, 0, 1, 0))
        return actor, table.flatten(-2).log_softmax(-1), cross


def fit(x, live, y, joint, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Allies(len(tr), x.shape[-1], key)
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
        ok = m.any(3)
        cost = (pair * ok[:, :, LEFT] * ok[:, :, RIGHT]).sum(2)
        penalty = interaction.square().mean((2, 3, 4))
        loss = person + 0.24 * cost + 0.003 * penalty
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
    joint = tensor(4 * level[:, LEFT] + level[:, RIGHT])
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    for key in MAIN + TEST:
        x = tensor(grid(z, b, "context", extra))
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
