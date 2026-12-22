"""Ferberite. Can a first casualty forecast help price the whole fight?

A role is a gun trade of the original killer, the gun death of a
teammate of that killer, a further kill by the killer, or a kill by
another teammate. Score all four bits jointly through the original
kill +96 ticks. An outcome counts even if another gun death happened
before it. A cell is a pair of living opponents. Aggregate over pairs
for each role with a shared encoder, then fit the 16 outcomes with
role interactions. Allow multiple roles, respecting numbers alive.
A single role cannot record multiplicity.

Stage conditions on the role of the first casualty. Random conditions
on a random occupied role instead. If no loss is forecast, only the
empty set is legal. At test average the conditional distributions with
the predicted role probabilities. Multi trains the same two predictions
without conditioning. Direct only uses the final outcomes. Fit with
overlapping clips from development games. No claim of cause or intent.
"""

import time
from hashlib import sha256

import numpy as np
from ferberiteduel16 import (
    ALLY,
    BATCH,
    CACHE,
    SEEDS,
    STEPS,
    F,
    bank,
    design,
    development,
    groups,
    read,
    tensor,
    times,
    torch,
)

FILE = CACHE / "ferberiteroles-four-local.npz"
MAIN = ("stage", "multi", "direct", "random")
TEST = ("pooled", "mute", "wrong", "stale", "alone")
BITS = ((np.arange(16)[:, None] >> np.arange(4)) & 1).astype("f")
CROSS = BITS[:, [0, 0, 0, 1, 1, 2]] * BITS[:, [1, 2, 3, 2, 3, 3]]


def roles(z):
    k = z["killer"][:, None] % 5 + 5
    return 2 * (np.arange(50)[None] >= 25) + (ALLY[None] != k)


def targets(z, lag):
    code = roles(z)
    deadline = np.stack([np.where(code == j, lag[:, 1], 999).min(1) for j in range(4)], 1)
    idx = ((deadline < 999) * (1 << np.arange(4))).sum(1)
    np.testing.assert_array_equal(deadline[:, 0], z["trade"])
    np.testing.assert_array_equal(deadline[:, 2], z["second"])
    ally = (z["state"][:, :, 5] > 0) & (np.arange(10)[None] // 5 == z["killer"][:, None] // 5)
    legal = ((BITS[:, 1] + BITS[:, 3]) == 0) | (ally.sum(1)[:, None] > 1)
    legal &= (BITS[:, 2] + BITS[:, 3]) <= z["live"].sum(1)[:, None]
    assert legal[np.arange(len(idx)), idx].all()
    return idx, deadline, legal


class Exchange(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def weight(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = weight(width, 40, 1.58)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = weight(40, 6, 0.47)
        self.param = torch.nn.Parameter(torch.zeros(n, 1, 6, device="cuda"))
        self.bits = tensor(BITS.T.copy())
        self.cross = tensor(CROSS.T.copy())
        self.illegal = tensor(~np.vstack([BITS.T, np.arange(16) == 0]).astype(bool))

    def forward(self, x, valid, legal):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        u = (h @ self.out).view(n, t, 25, 2, 3).permute(0, 1, 3, 2, 4)
        v = u.reshape(n, t, 2, 25, 3).unsqueeze(3).masked_fill(~valid.unsqueeze(-1), -80.0)
        risk = v.logsumexp(4).flatten(2, 3)
        first = F.pad(risk[:, :, :, 0] - 4.6, (0, 1))
        main = risk[:, :, :, 1] - 4.6
        # Per-role summaries for co-occurrence.
        effect = risk[:, :, :, 2].clip(-4, 4)
        left, right, second, peer = effect.unbind(-1)
        pair = torch.stack([left + right, left + second, left + peer, right + second, right + peer, second + peer], -1)
        score = main @ self.bits + (0.18 * pair + self.param) @ self.cross
        return first, score.masked_fill(~legal, -90.0)

    def predict(self, x, valid, legal):
        raw, v = self.forward(x, valid, legal)
        p = raw.softmax(-1)
        if self.key in ("direct", "multi"):
            end = v.softmax(-1)
        else:
            cond = v.unsqueeze(2).masked_fill(self.illegal, -torch.inf).softmax(-1)
            end = (p[..., None] * cond).sum(2)
        return torch.cat([end, p], 2)


def fit(x, valid, legal, idx, lag, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Exchange(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    ranked = (lag if key != "random" else (lag == 999) * 999) + rng.random(lag.shape)
    parent = tensor(np.where(lag.min(1) == 999, 4, ranked.argmin(1)))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        raw, v = net(x[h], valid[h], legal[h])
        a = parent[h]
        if key not in ("direct", "multi"):
            v = v.masked_fill(net.illegal[a], -torch.inf)
        first = F.cross_entropy(raw.flatten(0, 1), a.flatten(), reduction="sum")
        full = F.cross_entropy(v.flatten(0, 1), idx[h].flatten(), reduction="sum")
        loss = full + first * (0.0 if key == "direct" else 1.0)
        (loss / BATCH).backward()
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
        p = torch.cat([net.predict(x[h], valid[h], legal[h]) for h in ix.split(44, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, lag, possible = targets(z, times(z))
    b = bank(z)
    killer = b["base"][..., 0].reshape(-1, 25) > 0
    mask = b["possible"].reshape(-1, 25)
    valid = tensor(np.stack([killer, ~killer], 1)[:, None] & mask[:, None, None])
    legal = tensor(possible)
    y = tensor(idx)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(design(z, b, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, valid, legal, y, lag, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q[:, :16].sum(1), 1, atol=2e-6)
            np.testing.assert_allclose(q[:, 16:].sum(1), 1, atol=2e-6)
            assert (q[:, :16][~possible] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q[:, :16].copy() if key in ("direct", "random") else q
            cost = ((q[:, :16] - np.eye(16)[idx]) ** 2).sum(1)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
