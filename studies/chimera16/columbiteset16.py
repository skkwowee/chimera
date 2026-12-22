"""Columbite. Test whether two teammates face the same danger.

Tantalite's exact five-second set score, adding potentials between
allies who share an opponent. The same adversary can tie together
the fates of multiple people. Use a low rank bilinear form on the
two rival lanes and add over live opponents. Mask impossible losses.
Common against Solo has equal parameterization except that term.
Pool breaks the alignment between opposing lanes using the opponent
average. Compare input and training duration controls. All held
predictions integrate every set before any comparison to outcomes.
Development only.
"""

import time
from hashlib import sha256

import numpy as np
from tantaliteset16 import (
    BITS,
    OUT,
    PRICE,
    SEEDS,
    A,
    B,
    F,
    collapse,
    design,
    development,
    features,
    gather,
    groups,
    labels,
    read,
    tensor,
    torch,
)

FILE = OUT / "columbiteset-joint-local.npz"
I, J = np.triu_indices(5, 1)
L = np.r_[I, I + 5]
R = np.r_[J, J + 5]
BASE = ("common", "solo", "pool", "long")
TEST = ("rewind", "swapped", "mute", "ear", "wrong", "path", "late", "extended")
BATCH = 24


class Rival(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()
        self.key = key

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.pair = layer(width, 40, 1.5)
        self.read = layer(40, 2, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.ally = layer(40, 6, 0.35)
        self.slot = tensor(np.c_[BITS, BITS[:, A[:25]] * BITS[:, B[:25]]].T.copy())
        allies = BITS.reshape(-1, 2, 5)
        self.team = tensor(
            ((allies[:, :, :, None] * allies[:, :, None, :]) * (1 - np.eye(5, dtype="f"))).reshape(1024, -1).T.copy()
        )

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 2) @ self.pair + self.bias), 0.14, self.training)
        v = (h @ self.read).view(n, t, 2, 5, 5, 2)
        a = live.view(n, t, 2, 5)
        ok = a[..., None] & a.flip(2).unsqueeze(-2)
        single = v[..., 0].masked_fill(~ok, -80.0).logsumexp(-1).flatten(2) - 3.1
        both = (v[:, :, 0, :, :, 1] + v[:, :, 1, :, :, 1].transpose(-2, -1)) * 0.5
        score = torch.cat([single, both.flatten(2)], -1) @ self.slot
        left, right = ((h @ self.ally).view(n, t, 2, 5, 5, 6).tanh() * ok[..., None]).chunk(2, -1)
        if self.key == "pool":
            right = right.sum(-2, keepdim=True) / ok.sum(-1, keepdim=True).clamp_min(1)[..., None]
            right = right.expand_as(left)
        u = left.flatten(-2) @ right.flatten(-2).transpose(-1, -2)
        scale = 0.0 if self.key in ("solo", "extended") else 0.17
        return score + scale * (u.flatten(2) @ self.team)


def fit(x, live, truth, tr, te, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    STEPS = 348 if key in ("long", "extended") else 174
    model = Rival(len(tr), x.shape[-1], key)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.24, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits = model(x[h], live[h])
        cost = F.cross_entropy(logits.flatten(0, 1), truth[h].flatten(), reduction="sum") / BATCH
        cost.backward()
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
        for h in ix.split(80, 1):
            result.append(model(x[h], live[h]).softmax(-1))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def summary(q, p, y, live):
    torch.backends.cuda.matmul.allow_tf32 = False
    out = collapse(q, p)
    allies = (q @ tensor(BITS[:, L] * BITS[:, R])).cpu().numpy()
    assert np.isfinite(out).all() and np.isfinite(allies).all()
    np.testing.assert_allclose(out[:, :36].sum(1), 1, atol=2.0e-6)
    assert (out[:, 36:46][~live] < 1.0e-6).all()
    true = q[torch.arange(len(q), device="cuda"), y]
    score = ((q * q).sum(1) + 1 - 2 * true).cpu().numpy()
    cross = -true.clamp_min(1.0e-25).log().cpu().numpy()
    torch.backends.cuda.matmul.allow_tf32 = True
    return np.c_[out, score, cross, allies]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    idx, _ = labels(z)
    truth = tensor(idx)
    live = tensor(z["live"])
    hold = z["age"] == 128
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k][hold] for k in ("r", "tick")}
    prices = {s: gather(PRICE, save, s) for s in splits}
    digest = sha256()
    f = {k: tensor(a) for k, a in features(z)}
    for key in BASE + TEST:
        x = design(f, key)
        for s, (tr, take) in splits.items():
            if s != "strict" and key not in BASE:
                continue
            start = time.monotonic()
            te = take & hold
            np.testing.assert_array_equal(te.sum(0), hold)
            assert not (tr & te).any()
            a = tr & hold if key == "late" else tr
            q = torch.stack([fit(x, live, truth, a, te, key, seed) for seed in SEEDS]).mean(0)
            out = summary(q, prices[s], truth[hold], z["live"][hold])
            digest.update(q.cpu().numpy().tobytes())
            save[s + "_" + key] = out
            print(
                s,
                key,
                round(time.monotonic() - start, 2),
                round(float(out[:, 73].mean()), 6),
                np.mean((out[:, 71] - z["win"][hold]) ** 2),
                flush=True,
            )
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
