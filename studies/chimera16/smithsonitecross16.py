"""Smithsonite. Distinguish contact odds from which rival acts first.

A second GPU model pools the competing lanes of each player across
the five opponents before producing its forecasts. For each unordered
pair average its two proposed contact logits, then assign the contact
by the difference between the two directional advantage estimates.
Model kill direction separately, then trade conditional on the killer.
With no spare teammate a trade has zero mass. The independent control
learns one logit per direction without tying the contact probability.
Local removes both pools. Compare first pair Brier on blocked clocks.
Use Smithsonite path projections throughout except explicit controls.
Development only.
"""

import time
from hashlib import sha256

import numpy as np
from smithsonitefire16 import (
    OUT,
    REV,
    SEEDS,
    F,
    design,
    development,
    features,
    groups,
    loss,
    read,
    target,
    tensor,
    torch,
)

FILE = OUT / "smithsonitecross-pairs-local.npz"
STEPS = 166
BATCH = 22
MAIN = ("linked", "independent", "local")
CONTROL = ("base", "single", "quiet", "nosound")


class Rival(torch.nn.Module):
    def __init__(self, n, width, k):
        super().__init__()
        self.key = k

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.project = layer(width, 32, 1.35)
        self.surround = layer(96, 24, 1.2)
        self.out = layer(24, 5, 0.5)
        self.shift = torch.nn.Parameter(torch.zeros(n, 1, 5, device="cuda"))
        self.rev = tensor(REV)

    def forward(self, x, live):
        h = F.silu(x.flatten(1, 2) @ self.project).unflatten(1, (x.shape[1], 2, 5, 5))
        ok = live.unflatten(-1, (2, 5, 5))
        h = h * ok[..., None]
        fire = (h.sum(-2, keepdim=True) - h) * 0.4
        incoming = (h.sum(-3, keepdim=True) - h) * 0.4
        if self.key == "local":
            fire = fire * 0
            incoming = incoming * 0
        y = torch.cat([h, fire, incoming], -1).flatten(1, 4)
        state = F.dropout(F.silu(y @ self.surround), 0.16, self.training)
        r = (state @ self.out + self.shift).unflatten(1, (x.shape[1], 50))
        if self.key == "independent":
            pair = r[..., :2]
        else:
            # Reversing the pair is a permutation. Both teams share parameters.
            v = r.index_select(-2, self.rev)
            pair = 0.5 * (r[..., :2] + v[..., :2]) + F.logsigmoid(r[..., 2:4] - v[..., 2:4]) + 0.693147
        can = (ok.sum(-1) > 1).unsqueeze(-1).expand_as(ok).flatten(2)
        trade = (r[..., 4] - 1.85).masked_fill(~can, -60.0)
        kill = pair[..., 1] - 4
        pred = torch.stack([pair[..., 0] - 4, kill + F.logsigmoid(-trade), kill + F.logsigmoid(trade)], -1)
        return pred.masked_fill(~live[..., None], -60.0)


def decode(r):
    a = F.pad(r[..., 0], (0, 1)).softmax(-1)[..., :50]
    b = F.pad(r[..., 1:3].flatten(-2), (0, 1)).softmax(-1)[..., :100].unflatten(-1, (50, 2))
    return torch.cat([a.unsqueeze(-1), b], -1)


def fit(x, live, y, truth, cv, k, seed):
    tr, te = cv
    n = len(tr)
    torch.manual_seed(seed)
    model = Rival(n, x.shape[-1], k)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in model.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss(model(x[h], live[h]), y[h], truth[h], "direct").backward()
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
            result.append(decode(model(x[h], live[h])))
        return torch.cat(result, 1)[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    y, t, valid = target(z)
    hold = z["age"] == 128
    mask = ~z["seen"][hold].any((1, 2, 3))
    assert mask.sum() == 10171
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {k: z[k][hold] for k in ("r", "tick")}
    f = {key: tensor(v) for key, v in features(z)}
    print("features ready", flush=True)
    for k in MAIN + CONTROL:
        x = design(f, {"base": "raw", "single": "full"}.get(k, "path"))
        if k in ("quiet", "nosound"):
            x = x.clone()
            # Standard Aragonite block widths are 44,16,8,8,8,12.
            if k == "quiet":
                x[:, :, 44:60] = 0
            x[:, :, 84:96] = 0
        for s, (tr, te) in splits.items():
            if k in CONTROL and s != "strict":
                continue
            a = tr & hold if k == "late" else tr
            b = te & hold
            assert not (a & b).any()
            np.testing.assert_array_equal(b.sum(0), hold)
            start = time.monotonic()
            q = torch.stack([fit(x, valid, y, t, (a, b), k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert q.shape == (hold.sum(), 50, 3) and np.isfinite(q).all() and q.min() >= 0
            assert q[~valid.cpu().numpy()[hold]].max() < 1.0e-6
            for j, h in [(0, 1), (1, 3)]:
                assert q[:, :, j:h].sum((1, 2)).max() < 1.00001
            digest.update(q.tobytes())
            target_v = z["edge"][hold]
            delta = q[:, :, 0] - target_v
            err = (delta**2).sum(1) + delta.sum(1) ** 2
            print(s, k, round(time.monotonic() - start, 2), round(err[mask].mean(), 7), flush=True)
            width = 3 if k in MAIN else 1
            save[s + "_" + k] = q[:, :, :width].copy()
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
