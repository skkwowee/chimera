"""Bustamite. Forecast exposure, casualties and win for all ten players.

For every pair of living opponents, encode current resources, bearing,
shots, directed damage, step emissions and smoke-adjusted sight. Add
projected openings and closures from Bustamite rays. Pool risks across
each player's rivals. Predict incoming firearm damage and all deaths
within 16 and 64 ticks for every living player, plus T-side win. Map
forecasts back to shooter side when scoring. Do not condition on a
future retry, continued survival or any player actually hearing a cue.
Development only. Freeze predictions for inference probes.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import time

import numpy as np
from bustamitenet16 import FILE as NET
from bustamiterays16 import FILE as RAYS
from johannsenitenet16 import ROOT, F, development, forward, g, k, m, tensor, torch

FILE = ROOT / "bustamitefield-all-local.npz"
STEPS = 340
BATCH = 32


def prepare():
    with np.load(NET) as f:
        z = {k: f[k] for k in ("r", "t", "u", "win", "y", "core", "margin", "first")}
    r, t, u = z["r"], z["t"], z["u"]
    with np.load(RAYS) as f:
        key = (f["r"] * 10 + f["u"]) * 10**7 + f["t"]
        ix = np.searchsorted(key, (r * 10 + u) * 10**7 + t)
        for a in ("r", "t", "u"):
            np.testing.assert_array_equal(f[a][ix], z[a])
        pose = f["pose"][ix]
        rays = f["rays"][ix]
        velocity = f["stride"][ix]
        age = f["age"][ix]
    live = pose[:, :, 5] > 0
    actor = np.arange(10) == u[:, None]
    c = k.events()
    with np.load(m.OUT / "popfire-local.npz") as f:
        rr, tt, s, _, _, kind, _ = f["events"].T
    h = (s >= 0) & (kind == 3)
    c["step"] = np.sort((100 * rr[h].astype(np.int64) + s[h]) * 10**7 + tt[h])
    clock = (100 * r[:, None] + np.arange(10)) * 10**7 + t[:, None]
    take = forward(c, clock, "take")
    die = forward(c, clock, "dead")
    labels = np.stack([take <= 16, take <= 64, die <= 16, die <= 64], 2) & live[:, :, None]
    np.testing.assert_array_equal(labels[np.arange(len(u)), u][:, [1, 3]], z["y"][:, [1, 3]] > 0)

    def recent(key, now):
        arr = c[key]
        pos = np.searchsorted(arr, now) - 1
        lag = np.where(pos >= 0, now - arr[pos.clip(0)], 999).clip(1, 999)
        return np.exp(-lag / 16)

    speed = np.linalg.norm(velocity, axis=2)
    unit = np.stack(
        [
            pose[:, :, 5] / 100,
            pose[:, :, 6] / 100,
            pose[:, :, 7] / 4600,
            pose[:, :, 7] > 2898,
            pose[:, :, 8].clip(0, 30) / 30,
            pose[:, :, 14] > 0,
            pose[:, :, 10] > 0,
            actor,
            speed / 4,
            *[recent(a, clock) for a in ("shot", "take", "give", "kill", "step")],
        ],
        2,
    )
    a, b = np.indices((5, 5)).reshape(2, -1)
    b = b + 5
    p, v = k.position(pose[:, None], 0)

    def pair(i, j):
        delta = p[:, j] - p[:, i]
        delta[:, :, 2] -= 16
        dist = np.linalg.norm(delta, axis=2).clip(1)
        ang = np.degrees(np.arccos(((v[:, i] * delta).sum(2) / dist).clip(-1, 1)))
        line = rays[:, i, j]
        cur = line[:, :, 0]
        screen = cur[:, :, 1] & cur[:, :, 2]
        hurt = recent("pair", (100 * r[:, None] + 10 * i + j) * 10**7 + t[:, None])
        base = np.stack(
            [np.exp(-dist / 700), np.exp(-ang / 5), np.exp(-ang / 18), hurt, cur[:, :, 0], cur[:, :, 1], screen], 2
        )
        move = np.stack([line[:, :, q, 1].astype(float) - cur[:, :, 1] for q in range(1, 5)], 2)
        return base, move

    ab, fwd = pair(a, b)
    ba, rev = pair(b, a)
    mask = (live[:, a] & live[:, b])[:, :, None]
    base = np.concatenate([unit[:, a], unit[:, b], ab, ba], 2)
    roster = np.c_[live[:, :5].sum(1), live[:, 5:].sum(1), age / 8, pose[:, 0, 13]]
    for side in (slice(0, 5), slice(5, 10)):
        roster = np.c_[roster, (unit[:, side, :4] * live[:, side, None]).sum(1)]
    x = np.concatenate([base, np.broadcast_to(roster[:, None], (*base.shape[:2], roster.shape[1])) / 4], 2)
    motion = np.concatenate([fwd[:, :, :2], rev[:, :, :2]], 2)
    reverse = np.concatenate([fwd[:, :, 2:], rev[:, :, 2:]], 2)
    inputs = {}
    for name, v in (("current", motion * 0), ("stride", motion), ("reverse", reverse)):
        inputs[name] = tensor((np.concatenate([x, v], 2) * mask).astype("f"))
    z.update(live=live, labels=labels, change=(motion != 0).any((1, 2)), die=die)
    return inputs, z


class Field(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def param(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.4 / a**0.5))

        self.a = param(d, 48)
        self.b = param(48, 32)
        self.c = param(32, 9)

    def forward(self, x):
        n, t = x.shape[:2]
        live = x[..., 0] > 0
        hidden = F.silu(x.flatten(1, 2) @ self.a)
        hidden = F.dropout(F.silu(hidden @ self.b), 0.12, self.training)
        raw = (hidden @ self.c).view(n, t, 25, 9)
        risk = raw[..., :8].masked_fill(~live[..., None], -80).view(n, t, 5, 5, 8)
        logit = torch.cat([risk[..., :4].logsumexp(3), risk[..., 4:].logsumexp(2)], 2) - 4
        win = raw[..., 8].sum(2) / live.sum(2).clamp_min(1)
        return logit, win


def fit(x, y, w, tr, te, seed, aux):
    torch.manual_seed(seed)
    net = Field(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.2, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p, q = net(x[ix])
        loss = F.binary_cross_entropy_with_logits(q, w[ix], reduction="sum")
        if aux:
            loss = loss + 0.25 * F.binary_cross_entropy_with_logits(p, y[ix], reduction="sum")
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        out = []
        for h in ix.split(80, 1):
            p, q = net(x[h])
            out.append(torch.cat([p.flatten(2), q[..., None]], 2).sigmoid())
        return torch.cat(out, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    y = tensor(z["labels"].astype("f"))
    w = tensor((z["win"] == (z["u"] < 5)).astype("f"))
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        assert not (tr & te).any()
        for name in ("stride", "current", "reverse", "direct"):
            if split != "strict" and name == "reverse":
                continue
            x = inputs["stride" if name == "direct" else name]
            p = np.mean([fit(x, y, w, tr, te, seed, name != "direct") for seed in (761, 762)], 0)
            p[:, -1] = np.where(z["u"] < 5, p[:, -1], 1 - p[:, -1])
            assert np.isfinite(p).all()
            z[split + "_" + name] = p if name != "direct" else p[:, -1]
            print(split, name, round(time.monotonic() - start, 2), ((p[:, -1] - z["win"]) ** 2).mean(), flush=True)
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
