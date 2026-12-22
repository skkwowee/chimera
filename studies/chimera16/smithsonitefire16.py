"""Smithsonite. First damage, its conversion and a trade.

Each ordered pair competes against all others and no unique target.
Given a first damaging pair predict the same shooter killing the same
target first, the reverse, or neither. Both directions can be traded.
The remaining probability including no unique target gets a separate
distribution over the first gun kill and its trade, or no such kill.
These branches are mixed before averaging seeds. A direct 101-class
head trains on the same examples. Timing, instant lethality and open
sight lines at 0.5 and 1 s supply auxiliary losses. For joint training
split same-recipient source ties consistently across all branches.
Primary is 51-class damage pair Brier, full vs raw on +2 s readings
with no current or quarter-second-prior opposing line. Summed Brier
uses the same fractional target as training. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from rhodonitecue16 import groups
from smithsonitebank16 import OUT, REV, A, B, development, read
from smithsonitefeatures16 import design, features
from tanzanitenet16 import SEEDS, F, tensor, torch

FILE = OUT / "smithsonitefire-match-local.npz"
STEPS = 196
BATCH = 30
MAIN = ("full", "raw", "path", "direct")
CONTROL = (
    "front",
    "fan",
    "short",
    "reverse",
    "shift",
    "lag",
    "pair",
    "pooled",
    "smokeless",
    "mute",
    "ear",
    "old",
    "wrong",
    "rewind",
    "noaux",
    "late",
)


class Exchange(torch.nn.Module):
    def __init__(self, n, width):
        super().__init__()

        def layer(a, b, g):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (g / a**0.5))

        self.first = layer(width, 48, 1.6)
        self.hidden = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.output = layer(48, 15, 0.47)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 15, device="cuda"))
        # Damage, direct kill, conditional outcomes, residual kill,
        # two future lines, three time bins and instant loss.
        self.offset = tensor(
            np.array([-4.0, -4.0, -6.0, 0.4, -1.7, -1.5, -3.4, -5.6, -7.6, -4.0, -4.0, 0.0, 0.0, 0.0, -0.9], "f")
        )
        self.rev = tensor(REV)

    def forward(self, x, valid):
        h = F.silu(x.flatten(1, 2) @ self.first + self.hidden)
        raw = F.dropout(h, 0.17, self.training) @ self.output + self.bias + self.offset
        return raw.unflatten(1, (x.shape[1], 50)).masked_fill(~valid.unsqueeze(-1), -50.0)


def target(z):
    edge = z["edge"]
    valid = z["live"][:, A] & z["live"][:, B]
    kill = (z["src"][:, None] == A) & (z["dst"][:, None] == B)
    assert not (kill & ~valid).any() and not edge[~valid].any()
    law = kill[:, :, None] & (z["trade"][:, None, None] == np.arange(2))
    end = np.concatenate([law, law[:, REV]], 2)
    later = 1 - (edge * end.sum(2)).sum(1)
    assert (later >= -1.0e-6).all()
    bucket = np.searchsorted([32, 64, 128], z["lead"])
    time = (bucket[:, None, None] == np.arange(3)) * edge[:, :, None]
    score = np.concatenate(
        [
            edge[..., None],
            law,
            end,
            law * later[:, None, None],
            z["views"],
            time,
            z["fatal"][:, B, None] * edge[:, :, None],
        ],
        2,
    )
    return tensor(score.astype("f")), tensor(later.astype("f")), tensor(valid)


def loss(r, y, t, k):
    def event(raw, label):
        return F.pad(raw, (0, 1)).logsumexp(-1) - (label * raw).sum(-1)

    damage = event(r[..., 0], y[..., 0])
    direct = event(r[..., 1:3].flatten(-2), y[..., 1:3].flatten(-2))
    if k == "direct":
        return (damage + direct).mean(1).sum()
    q = event(r[..., 3:7], y[..., 3:7])
    cond = (q * y[..., 0]).sum(-1)
    rest = r[..., 7:9].flatten(-2)
    other = F.pad(rest, (0, 1)).logsumexp(-1) * t - (rest * y[..., 7:9].flatten(-2)).sum(-1)
    cost = damage + cond + other + 0.6 * direct
    if k != "noaux":
        view = r[..., 9:11]
        sight = (F.softplus(view) - view * y[..., 9:11]).sum((-1, -2))
        timing = -(r[..., 11:14].log_softmax(-1) * y[..., 11:14]).sum((-1, -2))
        instant = (F.softplus(r[..., 14]) * y[..., 0] - r[..., 14] * y[..., 14]).sum(-1)
        cost = cost + 0.095 * sight + 0.28 * timing + 0.32 * instant
    return cost.mean(1).sum()


def decode(r, rev):
    edge = F.pad(r[..., 0], (0, 1)).softmax(-1)[..., :50]

    def mass(u):
        return F.pad(u.flatten(-2), (0, 1)).softmax(-1)[..., :100].unflatten(-1, (50, 2))

    direct = mass(r[..., 1:3])
    actual = F.pad(r[..., 3:7], (0, 1)).softmax(-1)[..., :4] * edge.unsqueeze(-1)
    same = actual[..., :2]
    opposite = actual[..., rev, 2:]
    pair = same + opposite
    remain = 1 - pair.sum((-1, -2), keepdim=True)
    stage = pair + remain.clamp_min(0) * mass(r[..., 7:9])
    tempo = r[..., 11:14].softmax(-1)
    return torch.cat(
        [
            edge.unsqueeze(-1),
            direct,
            stage,
            r[..., 9:11].sigmoid(),
            tempo[..., :2] * edge.unsqueeze(-1),
            (r[..., 14].sigmoid() * edge).unsqueeze(-1),
            same.sum(-1, keepdim=True),
            actual[..., 2:].sum(-1, keepdim=True),
        ],
        -1,
    )


def fit(x, live, y, truth, cv, k, seed):
    tr, te = cv
    n = len(tr)
    torch.manual_seed(seed)
    model = Exchange(n, x.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(model.parameters(), lr=0.0075, weight_decay=0.25, fused=True)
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
            result.append(decode(model(x[h], live[h]), model.rev))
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
            assert q.shape == (hold.sum(), 50, 12) and np.isfinite(q).all() and q.min() >= 0
            assert q[~valid.cpu().numpy()[hold]].max() < 1.0e-6
            for j, h in [(0, 1), (1, 3), (3, 5), (7, 9), (9, 10), (10, 12)]:
                assert q[:, :, j:h].sum((1, 2)).max() < 1.00001
            digest.update(q.tobytes())
            target_v = z["edge"][hold]
            delta = q[:, :, 0] - target_v
            err = (delta**2).sum(1) + delta.sum(1) ** 2
            print(s, k, round(time.monotonic() - start, 2), round(err[mask].mean(), 7), flush=True)
            width = (
                12 if s == "strict" and k in ("full", "path", "raw") else 3 if k == "direct" else 5 if k in MAIN else 1
            )
            save[s + "_" + k] = q[:, :, :width].copy()
    np.savez_compressed(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest())


if __name__ == "__main__":
    run()
