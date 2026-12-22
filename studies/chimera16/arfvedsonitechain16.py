"""Arfvedsonite. Who fires, whom do they hurt and who survives?

For all ten shooters, label the first recorded gun discharge after
the pause in ticks 1-4, 5-8, 9-16, 17-32, later or none. Also
label their first opposing damage target, if any. Does this shooter
finish that target by the original kill plus 96 ticks? If so, does
the shooter fall to any cause within a further 96 ticks? Round end
stops observation. Tied first targets split credit. No minimum
remaining lifetime. Retain damage without a matching shot report.

One shared cell encoder sees every live opposing pair. Chain first
predicts discharge timing, then adjusts target and fate logits per
timing bin. Direct keeps the same tasks independent. Flat normalizes
all 96 paths together. Marginalize predicted branches inside every
seed. Train on all eligible development clocks. Save quarter-second
predictions for the paired comparisons. Spectator information only.
"""

import time
from hashlib import sha256

import numpy as np
from crocidolitefinish16 import BATCH, OUT, SEEDS, STEPS, F, times, window
from ferberiteduel16 import DST, SRC
from riebeckiteready16 import (
    CACHE,
    augment,
    bank,
    development,
    extras,
    grid,
    groups,
    loadkit,
    local,
    read,
    tensor,
    torch,
)

FILE = CACHE / "arfvedsonitechain-events-local.npz"
MAIN = ("chain", "direct", "flat")
TEST = ("blank", "stale", "peer", "drop", "wrong", "mute", "borrow")
EDGES = np.stack([np.flatnonzero(j == SRC) for j in range(10)])
np.testing.assert_array_equal(DST[EDGES] % 5, np.broadcast_to(np.arange(5), (10, 5)))


def records(z):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 192)
    _, t, i, j, g, k, _ = e.T
    lag = t - z["tick"][a]
    fire = (g == 1) & (k == 2) & (i >= 0) & (lag <= 96 - z["age"][a])
    fallen = (k == 1) & (j >= 0)

    def first(p, ok):
        v = np.full((len(z["r"]), 10), 999)
        np.minimum.at(v, (a[ok], p[ok]), lag[ok])
        return v[np.arange(len(v))[:, None], local(z)]

    shot = first(i, fire)
    end = first(j, fallen)
    edges = times(z)[:, :, EDGES]
    hit = edges.min(1)
    kill = edges[:, 1]
    initial = hit.min(2, keepdims=True)
    same = (hit == initial) & (hit < 999)
    finish = kill < 999
    assert (end[:, :, None] >= np.where(finish, kill, 0)).all()
    reply = end[:, :, None] <= kill + 96
    fate = np.stack([~finish, finish & ~reply, finish & reply], 3)
    target = (same / same.sum(2, keepdims=True).clip(1))[..., None] * fate
    label = np.concatenate([target.reshape(len(hit), 10, 15), initial == 999], 2)
    code = np.searchsorted([4, 8, 16, 32, 96], shot)
    y = (np.eye(6, dtype="f")[code][..., None] * label[:, :, None, :]).astype("f")
    np.testing.assert_allclose(y.sum((2, 3)), 1, atol=1e-6)
    return y, shot, hit, kill, end


def features(z, b, kit, extra, key):
    mode = key if key in ("wrong", "mute", "borrow") else "flat"
    kind = key if key in ("blank", "stale", "peer", "drop") else "kit"
    return np.concatenate([grid(z, b, mode, extra), augment(z, b, kind, kit)], 3)


class Sequence(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 18, 0.42)
        self.time = tensor(np.array([-4.3, -4.3, -4.1, -3.9, -3.5], "f"))
        self.cost = tensor(np.array([-4.0, -4.35, -6.2], "f"))
        init = np.array([1.0, 1.0, 0.8, 0.5, 0.0, -4.5], "f")
        self.offset = torch.nn.Parameter(tensor(np.broadcast_to(init[None, :, None], (n, 6, 3)).copy()))
        self.key = key

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 9)
        z = torch.cat([v[:, :, :, :, 0], v[:, :, :, :, 1].transpose(2, 3)], 2)
        clock = z[..., :5].masked_fill(~live[..., None], -90.0).logsumexp(3) + self.time
        prior = F.pad(clock, (0, 1))
        base = (z[..., 5:6] + z[..., 6:] + self.cost).masked_fill(~live[..., None], -90.0)
        extra = self.offset[:, None, None, :, None, :] * float(self.key != "direct")
        logits = F.pad((base.unsqueeze(3) + extra).flatten(4), (0, 1))
        if self.key == "flat":
            return (prior.unsqueeze(-1) + logits).flatten(3).log_softmax(-1).view(n, t, 10, 6, 16)
        return prior.log_softmax(-1).unsqueeze(-1) + logits.log_softmax(-1)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Sequence(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h])
        loss = -(l * y[h]).sum((-2, -1))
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
        p = torch.cat([net(x[h], live[h]).exp() for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    actual, shot, hit, _, _ = records(z)
    b = bank(z)
    kit = loadkit(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    assert not ((hit < 999) & ~mask).any()
    assert not ((shot < 999) & ~mask.any(2)).any()
    live = tensor(mask)
    y = tensor(actual)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    m = z["dt"] == 16
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    extra = extras(z, b)
    for key in MAIN + TEST:
        x = tensor(features(z, b, kit, extra, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te & m[None], key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            assert (q[:, :, :, :15].reshape(-1, 10, 6, 5, 3).sum((2, 4))[~mask[m]] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            delta = q - actual[m]
            cost = (delta**2).sum((1, 2, 3))
            fire = delta[:, :, :2].sum((2, 3))
            print(s, key, round(time.monotonic() - start, 2), cost.mean(), (fire**2).sum(1).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
