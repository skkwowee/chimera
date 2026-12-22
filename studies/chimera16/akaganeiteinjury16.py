"""Akaganeite. Forecast the cost of overlapping fights for every player.

At each Hausmannite reading, for each live player name the first
opponent to deal gun HP or make a gun kill against them, then
classify the recipient's total gun damage by original kill +96
ticks. Three classes are under 40, 40 or more, and death by an
enemy gun. The latter overrides the damage threshold. Include
no opposing gun damage. Multiple tied sources share credit.
Death to another cause does not count as a gun death. Sum
reported damage, clipping to health at the reading. No target
requires the round to keep going. Local slots 0..4 are rivals,
5..9 are the original killer's team.

Stage normalizes over five opponents and no event, then mixes
the three outcomes conditional on each possible source. Direct
normalizes the 16 categories together. All use one shared cell
encoder with both directions. Controls preserve current validity.
The ten marginals may be dependent. No causal or awareness claims.
Development spectator data only.
"""

import time
from hashlib import sha256

import numpy as np
from ferberiteduel16 import (
    BATCH,
    CACHE,
    DST,
    OUT,
    SEEDS,
    SRC,
    STEPS,
    F,
    bank,
    design,
    development,
    groups,
    local,
    read,
    tensor,
    times,
    torch,
    window,
)
from maghemitecross16 import compare

FILE = CACHE / "akaganeiteinjury-harm-local.npz"
MAIN = ("stage", "direct", "empty")
TEST = ("wrong", "mute", "stale", "alone", "borrow", "static", "frozen")
EDGES = np.stack([np.flatnonzero(j == DST) for j in range(10)])
np.testing.assert_array_equal(SRC[EDGES] % 5, np.broadcast_to(np.arange(5), (10, 5)))


def players(z):
    return z["state"][np.arange(len(z["r"]))[:, None], local(z)]


def injury(z):
    lag = times(z)
    at = lag.min(1)[:, EDGES]
    first = at.min(2)
    tied = (at == first[:, :, None]) & (at < 999)
    lost = lag[:, 1, EDGES].min(2) < 999
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 96)
    _, t, i, j, g, k, hp = e.T
    ok = (
        (i >= 0)
        & (j >= 0)
        & (g == 1)
        & (k == 0)
        & (hp > 0)
        & (i // 5 != j // 5)
        & (t - z["tick"][a] <= 96 - z["age"][a])
    )
    raw = np.zeros(first.shape)
    np.add.at(raw, (a[ok], j[ok]), hp[ok])
    health = players(z)[:, :, 5]
    amount = np.minimum(raw[np.arange(len(raw))[:, None], local(z)], health.clip(0, 100))
    assert ((first < 999) == ((amount > 0) | lost)).all()
    assert (health[first < 999] > 0).all()
    code = np.where(lost, 2, (amount >= 40).astype(int))
    joint = (tied / tied.sum(2, keepdims=True).clip(1))[:, :, :, None] * np.eye(3)[code][:, :, None, :]
    y = np.concatenate([joint.reshape(len(raw), 10, 15), (first == 999)[:, :, None]], 2)
    return y.astype("f"), first, amount


def inputs(z, b, key):
    x = design(z, b, key)
    which = dict(stale="old", static="still", empty="empty", borrow="borrow", wrong="borrow")
    v = compare(b, which.get(key, "compete"))
    if key == "frozen":
        v = v[z["anchor"]] * b["possible"][..., None]
    if key == "alone":
        v *= b["base"][:, :, :, :1]
    return np.concatenate([x, v], 3)


class Injury(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 8, 0.45)
        self.base = tensor(np.array([-1.0, -1.75, -0.55], "f"))
        self.direct = key == "direct"

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 4)
        both = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (both[..., 0] - 3.8).masked_fill(~live, -90.0)
        severity = both[..., 1:] + self.base
        if self.direct:
            return F.pad((raw[..., None] + severity).flatten(3), (0, 1)).log_softmax(-1)
        p = F.pad(raw, (0, 1)).log_softmax(-1)
        cost = p[:, :, :, :5, None] + severity.log_softmax(-1)
        return torch.cat([cost.flatten(3), p[:, :, :, 5:]], 3)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Injury(len(tr), x.shape[-1], key)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h])
        loss = -(l * y[h]).sum(-1)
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
    actual, first, _ = injury(z)
    b = bank(z)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    assert not ((actual[:, :, :15].reshape(*mask.shape, 3).sum(3) > 0) & ~mask).any()
    y = tensor(actual)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    save = {k: z[k] for k in ("r", "tick", "killer", "dt")}
    digest = sha256()
    for key in MAIN + TEST:
        x = tensor(inputs(z, b, key))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, y, tr, te, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum(2), 1, atol=2e-6)
            assert (q[:, :, :15].reshape(*mask.shape, 3).sum(3)[~mask] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - actual) ** 2).sum((1, 2))
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
