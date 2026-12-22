"""Aegirine. Can an ally hurt a threat before it hurts us?

For each live player i select one live opponent j from the most
aligned opponents facing i. Prioritize a clear unflashed line and
readiness within eight ticks, then exposed aim. No observed future
is used for selection. Forecast which of i or j is first to take
opposing gun damage, and from whom. An ally can beat j to contact
even if someone else was about to hurt i. No claim of intention.
All ten slots compete. Split simultaneous times equally between
victims, then split equally among tied sources per victim. Stop at
the initial kill plus 96 ticks or round end. Train on development
clocks, save +250 ms. Keep estimates for spectator use only.

Direct normalizes the eleven alternatives together. Local learns
each victim independently, then combines the two logits at test.
Pair learns explicit offsets for i hurting j and for j hurting i.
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
    read,
    readiness,
    tensor,
    torch,
)
from crocidolitefinish16 import F, injury

FILE = CACHE / "aegirineorder-pairs-local.npz"
MAIN = ("pair", "direct", "local")
TEST = ("wrong", "mute", "borrow", "peer", "stale")
BATCH = 48
STEPS = 480


def choose(z, b, kit):
    loaded, delay = readiness(z, kit, "kit")

    def incoming(i):
        a = b["base"]
        return np.concatenate([a[..., i + 26], a[..., i].transpose(0, 2, 1)], 1)

    live = z["state"][:, :, 5] > 0
    possible = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    opposite = np.array([5] * 5 + [0] * 5)[:, None] + np.arange(5)
    ready = (loaded & (delay <= 8))[:, opposite]
    sight = (incoming(11) == 0) & (incoming(29) >= np.exp(-45 / 12))
    rank = 3 * (sight & ready) + sight + incoming(29) + 0.2 * incoming(19)
    j = np.where(possible, rank, -1).argmax(2) + opposite[:, 0]
    ok = possible.any(2)
    assert (ok.sum(1) == live.sum(1)).all()
    match = np.eye(10, dtype="f")[j] * ok[..., None]
    return j, match


def goal(z, j, match):
    hit, lag, _ = injury(z)
    row = np.arange(len(j))[:, None]
    a = hit[:, :, :15].reshape(-1, 10, 5, 3).sum(3)
    b = a[row, j]
    t = lag[row, j]
    am = (lag < 999) * ((lag < t) + 0.5 * (lag == t))
    bm = (t < 999) * ((t < lag) + 0.5 * (t == lag))
    y = np.concatenate([a * am[..., None], b * bm[..., None], ((lag == 999) & (t == 999))[..., None]], 2)
    y *= match.sum(2, keepdims=True)
    np.testing.assert_allclose(y.sum(2), match.sum(2), atol=1e-6)
    single = np.concatenate([a, hit[:, :, 15:]], 2)
    return y.astype("f"), single, np.minimum(lag, t)


class Order(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 48, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 48, device="cuda"))
        self.out = layer(48, 6, 0.45)
        self.pair = key not in ("direct", "local")

    def forward(self, x, live, match, single):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 5, 5, 2, 3)
        z = torch.cat([v[:, :, :, :, 1], v[:, :, :, :, 0].transpose(2, 3)], 2)
        raw = (z[..., 0] - 4).masked_fill(~live, -90.0)
        if single:
            return F.pad(raw, (0, 1)).log_softmax(-1)
        other = match @ raw
        if self.pair:
            # Relative to i, first half names the five threats and
            # second half names the five possible helpers including i.
            mask = match[..., :5] + match[..., 5:]
            own = raw + mask * z[..., 1]
            alt = other + (match @ z[..., 2]) * self.eye
        else:
            own, alt = raw, other
        return F.pad(torch.cat([own, alt], 3), (0, 1)).log_softmax(-1)


def fit(x, live, match, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Order(len(tr), x.shape[-1], key)
    net.eye = tensor(np.eye(5, dtype="f")[np.arange(10) % 5])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.006, weight_decay=0.22, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], match[h], key == "local")
        loss = -(l * y[h]).sum()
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
        p = torch.cat([net(x[h], live[h], match[h], False).exp() for h in ix.split(32, 1)], 1)
        return p[good][tensor(np.argsort(np.where(te)[1]))]


def run():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = read()
    d = development()[0]
    b = bank(z)
    kit = loadkit(z)
    j, match = choose(z, b, kit)
    y, single, _ = goal(z, j, match)
    pairs = tensor(match)
    mask = np.concatenate([b["possible"], b["possible"].transpose(0, 2, 1)], 1)
    live = tensor(mask)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    m = z["dt"] == 16
    save = {k: z[k][m] for k in ("r", "tick", "killer", "dt")}
    save["threat"] = j[m]
    digest = sha256()
    extra = extras(z, b)
    for key in MAIN + TEST:
        source = key if key in ("peer", "stale") else "kit"
        x = tensor(np.concatenate([grid(z, b, key, extra), augment(z, b, source, kit)], 3))
        target = tensor(single if key == "local" else y)
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            v = (
                torch.stack([fit(x, live, pairs, target, tr, te & m[None], key, seed) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            v *= match[m].sum(2, keepdims=True)
            np.testing.assert_allclose(v.sum(2), match[m].sum(2), atol=2e-6)
            assert (v[:, :, :5][~mask[m]] < 1e-6).all()
            digest.update(v.tobytes())
            save[s + "_" + key] = v
            print(s, key, round(time.monotonic() - start, 2), ((v - y[m]) ** 2).sum((1, 2)).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
