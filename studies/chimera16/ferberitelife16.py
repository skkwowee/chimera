"""Ferberite. Who gets the next gun kill and lives through the answer?

From each post-kill reading predict the next opposing gun kill
through the original deadline. Cross each ordered pair with the
new killer's survival through another 96 ticks or round end. Count
death by any cause on the kill tick as a loss. Split ties between
pairs. No next kill gives one extra class. Both teams compete.

Stage normalizes over 50 pairs plus no event, then estimates
survival for each possible shooter. Direct normalizes over all
101 classes together. Gauge other players' coverage by comparing
each player's exposure to opponents outside the current duel,
including those who could respond after a frag. Blank removes
this block. Borrow shifts it to another living player's fight.
Development spectator forecasts only. No labels of perception.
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
    labels,
    local,
    read,
    tensor,
    times,
    torch,
    window,
)
from maghemitecross16 import compare

FILE = CACHE / "ferberitelife-survival-local.npz"
MAIN = ("stage", "direct", "empty")
TEST = ("borrow", "old", "mute", "wrong", "alone")


def next_life(z, lag):
    y = labels(lag)[:, 1]
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"], 192)
    _, t, _, j, _, k, _ = e.T
    dead = (k == 1) & (j >= 0)
    death = np.full((len(y), 10), 999)
    np.minimum.at(death, (a[dead], j[dead]), (t - z["tick"][a])[dead])
    slots = local(z)
    died = death[np.arange(len(y))[:, None], slots]
    lost = died[:, SRC] <= lag[:, 1] + 96
    use = y[:, :50] > 0
    assert (died[:, DST][use] == lag[:, 1][use]).all()
    trade = use & (DST[None] == z["killer"][:, None] % 5 + 5)
    np.testing.assert_array_equal(lost[trade], (z["safe"] == 5)[np.where(trade)[0]])
    return np.c_[np.stack([~lost, lost], 2).reshape(len(y), 100) * np.repeat(y[:, :50], 2, 1), y[:, 50]].astype("f")


def inputs(z, b, key):
    x = design(z, b, key if key in ("wrong", "mute", "alone") else "stage")
    v = compare(b, key if key in ("borrow", "empty", "old") else "compete")
    if key == "alone":
        v *= b["base"][:, :, :, :1]
    return np.concatenate([x, v], 3)


class Cover(torch.nn.Module):
    def __init__(self, n, width, key):
        super().__init__()

        def layer(a, b, scale):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (scale / a**0.5))

        self.w = layer(width, 40, 1.55)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 40, device="cuda"))
        self.out = layer(40, 4, 0.52)
        self.direct = key == "direct"

    def forward(self, x, live):
        n, t = x.shape[:2]
        h = F.dropout(F.silu(x.flatten(1, 3) @ self.w + self.bias), 0.14, self.training)
        v = (h @ self.out).view(n, t, 25, 2, 2).transpose(2, 3).flatten(2, 3)
        ok = live.flatten(2).repeat(1, 1, 2)
        raw = (v[..., 0] - 5.1).masked_fill(~ok, -90.0)
        fall = v[..., 1] - 1.7
        if self.direct:
            return F.pad(torch.stack([raw, raw + fall], -1).flatten(2), (0, 1)).log_softmax(-1)
        p = F.pad(raw, (0, 1)).log_softmax(-1)
        cond = F.pad(fall.unsqueeze(-1), (1, 0)).log_softmax(-1)
        return torch.cat([(cond + p[:, :, :50, None]).flatten(2), p[:, :, 50:]], 2)


def fit(x, live, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Cover(len(tr), x.shape[-1], key)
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
    lag = times(z)
    actual = next_life(z, lag)
    b = bank(z)
    possible = b["possible"]
    mask = np.tile(possible.reshape(-1, 25), 2)
    assert not ((lag < 999) & ~mask[:, None, :]).any()
    print("prior", (lag[:, 1].min(1) < lag[:, 0].min(1)).sum(), flush=True)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    y = tensor(actual)
    live = tensor(possible)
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
            np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
            assert (q[:, :100].reshape(-1, 50, 2).sum(2)[~mask] < 1.0e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = q
            cost = ((q - actual) ** 2).sum(1)
            print(s, key, round(time.monotonic() - start, 2), cost[z["dt"] == 16].mean(0), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
