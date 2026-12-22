"""Hedenbergite. Can a gun's firing rhythm identify the next response?

Arfvedsonite fixes the shared encoder, optimizer, draws, roles and
96 outcomes. Add a residual linear predictor to the five discharge
logits. Encode the active weapon timer relative to each bin boundary
and the last two observed shots. Include recent opposing damage only
through the pause. Direct learns the damage paths independently of
the predicted discharge times. Shift and Peer perturb only this new
block, leaving the shared encoder unchanged. Development only.
"""

import time
from hashlib import sha256

import numpy as np
from aegirinecover16 import readiness
from arfvedsonitechain16 import (
    BATCH,
    CACHE,
    OUT,
    SEEDS,
    STEPS,
    F,
    Sequence,
    bank,
    development,
    extras,
    features,
    groups,
    loadkit,
    local,
    read,
    records,
    tensor,
    torch,
    window,
)

FILE = CACHE / "hedenbergitemodel-rhythm-local.npz"
MAIN = ("countdown", "direct", "timer")
TEST = ("rhythm", "peer", "shift", "wrong", "mute", "borrow")


def history(z):
    with np.load(OUT / "popfire-local.npz") as f:
        a, e = window(f["events"], z["r"], z["tick"] - 48, 48)
    _, t, i, j, g, k, h = e.T
    lag = z["tick"][a] - t
    assert lag.min() >= 0 and lag.max() < 48
    shot = (g == 1) & (k == 2) & (i >= 0)
    harm = (g == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (((k == 0) & (h > 0)) | (k == 1))

    def last(ok):
        v = np.full((len(z["r"]), 10), 999)
        np.minimum.at(v, (a[ok], i[ok]), lag[ok])
        return v

    first = last(shot)
    prev = last(shot & (lag > first[a, i.clip(0)]))
    count = np.zeros_like(first)
    np.add.at(count, (a[shot], i[shot]), lag[shot] < 16)
    row = np.arange(len(first))[:, None]
    return tuple(v[row, local(z)] for v in (first, prev, last(harm), count))


def pulse(z, kit, hist, key):
    loaded, delay = readiness(z, kit, "kit")
    first, prev, damage, count = hist
    recent = first < 16
    missed = recent & (damage >= 16)
    fast = recent & ((prev - first) <= 10)
    gap = np.where(fast, prev - 2 * first, 999)

    def bins(x):
        return np.eye(7, dtype="f")[np.searchsorted([0, 2, 4, 8, 16, 32], x)]

    timer = bins(np.where(loaded, delay, 999))
    ready = np.stack([loaded & (delay <= a) for a in (1, 3, 5, 7, 9, 15, 17, 31, 33)], 2)
    ammo = np.concatenate([timer, ready], 2)
    rhythm = np.concatenate(
        [
            bins(first),
            bins(gap),
            timer * recent[..., None],
            timer * fast[..., None],
            timer * missed[..., None],
            np.stack([missed, fast, damage < 16, count == 1, count >= 2], 2),
        ],
        2,
    )
    if key == "timer":
        rhythm *= 0
    if key == "rhythm":
        ammo *= 0
        rhythm[..., 14:35] = 0
    x = np.concatenate([ammo, rhythm], 2)
    if key == "shift":
        x = x[z["anchor"]]
    if key == "peer":
        ok = (z["state"][np.arange(len(x))[:, None], local(z), 5] > 0).reshape(-1, 5)
        order = (np.arange(5)[:, None] + np.arange(1, 6)) % 5
        choose = (np.arange(5) + ok[:, order].argmax(2) + 1) % 5
        x = x.reshape(len(ok), 5, -1)[np.arange(len(ok))[:, None], choose].reshape(x.shape)
    return tensor(x)


class Rhythm(Sequence):
    def __init__(self, n, width, key, d):
        super().__init__(n, width, key)
        self.pulse = torch.nn.Parameter(torch.zeros(n, d, 5, device="cuda"))

    def forward(self, x, live, u):
        p = super().forward(x, live)
        delta = F.pad(u.flatten(1, 2) @ self.pulse, (0, 1)).view(*p.shape[:-1], 1)
        q = p + delta
        return q - q.flatten(3).logsumexp(-1)[..., None, None]


def fit(x, live, u, y, tr, te, key, seed):
    torch.manual_seed(seed)
    net = Rhythm(len(tr), x.shape[-1], key, u.shape[-1])
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, BATCH)) for a in tr]))
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(p) for p in net.parameters()]
    for step, h in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        l = net(x[h], live[h], u[h])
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
        p = torch.cat([net(x[h], live[h], u[h]).exp() for h in ix.split(32, 1)], 1)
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
    hist = history(z)
    for key in MAIN + TEST:
        u = pulse(z, kit, hist, key)
        x = tensor(features(z, b, kit, extra, key if key in ("wrong", "mute", "borrow") else "chain"))
        for s, (tr, te) in splits.items():
            if s != "strict" and key not in MAIN:
                continue
            np.testing.assert_array_equal(te.sum(0), 1)
            assert not (tr & te).any()
            q = torch.stack([fit(x, live, u, y, tr, te & m[None], key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            np.testing.assert_allclose(q.sum((2, 3)), 1, atol=2e-6)
            assert (q[:, :, :, :15].reshape(-1, 10, 6, 5, 3).sum((2, 4))[~mask[m]] < 1e-6).all()
            digest.update(q.tobytes())
            save[s + "_" + key] = np.concatenate([q.sum(3), q.sum(2), q[:, :, :2].sum(2)], 2)
            delta = q - actual[m]
            cost = (delta**2).sum((1, 2, 3))
            fire = delta[:, :, :2].sum((2, 3))
            print(s, key, round(time.monotonic() - start, 2), cost.mean(), (fire**2).sum(1).mean(), flush=True)
        del x
    np.savez(FILE, **save, digest=digest.hexdigest())
    print(digest.hexdigest(), round(time.monotonic() - start, 2))


if __name__ == "__main__":
    run()
