"""Raspite. Coherent time-to-injury distribution for each live slot.
The first gun injury is absent, early (ticks 1–16), or delayed
(17–64). Fit a direct distribution plus two conditional distributions
for death or survival within two seconds. Never condition evaluation
on a realized hit or death. Compare movement history and teammate
controls with the compact casualty forecast held fixed.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align
from carminitecross16 import design
from carminitenet16 import BATCH, ROOT, STEPS, F, Net, development, g, prepare, rotate, tensor, torch, truth
from mimetitefocus16 import m
from raspiteroster16 import FILE as LAW
from raspiteroster16 import SETS

FILE = ROOT / "raspitenet-clock-local.npz"


class Clock(Net):
    def __init__(self, n, d):
        super().__init__(n, d)
        self.head = torch.nn.Parameter(torch.randn(n, 16, 6, device="cuda") * 0.325)

    def forward(self, x):
        h = super().forward(x).reshape(x.shape[0], -1, 10, 3, 2)
        return F.pad(h, (1, 0))


def history(z):
    with np.load(RAYS) as f:
        ix = align(f, z)
        pose = f["pose"][ix]
        age = f["age"][ix]
        stride = f["stride"][ix]
    at = z["r"].astype(np.int64) * 10**7 + z["t"]
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        key = f["r"].astype(np.int64) * 10**7 + f["tick"]
        a = np.searchsorted(key, at, "right") - 1
        off = f["off"]
        grid = f["x"]
        past = at - age - key[a]
        b = np.searchsorted(off, past - 8, "right") - 1
        c = np.searchsorted(off, off[b] - 8, "right") - 1
        valid = (b >= 0) & (c >= 0) & (past - off[b] <= 24) & (off[b] - off[c] <= 24)
        one = grid[a, b]
        two = grid[a, c]
    v = (one[:, :, :3] - two[:, :, :3]) / (off[b] - off[c]).clip(1)[:, None, None]
    s = np.linalg.norm(stride, axis=2)
    speed = np.linalg.norm(v, axis=2)
    good = valid[:, None] & (speed <= 5) & (one[:, :, 5] > 0) & (two[:, :, 5] > 0) & z["live"]
    turn = np.abs((pose[:, :, 3] - one[:, :, 3] + 180) % 360 - 180)
    prior = np.abs((one[:, :, 3] - two[:, :, 3] + 180) % 360 - 180)
    kin = np.stack(
        [
            good,
            speed / 4,
            (speed - s) / 4,
            (speed > 1) & (s < 0.4),
            (v * stride).sum(2) / 16,
            np.linalg.norm(stride - v, axis=2) / 4,
        ],
        2,
    )
    angle = np.stack([turn.clip(0, 45) / 45, prior.clip(0, 45) / 45, pose[:, :, 11], pose[:, :, 11] - one[:, :, 11]], 2)
    return np.nan_to_num(np.concatenate([kin, angle], 2)) * good[:, :, None]


def features(inputs, z):
    base = design(inputs, z)("full")
    h = history(z)
    peer = rotate(z["live"])

    def make(name):
        t = h[np.arange(len(h))[:, None], peer] if name == "wrong" else h.copy()
        if name in ("base", "turn"):
            t[:, :, :6] = 0
        if name in ("base", "brake"):
            t[:, :, 6:] = 0
        return torch.cat([base, tensor(t.astype("f"))], 2)

    return make


def fit(x, y, live, tr, te, seed):
    torch.manual_seed(seed)
    net = Clock(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(x[ix].flatten(1, 2))
        a = y[ix]
        early = a[..., 4]
        target = torch.stack([1 - a[..., 0], early, a[..., 0] - early], -1)
        weight = torch.stack([torch.ones_like(early), 1 - a[..., 3], a[..., 3]], -1) * live[ix][..., None]
        loss = -(v.log_softmax(-1) * target[..., None, :] * weight[..., None]).sum()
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
        rows = []
        for j in ix.split(512, 1):
            rows.append(net(x[j].flatten(1, 2)).softmax(-1))
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def rates(f, split, name):
    return (f[split + "_" + name][:, 36:100].reshape(-1, 2, 32) @ SETS).reshape(-1, 10).clip(0, 1)


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    make = features(inputs, z)
    live = tensor(z["live"].astype("f"))
    y = tensor(truth(z))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(LAW) as f:
        for k in save:
            np.testing.assert_array_equal(save[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            for name in ("base", "brake", "turn", "full", "wrong"):
                x = make(name)
                p = np.mean([fit(x, y, live, tr, te, s) for s in (131, 132, 133)], 0)
                np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
                save[split + "_" + name] = p[:, :, :, 1:].astype("f2")
                print(split, name, round(time.monotonic() - start, 2), p[:, :, 0][z["live"]].mean(0), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
