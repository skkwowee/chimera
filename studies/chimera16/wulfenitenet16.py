"""Wulfenite. Does a forecast plant improve round prediction?
Development misses. Predict plant within 5s and 10s, T win, and
conditional T win with and without a plant in 10s. Never expose
future plant time or location as an input. Exclude completed plants
at both fit and evaluation. Same architecture for all input controls.
"""

import time

import numpy as np
from adamitenet16 import RAYS, align
from history16 import DEST
from mimetiteweight16 import ROOT, F, development, g, prepare, tensor, torch
from pyromorphitebomb16 import inventory, load, objective, rotate

FILE = ROOT / "wulfenitenet-plant-local.npz"
BATCH = 64
STEPS = 320


def labels(z, w, d):
    lag = np.full(len(z["r"]), 1e6)
    meta = d.iloc[z["r"]].reset_index(drop=True)
    for (s, demo), i in meta.groupby(["series", "demo"]).indices.items():
        rn = meta["round"].to_numpy()[i] - 1
        event = np.load(DEST / "clock_local" / f"{s}_{demo}.npy")[rn, 0]
        lag[i] = np.where(np.isfinite(event), event - 64 * w["seconds"][i], 1e6)
    np.testing.assert_array_equal(lag <= 0, w["post"])
    return lag


def context(z, w):
    a, b = objective(z, w)
    linear = objective(z, w, 1)[0]
    c4, kit = inventory(z, w)
    peer = rotate(z["live"])
    with np.load(RAYS) as f:
        pose = f["pose"][align(f, z)]
    live = z["live"]
    mats = (
        np.stack([live, pose[:, :, 5] / 100, pose[:, :, 7] / 4500, pose[:, :, 6] / 100, pose[:, :, 7] > 2898], 2)
        * live[:, :, None]
    )
    t = mats[:, :5].sum(1)
    c = mats[:, 5:].sum(1)
    sec = w["seconds"] / 115
    core = np.c_[
        np.ones(len(t)), t / 5, c / 5, t - c, sec, sec**3, z["u"] < 5, np.log((t[:, 0] + 0.5) / (c[:, 0] + 0.5))
    ]

    def make(name):
        x = linear if name == "line" else a
        holder = c4 if name != "wrong" else np.take_along_axis(c4, peer, 1)

        def reach(q):
            return np.c_[q[:, :5].max(1), q[:, 5:].max(1), q[:, :5].sum(1) / 3, q[:, 5:].sum(1) / 3]

        carrier = np.c_[holder.any(1), (holder[:, :, None] * x).sum(1), kit.sum(1) / 5]
        move = reach(b) - reach(a)
        if name in ("base", "route"):
            carrier *= 0
        if name not in ("motion", "reverse"):
            move *= 0
        if name == "reverse":
            move = -move
        return tensor(np.c_[core, reach(x) * (name != "base"), carrier, move].astype("f"))

    return make


class Net(torch.nn.Module):
    def __init__(self, n, d):
        super().__init__()

        def layer(i, j):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * 1.3 / i**0.5)

        self.one = layer(d, 32)
        self.two = layer(32, 16)
        self.head = layer(16, 5)

    def forward(self, x):
        h = F.dropout(F.silu(x @ self.one), 0.15, self.training)
        return F.silu(h @ self.two) @ self.head


def fit(x, y, tr, te, seed):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(x[ix])
        truth = y[ix]
        win = truth[..., 2]
        choose = torch.where(truth[..., 1] > 0, v[..., 4], v[..., 3])
        loss = F.binary_cross_entropy_with_logits(
            v[..., :3], truth, reduction="sum"
        ) + F.binary_cross_entropy_with_logits(choose, win, reduction="sum")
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
        p = torch.cat([net(x[j]).sigmoid() for j in ix.split(1024, 1)], 1)[valid][tensor(np.argsort(np.where(te)[1]))]
        return torch.cat([p, ((1 - p[:, 1]) * p[:, 3] + p[:, 1] * p[:, 4])[:, None]], 1).cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    _, z = prepare()
    w = load(z)
    lag = labels(z, w, d)
    keep = lag > 0
    print("pre", keep.sum(), "within 10", ((lag <= 640) & keep).sum(), flush=True)
    make = context(z, w)
    y = tensor(np.c_[lag <= 320, lag <= 640, z["win"] == (z["u"] < 5)][keep].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("base", "route", "full", "line", "wrong", "motion"):
            if split != "strict" and name not in ("base", "route", "full", "wrong"):
                continue
            x = make(name)[tensor(keep)]
            v = np.mean([fit(x, y, tr[:, keep], te[:, keep], seed) for seed in (811, 812, 813)], 0)
            assert np.isfinite(v).all()
            save[split + "_" + name] = v
            print(
                split, name, round(time.monotonic() - start, 2), ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0), flush=True
            )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
