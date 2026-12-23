"""Anonymous sites, players shared within sides. Learn if the next
12 seconds include a plant. Compare direct win training with and
without plant supervision and a conditional mixture. Site identity,
future plant coordinates and future movement are never inputs.
"""

import time

import numpy as np
from crocoiteaidarmor16 import designs
from crocoiteaidnet16 import ROOT, design, development, g, keys, m, rotate, sample, tensor, torch
from seleniteview16 import approach

F = torch.nn.functional
FILE = ROOT / "crocoitebuysite-plant-local.npz"
STEPS = 280
BATCH = 64


def target(z):
    with np.load(m.OUT / "refugegrid-local.npz") as f:
        ix = keys(f["r"], f["tick"], f["i"], f["j"])
        order = np.argsort(ix)
        key = keys(z["r"], z["tick"], z["i"], z["j"])
        pos = order[np.searchsorted(ix[order], key)]
        np.testing.assert_array_equal(ix[order], np.sort(ix))
        np.testing.assert_array_equal(ix[pos], key)
        lag = f["plant"][pos] - z["t"]
        assert (lag > 0).all()
        return lag


def features(d, z):
    live = z["live"]
    peer = rotate(live)
    q = np.arange(len(live))[:, None]

    def route(h):
        return approach(d, dict(x=z["x"][:, [h, h]], r=z["r"], live=live))

    now = route(2)
    old = route(0)
    x = z["x"][:, 2]
    angle = z["angle"][:, 2]
    visible = z["clear"][:, 2]
    aim = np.exp(-angle / 10) * visible
    outgoing = aim.max(2)
    incoming = aim.max(1)
    vel = np.linalg.norm(x[:, :, :3] - z["x"][:, 0, :, :3], axis=2)
    edges = design(z)("full").cpu().numpy().reshape(len(x), 5, 5, -1)
    sound = np.concatenate([edges[:, :, :, -16:-8].max(2), edges[:, :, :, -8:].max(1)], 1)
    state = np.stack(
        [
            live,
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 4500,
            x[:, :, 9],
            x[:, :, 10],
            x[:, :, 11],
            x[:, :, 14] > 0,
            visible.any(1),
            visible.any(2),
            outgoing,
            incoming,
            vel.clip(0, 120) / 120,
        ],
        2,
    )

    def make(name):
        a = now[:, :, :, int(name == "line")]
        b = old[:, :, :, int(name == "line")]
        if name == "wrong":
            a, b = a[q, peer], b[q, peer]
        if name == "none":
            a, b = a * 0, b * 0
        if name == "static":
            b = a
        if name == "old":
            a = b
        v = np.concatenate([state, sound if name != "mute" else sound * 0], 2)
        out = np.concatenate([np.repeat(v[:, :, None], 2, 2), np.stack([a, a**3, (a - b).clip(-0.25, 0.25) * 5], 3)], 3)
        out = (out * live[:, :, None, None]).transpose(0, 2, 1, 3)
        assert np.isfinite(out).all()
        return tensor(out.astype("f"))

    return make


class Net(torch.nn.Module):
    def __init__(self, n, d, c):
        super().__init__()

        def layer(a, b):
            return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") * (1.25 / a**0.5))

        self.unit = layer(d, 16)
        self.site = layer(64, 24)
        self.hidden = layer(48 + c, 24)
        self.head = layer(24, 4)
        self.skip = layer(c, 4)

    def forward(self, x, c):
        n, t = x.shape[:2]
        v = F.silu(x.flatten(1, 3) @ self.unit).reshape(n, t, 2, 2, 5, 16)
        side = torch.cat([v.sum(4) / 3, v.amax(4)], 4).reshape(n, t * 2, 64)
        site = F.silu(side @ self.site).reshape(n, t, 2, 24)
        h = torch.cat([site.mean(2), site.amax(2), c], 2)
        return F.dropout(F.silu(h @ self.hidden), 0.2, self.training) @ self.head + c @ self.skip


def fit(x, c, y, delta, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1], c.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = net(x[ix], c[ix])

        def lossfn(pred, label):
            return F.binary_cross_entropy_with_logits(pred, label, reduction="sum")

        loss = lossfn(p[:, :, 0], y[ix])
        if mode != "direct":
            h = delta[ix]
            cond = torch.where(h.bool(), p[:, :, 3], p[:, :, 2])
            loss = loss + 0.45 * lossfn(p[:, :, 1], h) + 0.45 * lossfn(cond, y[ix])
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
        result = np.zeros((len(y), 3))
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            a, b, left, right = net(x[ids], c[ids]).sigmoid().unbind(2)
            out = torch.stack([a, b, left * (1 - b) + right * b], 2).cpu().numpy()
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    make = features(d, z)
    y = tensor(d.win.to_numpy()[z["r"]].astype("f"))
    plant = tensor((target(z) <= 768).astype("f"))
    core = designs(z)["armed"]
    scales = np.array([1, 1, 1, 1, 1, 1, 5, 5, 5, 5, 5, 5, 1, 1, 5, 5])
    c = tensor(np.c_[np.ones(len(core)), core / scales].astype("f"))
    save = {name: z[name] for name in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name in ("none", "route", "direct", "wrong", "line", "static", "old", "mute"):
            if split != "strict" and name not in ("none", "route", "direct", "wrong"):
                continue
            v = make(name)
            p = np.mean([fit(v, c, y, plant, tr, te, seed, name) for seed in (901, 902, 903)], 0)
            if name == "direct":
                p = p[:, :1]
            assert np.isfinite(p).all()
            save[split + "_" + name] = p
            print(split, name, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
