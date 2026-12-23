"""Crocoite fire. First gun reports of rival and helper as latent events.
Learn direct damage, report timing, damage given reports, and damage
given survival with shared weights. Integrate predicted mass only.
The report labels are shooter-specific and have no intended target.
"""

import time

import numpy as np
from adamitenet16 import k
from carminitenet16 import ROOT, F, Net, development, g, prepare, rotate, tensor, torch
from johannsenitenet16 import forward
from pyromorphitenet16 import FILE as LAW

FILE = ROOT / "crocoitefirenet-report-local.npz"
BATCH = 96
STEPS = 420


from crocoiteequip16 import enrich
from crocoitenet16 import labels, law


def reports(z, data, mode):
    ix = data["ix"]
    c = k.events()
    peer = rotate(z["live"])

    def lag(key):
        u = data[key]
        if mode == "wrong":
            u = peer[ix, u]
        at = (100 * z["r"][ix].astype(np.int64) + u) * 10**7 + z["t"][ix]
        t = forward(c, at, "shot")
        if mode == "late":
            t = forward(c, at + 16, "shot")
        return t

    a, h = lag("rival"), lag("helper")

    def binning(t):
        return (t <= 64).astype(int) + (t > 16) * (t <= 64)

    return 3 * binning(a) + binning(h), a, h


class Joint(Net):
    def __init__(self, n, d):
        super().__init__(n, d)
        self.head = torch.nn.Parameter(torch.randn(n, 16, 120, device="cuda") * 0.325)

    def forward(self, x):
        h = super().forward(x).reshape(*x.shape[:2], 15, 8)
        return F.pad(h, (1, 0))


def fit(x, y, live, tr, te, seed):
    torch.manual_seed(seed)
    net = Joint(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(x[ix]).log_softmax(-1)
        loss = -(v * y[ix]).sum()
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
            rows.append(net(x[j]).softmax(-1))
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = enrich(inputs, z)
    y, state, a, b = labels(z, data)
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    ix = data["ix"]
    with np.load(LAW) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f, split, data)
            for name in ("full", "wrong", "late", "base"):
                if split != "strict" and name in ("wrong", "late"):
                    continue
                x = make("base" if name == "base" else "weapons")
                shot, _, _ = reports(z, data, name)
                hit = np.eye(9)[y]
                target = tensor(
                    np.concatenate(
                        [
                            hit[:, None],
                            np.eye(9)[shot, None],
                            np.eye(9)[shot, :, None] * hit[:, None],
                            np.eye(4)[state, :, None] * hit[:, None],
                        ],
                        1,
                    ).astype("f")
                )
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 2:11] * p[:, 1, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                if name in ("full", "base"):
                    prefix = split + ("_" if name == "full" else "_bare")
                    save[prefix + "direct"] = p[:, 0]
                    save[prefix + "report"] = p[:, 1]
                    save[prefix + "conditional"] = p[:, 11:]
                    save[prefix + "survival"] = (p[:, 11:] * mass[:, :, None]).sum(1)
                    save[prefix + "given"] = p[:, 2:11]
                print(split, name, round(time.monotonic() - start, 2), ((q - hit) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
