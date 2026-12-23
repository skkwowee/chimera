"""Crocoite order. Forecast who lands the first hit and the reply gap.
Both gun reports and firearm damage use ten classes. The two guns may
fire at anyone. Count only rival to focal and helper to rival injuries.
Same-tick events are unresolved. No future participation requirement.
"""

import time

import numpy as np
from crocoitefirenet16 import LAW, ROOT, F, Net, development, enrich, g, labels, law, prepare, reports, tensor, torch

FILE = ROOT / "crocoiteordernet-first-local.npz"
BATCH = 96
STEPS = 420


def order(a, h):
    # Neither, rival alone early/late, helper alone early/late,
    # rival first short/long, helper first short/long, same tick.
    both = (a <= 64) & (h <= 64)
    return np.select(
        [(a <= 64) & ~both, (h <= 64) & ~both, both & (a < h), both & (h < a), both],
        [1 + (a > 16), 3 + (h > 16), 5 + ((h.astype(int) - a) > 16), 7 + ((a.astype(int) - h) > 16), 9],
        default=0,
    )


class Joint(Net):
    def __init__(self, n, d):
        super().__init__(n, d)
        self.head = torch.nn.Parameter(torch.randn(n, 16, 144, device="cuda") * 0.325)

    def forward(self, x):
        h = super().forward(x).reshape(*x.shape[:2], 16, 9)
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
    y = order(a, b)
    print("classes", np.bincount(y))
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
                _, o, u = reports(z, data, name)
                shot = order(o, u)
                hit = np.eye(10)[y]
                target = tensor(
                    np.concatenate(
                        [
                            hit[:, None],
                            np.eye(10)[shot, None],
                            np.eye(10)[shot, :, None] * hit[:, None],
                            np.eye(4)[state, :, None] * hit[:, None],
                        ],
                        1,
                    ).astype("f")
                )
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 2:12] * p[:, 1, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                if name in ("full", "base"):
                    prefix = split + ("_" if name == "full" else "_bare")
                    save[prefix + "direct"] = p[:, 0]
                    save[prefix + "report"] = p[:, 1]
                    save[prefix + "conditional"] = p[:, 12:]
                    save[prefix + "survival"] = (p[:, 12:] * mass[:, :, None]).sum(1)
                    save[prefix + "given"] = p[:, 2:12]
                print(split, name, round(time.monotonic() - start, 2), ((q - hit) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
