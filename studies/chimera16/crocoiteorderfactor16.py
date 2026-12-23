"""Factor paired order into timing bins and within-bin precedence.
Train a shared trunk with four structurally masked order heads for
both-hit bins. Reweight sampling by distinct trios within round.
No future labels included in inference.
"""

import time

import numpy as np
from crocoiteordernet16 import ROOT, F, Net, development, enrich, g, labels, order, prepare, reports, tensor, torch

FILE = ROOT / "crocoiteorderfactor-inner-local.npz"
BATCH = 96
STEPS = 420
DUAL = [4, 5, 7, 8]
SINGLE = [0, 1, 2, 3, 6]
DEST = [0, 3, 4, 1, 2]


def mask():
    # gap classes rival short, rival long, helper short, helper long, tie
    return np.array([[1, 0, 1, 0, 1], [1, 1, 0, 0, 0], [0, 0, 1, 1, 0], [1, 1, 1, 1, 1]], bool)


def combine(p, c):
    q = np.zeros((len(p), 10))
    q[:, DEST] = p[:, SINGLE]
    q[:, 5:] = (p[:, DUAL, None] * c).sum(1)
    np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
    return q


def weights(z, data):
    ix = data["ix"]
    r = z["r"][ix]
    keys = np.c_[r, z["t"][ix], data["player"], data["helper"], data["rival"]]
    _, rev, count = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    w = 1 / count[rev.ravel()]
    return w / np.bincount(r, w)[r]


class Joint(Net):
    def __init__(self, n, d):
        super().__init__(n, d)
        self.head = torch.nn.Parameter(torch.randn(n, 16, 48, device="cuda") * 0.325)
        ok = np.zeros((6, 9), bool)
        ok[:2] = True
        ok[2:, 1:6] = mask()
        self.valid = tensor(ok)

    def forward(self, x):
        h = super().forward(x).reshape(*x.shape[:2], 6, 8)
        return F.pad(h, (1, 0)).masked_fill(~self.valid, -1e4)


def fit(x, y, live, tr, te, seed):
    torch.manual_seed(seed)
    net = Joint(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(
        np.stack(
            [
                rng.choice(np.flatnonzero(h), (STEPS, BATCH), p=live[h] / live[h].sum() if live is not None else None)
                for h in tr
            ]
        )
    )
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
    bins, _, a, h = labels(z, data)
    y = order(a, h)
    shot = reports(z, data, "full")[0]
    target = np.zeros((len(y), 6, 9), "f")
    target[:, 0] = np.eye(9)[bins]
    target[:, 1] = np.eye(9)[shot]
    for j, v in enumerate(DUAL):
        i = bins == v
        assert mask()[j, y[i] - 5].all()
        target[i, j + 2, y[i] - 4] = 1
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    ix = data["ix"]
    w = weights(z, data)
    x = make("weapons")
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for name, wt in [("row", None), ("round", w), ("sqrt", np.sqrt(w)), ("noshot", None)]:
            tar = target.copy()
            if name == "noshot":
                tar[:, 1] = 0
            t = tensor(tar)
            p = np.mean([fit(x, t, wt, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
            c = p[:, 2:, 1:6]
            q = combine(p[:, 0], c)
            save[split + "_" + name] = q
            save[split + "_" + name + "inner"] = c
            save[split + "_" + name + "bins"] = p[:, 0]
            print(split, name, round(time.monotonic() - start, 2), ((q - np.eye(10)[y]) ** 2).sum(1).mean(), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
