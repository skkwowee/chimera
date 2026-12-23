"""Stolzite. Condition explicitly on whether the carrier falls.
Train on the realized holder and both casualty counts. At evaluation
couple the Pyromorphite carrier marginal to the joint casualty law by
T casualty count. This assumes conditional independence of the holder
outcome and CT count given T count. Rotate only the held assignment.
"""

import time

import numpy as np
from mimetiteseed16 import FILE as REF
from pyromorphitenet16 import FILE as OLD
from pyromorphitenet16 import SETS
from pyromorphitescore16 import COUNT, distributions
from stolzitenet16 import arms, inventory, outcomes
from wulfenitenet16 import BATCH, ROOT, STEPS, F, Net, development, g, load, prepare, tensor, torch

FILE = ROOT / "stolzitebranch-outcomes-local.npz"


def changes(name):
    i, j, h = np.indices((6, 6, 2)).reshape(3, -1)
    return tensor(np.c_[j - i, i, j, np.minimum(i, j), h * (name == "full")].astype("f"))


def fit(x, y, tr, te, seed, actual, mass, name):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1] + 5)
    q = changes(name)
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(torch.cat([x[ix], q[actual[ix]]], 2))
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
        rows = []
        for j in ix.split(128, 1):
            base = x[j].unsqueeze(2).expand(-1, -1, 72, -1)
            branch = q[None, None].expand(*base.shape[:2], -1, -1)
            design = torch.cat([base, branch], 3).flatten(1, 2)
            p = net(design).sigmoid().reshape(*base.shape[:3], 5)
            via = (1 - p[..., 1]) * p[..., 3] + p[..., 1] * p[..., 4]
            pred = torch.cat([p[..., :3], via[..., None]], 3)
            value = torch.einsum("blhc,blhk->blkc", pred, mass[j])
            rows.append(value)
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    keep, truth, dead = outcomes(z, w, d)
    make = arms(z, w, inputs)
    c4 = inventory(z, w)[0]
    carrier = c4[keep, :5]
    x = make("full")[tensor(keep)]
    actual = tensor((12 * dead[:, :5].sum(1) + 2 * dead[:, 5:].sum(1) + (dead * c4).sum(1))[keep])
    y = tensor(truth)
    print(len(truth), truth.mean(0))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f, np.load(OLD) as old:
        for k in save:
            np.testing.assert_array_equal(z[k], old[k])
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            laws = distributions(old[split][keep], z["live"][keep])
            parts = []
            for key in ("named", "flat", "wrong"):
                t = laws[key][:, 0, :]
                freq = t @ np.eye(6)[COUNT]
                joint = (t * (carrier @ SETS.T)) @ np.eye(6)[COUNT]
                share = joint / freq.clip(min=1e-20)
                lost = p.reshape(-1, 6, 6) * share[:, :, None]
                parts.append(np.stack([p - lost.reshape(-1, 36), lost.reshape(-1, 36)], 2).reshape(-1, 72))
            mass = tensor(np.stack(parts, 2).astype("f"))
            for name in ("base", "full"):
                v = np.mean(
                    [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, name) for seed in (811, 812, 813)], 0
                )
                assert np.isfinite(v).all()
                if name == "base":
                    np.testing.assert_allclose(v[:, 0], v[:, 1], atol=3e-6)
                for j, label in enumerate(("full", "flat", "wrong") if name == "full" else ("base",)):
                    save[split + "_" + label] = v[:, j]
                    print(
                        split,
                        label,
                        round(time.monotonic() - start, 2),
                        ((v[:, j, :3] - truth) ** 2).mean(0),
                        flush=True,
                    )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
