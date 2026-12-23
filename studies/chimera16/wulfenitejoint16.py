"""Wulfenite. Integrate plants and round outcomes over casualty laws.
Train with actual two-second T and CT deaths. Evaluate every held
state consistent with the forecast casualty law, including nothing
happening. Direct masks the state inputs. Net uses only the margin.
The four-seed counts come from Mimetite. Fit plant equations only
on preplant training data. Score predictions on all preplant misses.
"""

import time

import numpy as np
from mimetiteseed16 import FILE as REF
from pyromorphitenet16 import targets
from wulfenitecover16 import extra
from wulfenitenet16 import BATCH, ROOT, STEPS, F, Net, development, g, labels, load, prepare, tensor, torch

FILE = ROOT / "wulfenitejoint-branches-local.npz"


def changes(name):
    i, j = np.indices((6, 6)).reshape(2, -1)
    x = np.c_[j - i, i, j, np.minimum(i, j)].astype("f")
    if name == "direct":
        x *= 0
    if name == "net":
        x[:, 1:] = 0
    return tensor(x)


def fit(x, y, tr, te, seed, actual, mass, name):
    torch.manual_seed(seed)
    net = Net(len(tr), x.shape[-1] + 4)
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
            base = x[j].unsqueeze(2).expand(-1, -1, 36, -1)
            branch = q[None, None].expand(*base.shape[:2], -1, -1)
            design = torch.cat([base, branch], 3).flatten(1, 2)
            p = net(design).sigmoid().reshape(*base.shape[:3], 5)
            via = (1 - p[..., 1]) * p[..., 3] + p[..., 1] * p[..., 4]
            pred = torch.cat([p[..., :3], via[..., None]], 3)
            value = (pred * mass[j][..., None]).sum(2)
            rows.append(value)
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    inputs, z = prepare()
    w = load(z)
    lag = labels(z, w, d)
    keep = lag > 0
    make = extra(z, w, inputs)
    dead = targets(z)[-1]
    actual = tensor((6 * dead[:, :5].sum(1) + dead[:, 5:].sum(1))[keep])
    y = tensor(np.c_[lag <= 320, lag <= 640, z["win"] == (z["u"] < 5)][keep].astype("f"))
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f:
        for k in save:
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            mass = tensor(p)
            for name, features, mode in [
                ("direct", "fight", "direct"),
                ("net", "fight", "net"),
                ("joint", "fight", "joint"),
                ("all", "all", "joint"),
                ("base", "base", "joint"),
                ("wrong", "wrong", "joint"),
            ]:
                if split != "strict" and name in ("net", "wrong"):
                    continue
                x = make(features)[tensor(keep)]
                v = np.mean(
                    [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, mode) for seed in (811, 812, 813)], 0
                )
                assert np.isfinite(v).all()
                save[split + "_" + name] = v
                print(
                    split,
                    name,
                    round(time.monotonic() - start, 2),
                    ((v[:, :3] - y.cpu().numpy()) ** 2).mean(0),
                    flush=True,
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
