"""Wulfenite. Forecast plant jointly with net loss over several horizons.
Train the conditional event equations at four horizons. Preserve a
table of joint probabilities of plant and each two-second net casualty
margin. No held death or plant labels enter prediction.
"""

import time

import numpy as np
from mimetiteseed16 import FILE as REF
from pyromorphitenet16 import targets
from wulfenitecover16 import extra
from wulfenitejoint16 import FILE as PRIOR
from wulfenitejoint16 import changes
from wulfenitenet16 import BATCH, ROOT, STEPS, F, Net, development, g, labels, load, prepare, tensor, torch

FILE = ROOT / "wulfenitehorizon-law-local.npz"

SPAN = (5, 10, 20, 180)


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
            i, k = np.indices((6, 6)).reshape(2, -1)
            code = tensor(np.eye(11, dtype="f")[5 + k - i])
            value = (p[..., 1] * mass[j]) @ code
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
    save = {k: z[k] for k in ("r", "t", "u")}
    with np.load(REF) as f:
        for k in save:
            np.testing.assert_array_equal(z[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = f[split + "_none"][keep]
            np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
            mass = tensor(p)
            for name in ("fight", "base"):
                x = make(name)[tensor(keep)]
                for horizon in SPAN:
                    if name == "base" and horizon != 10:
                        continue
                    truth = np.c_[lag <= 320, lag <= 64 * horizon, z["win"] == (z["u"] < 5)][keep]
                    y = tensor(truth.astype("f"))
                    v = np.mean(
                        [fit(x, y, tr[:, keep], te[:, keep], seed, actual, mass, "joint") for seed in (811, 812, 813)],
                        0,
                    )
                    if horizon == 10:
                        with np.load(PRIOR) as old:
                            np.testing.assert_allclose(
                                v.sum(1), old[split + ("_joint" if name == "fight" else "_base")][:, 1], atol=2e-6
                            )
                    save[split + "_" + name + str(horizon)] = v
                    print(
                        split,
                        name,
                        horizon,
                        round(time.monotonic() - start, 2),
                        ((v.sum(1) - truth[:, 1]) ** 2).mean(),
                        flush=True,
                    )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
