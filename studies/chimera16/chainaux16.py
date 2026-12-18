"""Share a pair encoder across first-loss scoring and historical turns toward frozen bearings."""

import numpy as np
import pandas as pd
import torch
from competition16 import degrees
from fallpair16 import labels
from firstrike16 import I, J, angles
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from torch import nn


def frame(h, seen, t):
    x = h[:, t]
    live = x[:, :, 5] > 0
    valid = live[:, I] & live[:, J]
    dist, aim = angles(x)
    prev = x.copy()
    prev[:, :, 3:5] = h[:, t - 1, :, 3:5]
    error = degrees(x)[:, I, J]
    view = seen[:, t]
    new = view & ~seen[:, t - 1]
    obs = view[:, I, J]
    direct = np.dstack(
        [
            error / 180,
            (degrees(prev)[:, I, J] - error) / 90,
            np.exp(-dist[:, I, J] / 700),
            aim[:, I, J],
            aim[:, J, I],
            obs,
            view[:, J, I],
            new[:, I, J],
            x[:, I, 5] / 100,
            x[:, J, 5] / 100,
            x[:, I, 7] / 5000,
            x[:, J, 7] / 5000,
            x[:, I, 13],
            np.broadcast_to(I < 5, error.shape),
        ]
    ).astype("f")
    mids = I[:, None] // 5 * 5 + (I[:, None] + np.arange(1, 5)) % 5
    mask = live[:, mids]
    near = np.exp(-dist[:, I[:, None], mids] / 600) * mask
    # Cyclically rotate messages over live teammates, excluding the observer.
    pos = np.broadcast_to(np.arange(4), mask.shape)
    alt = pos.copy()
    for s in (3, 2, 1):
        alt = np.where(mask & np.roll(mask, -s, axis=2), (pos + s) % 4, alt)
    assert np.array_equal(np.sort(alt, axis=2), pos)
    actual = []
    shuffled = []
    for z in (view, new, aim, view * aim, seen[:, t - 1]):
        message = z[:, mids, J[:, None]] * mask
        actual.append((message * near).max(2))
        shuffled.append((np.take_along_axis(message, alt, 2) * near).max(2))
    if t < -1:
        nxt = x.copy()
        nxt[:, :, 3:5] = h[:, t + 1, :, 3:5]
        turn = error - degrees(nxt)[:, I, J] > 10
        eligible = valid & (h[:, t + 1, I, 5] > 0) & ~obs & (error > 10)
    else:
        turn = eligible = np.zeros_like(valid)
    return [direct, np.stack(actual, 2), np.stack(shuffled, 2), valid, turn, eligible]


def run(x, valid, turn, eligible, y, tr, te, aux):
    torch.manual_seed(42)
    net = nn.Sequential(nn.Linear(x.shape[-1], 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 2)).cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=0.008)
    train = torch.as_tensor(tr.copy(), device="cuda")
    pairs = train[y[train].any(1)]
    for _ in range(200):
        a = pairs[torch.randint(len(pairs), (384,), device="cuda")]
        b = train[torch.randint(len(train), (384,), device="cuda")]
        t = torch.randint(3, (384,), device="cuda")
        logits = net(x[a, 3])[..., 0].masked_fill(~valid[a, 3], -100)
        loss = nn.functional.cross_entropy(logits, y[a].float().argmax(1))
        if aux:
            mask = eligible[b, t]
            z = net(x[b, t])[..., 1]
            ce = nn.functional.binary_cross_entropy_with_logits(z, turn[b, t].float(), reduction="none")
            loss = loss + 2 * (ce * mask).sum() / mask.sum().clamp(min=1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = net(x[te])
        return p[:, 3, :, 0].masked_fill(~valid[te, 3], -100).softmax(1).cpu().numpy(), p[
            :, :3, :, 1
        ].sigmoid().cpu().numpy()


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    blocks = [frame(h, seen, t) for t in (-4, -3, -2, -1)]
    direct, chain, peer, valid, turn, eligible = [
        torch.as_tensor(np.stack(z, 1), device="cuda") for z in zip(*blocks, strict=True)
    ]
    del blocks
    target = labels(valid[:, 3].cpu().numpy())
    y = torch.as_tensor(target, device="cuda")
    use = eligible[:n, :3].cpu().numpy()
    truth = turn[:n, :3].cpu().numpy()
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"fallcredit-{split}-local.npz")
        pred = data["pred"]
        mass = data["joint"].reshape(n, 2, 25).sum(2, keepdims=True)
        for name, z in (("direct", chain * 0), ("chain", chain), ("peer", peer), ("no_aux", chain)):
            x = torch.cat([direct, z.float()], 3)
            p = np.full((n, 50), np.nan)
            q = np.full((n, 3, 50), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                p[te], q[te] = run(x, valid, turn, eligible, y, tr, te.copy(), name != "no_aux")
            assert np.isfinite(p).all()
            b = p.reshape(n, 2, 25)
            joint = (b * mass / b.sum(2, keepdims=True).clip(min=1e-30)).reshape(n, 50)
            if name == "direct":
                ref = joint
            update = ((joint - ref) * data["value"]).sum(1)
            forecast = np.clip(pred + update, 0, 1)
            win = dev.win.to_numpy()
            rows.append(
                dict(
                    split=split,
                    mode=name,
                    turn_brier=np.mean((q[use] - truth[use]) ** 2) if name != "no_aux" else np.nan,
                    pair_nll=-np.log(p[target[:n]]).mean(),
                    **score(forecast, win, w),
                    **interval(dev, w, (pred - win) ** 2 - (forecast - win) ** 2),
                )
            )
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(OUT / "chainaux.csv", index=False)


if __name__ == "__main__":
    main()
