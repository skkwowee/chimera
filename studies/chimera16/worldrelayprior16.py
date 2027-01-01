"""First damage supervision with fold-local shuffles and pre-contact history."""

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from worldrelaycontest16 import contest
from worldrelayinstant16 import OUT, readout


def history(*args):
    x, out = contest(*args)
    log, keys, clock, actor = args[-4:]
    rows = []
    for key, c, k, b in zip(keys, clock, actor, args[3], strict=True):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, w, gun, kind, hp = log[lo:hi].T
        lag = c - tick
        valid = (lag >= 0) & (lag < 32) & (gun == 1) & (p >= 0) & (p < 10)
        row = []
        for a, r in [(k, b), (b, k)]:
            fire = valid & (kind == 2) & (p == a)
            hurt = valid & (kind == 0) & (hp > 0) & (w == a) & (p // 5 != a // 5)
            row.extend([fire.sum() / 6, (lag[fire] < 8).sum() / 2])
            for m in (hurt, hurt & (p == r), hurt & (p != r)):
                row.extend([hp[m].sum() / 100, np.exp(-lag[m] / 8).max(initial=0)])
        rows.append(row)
    return x, np.array(rows), out[:, 0, 0]


def gpu(x):
    return torch.as_tensor(x, device="cuda", dtype=torch.float32)


def fit(x, h, y, z, tr, te, group):
    torch.manual_seed(160)
    d = x.shape[1]
    names = ["direct", "damage", "shuffle1", "shuffle2", "shuffle3", "shots", "hurt", "pair", "pair_aux", "other"]
    n = len(names)
    masks = np.zeros((n, 16))
    for start in (0, 8):
        masks[5:, start : start + 2] = 1
        masks[6:, start + 2 : start + 4] = 1
        masks[7:9, start + 4 : start + 6] = 1
        masks[9, start + 6 : start + 8] = 1
    data = torch.cat([gpu(x).expand(n, -1, -1), gpu(h) * gpu(masks)[:, None]], 2).repeat_interleave(8, 0)
    labels = np.tile(z[tr], (n, 1))
    for j in range(2, 5):
        rng = np.random.default_rng(160 + j)
        for g in np.unique(group[tr]):
            idx = np.flatnonzero(group[tr] == g)
            labels[j, idx] = rng.permutation(labels[j, idx])
        np.testing.assert_array_equal(np.sort(labels[j]), np.sort(z[tr]))
    aux = gpu(np.eye(4)[labels]).repeat_interleave(8, 0)
    weights = gpu([0, 0.5, 0.5, 0.5, 0.5, 0, 0, 0, 0.5, 0]).repeat_interleave(8)[:, None]

    def init(m, k):
        return (torch.randn(16, m, k, device="cuda") * (0.5 / m**0.5))[:8].repeat(n, 1, 1)

    hidden = F.pad(init(d, 16), (0, 0, 0, 16)).requires_grad_()
    head = init(17, 9).requires_grad_()
    optimizer = torch.optim.Adam([hidden, head], lr=0.025)

    def forward(a):
        v = torch.tanh(a @ hidden)
        return torch.cat([v, torch.ones_like(v[:, :, :1])], 2) @ head

    a = data[:, tr]
    b = gpu(y[tr]).expand(8 * n, -1)
    for _ in range(45):
        q = forward(a)
        loss = F.binary_cross_entropy_with_logits(q[:, :, 0], b, reduction="none") - weights * (
            q[:, :, 1:5].log_softmax(2) * aux
        ).sum(2)
        optimizer.zero_grad()
        loss.mean(1).sum().backward()
        optimizer.step()
    with torch.no_grad():
        pred = forward(data[:, te])[:, :, 0].sigmoid().reshape(n, 8, -1).mean(1)
    return names, pred.cpu().numpy(), (labels[2:5] != z[tr]).mean()


def run():
    d, k, _, _, (x, h, z), _ = readout(history)
    y = d.win.to_numpy() == (k < 5)
    print("any pair damage, other", (h[:, [4, 12]] > 0).any(1).sum(), (h[:, [6, 14]] > 0).any(1).sum())
    group = np.unique(x[:, [1, 6, 10, 13]], axis=0, return_inverse=True)[1].reshape(-1)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    denom = boot(np.ones(len(y)))
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        pred = np.full((10, len(y)), np.nan)
        changed = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not (tr & te).any()
            names, pred[:, te], rate = fit(x, h, y, z, tr, te, group)
            changed.append(rate)
        assert np.isfinite(pred).all()
        loss = (pred - y) ** 2
        loss = np.vstack([loss, loss[2:5].mean(0)])
        names.append("mean_shuffle_loss")
        for m, r in [(1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 5), (7, 6), (8, 7), (9, 6), (7, 9), (8, 0), (1, 10)]:
            diff = loss[m] - loss[r]
            low, high = np.quantile(boot(diff) / denom, [0.025, 0.975])
            rows.append(
                dict(
                    split=split,
                    model=names[m],
                    ref=names[r],
                    brier=loss[m].mean(),
                    baseline=loss[r].mean(),
                    delta=diff.mean(),
                    low=low,
                    high=high,
                    shuffle_change=np.mean(changed),
                )
            )
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    old = pd.read_csv(OUT / "worldrelaycontest16_scores.csv")
    old = old[(old.event == "damage") & (old.model == "aux_only")]
    np.testing.assert_allclose(
        df[(df.model == "damage") & (df.ref == "direct")][["brier", "baseline"]], old[["brier", "baseline"]], atol=1e-6
    )
    df.to_csv(OUT / "worldrelayprior16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
