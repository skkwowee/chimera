"""Directed firearm HP loss between helpers and the opponent. Development only."""

import argparse
import time

import numpy as np
import pandas as pd
import torch
from worldrelaygun16 import OUT, inputs, observations, rotate


def build(d, now, past, helpers, target, line, cover):
    c, x, m, _, _ = inputs(d, now, past, helpers, target, line, cover)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    amounts = np.zeros((len(d), 10, 2))
    clipped = 0
    for h, row in enumerate(d.itertuples(index=False)):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, v, gun, kind, hp = log[lo:hi].T
        dt = tick - row.stamp - 32
        valid = (kind == 0) & (hp > 0) & (dt > 0) & (dt <= 64) & (dt < row.exit_tick) & (v >= 0) & (v < 10)
        remaining = now[h, :, 5].astype(float)
        for t in np.unique(dt[valid]):
            for slot in np.unique(v[valid & (dt == t)]):
                sel = valid & (dt == t) & (v == slot)
                total = hp[sel].sum()
                frac = min(1, remaining[slot] / total)
                clipped += int(frac < 1 and sel.sum() > 1)
                remaining[slot] = max(0, remaining[slot] - total)
                for r in np.flatnonzero(sel & (gun == 1) & (a >= 0) & (a < 10)):
                    if slot == target[h] and m[h, a[r]]:
                        amounts[h, a[r], 0] += hp[r] * frac
                    if a[r] == target[h] and m[h, slot]:
                        amounts[h, slot, 1] += hp[r] * frac
    cap = (
        np.stack([np.broadcast_to(now[np.arange(len(d)), target, 5, None], m.shape), now[:, :, 5]], axis=2)
        * m[:, :, None]
    )
    assert (amounts <= cap + 1e-6).all()
    assert (amounts[:, :, 0].sum(1) <= cap[:, :, 0].max(1) + 1e-6).all()
    print("positive rows, shared overkill", (amounts.sum(1) > 0).sum(0), clipped, flush=True)
    return c, x, m, amounts / 100, cap / 100


def train(c, x, m, y, hp, cap, wt, masks, seed, joint=False):
    torch.manual_seed(seed)
    n = len(y)
    batch = len(masks)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device="cuda")

    weights = tensor(np.stack([wt * tr for tr, _ in masks])).repeat(3, 1)
    weights /= weights.sum(1, keepdim=True)
    aux = tensor([0, 1, 1]).repeat_interleave(batch)[:, None]
    use = tensor([0, 0, 1]).repeat_interleave(batch)[:, None]
    c, x, m, y, hp, cap = map(tensor, [c, x, m, y, hp, cap])
    params = []

    def layer(a, b):
        p = torch.nn.Parameter((torch.randn(1, a, b, device="cuda") / np.sqrt(a)).repeat(3 * batch, 1, 1))
        bias = torch.nn.Parameter(torch.zeros(3 * batch, 1, b, device="cuda"))
        params.extend([p, bias])
        return lambda v: v @ p + bias

    enc = layer(x.shape[-1], 12)
    state = layer(c.shape[-1], 12)
    damage = layer(12, 2)
    winner = layer(24, 1)
    slope = torch.nn.Parameter(torch.zeros(3 * batch, 1, device="cuda"))
    params.append(slope)

    if joint:
        occurrence = layer(12, 4)
        offset = tensor([0, -4, -4, -6])
        category = (hp[:, :, 0] > 0).long() + 2 * (hp[:, :, 1] > 0).long()

    def forward(x, m, cap):
        h = torch.tanh(state(c))
        e = torch.tanh(enc(x.reshape(n * 10, -1)).view(-1, n, 10, 12) + h[:, :, None, :])
        pool = (e * m[None, :, :, None]).sum(2) / m.sum(1)[None, :, None]
        logits = damage(e.flatten(1, 2)).reshape(-1, n, 10, 2) - (0 if joint else 4)
        expected = logits.sigmoid() * cap
        logp = None
        if joint:
            logp = (occurrence(e.flatten(1, 2)).reshape(-1, n, 10, 4) + offset).log_softmax(-1)
            prob = logp.exp()
            expected = expected * (prob[:, :, :, 1:3] + prob[:, :, :, 3:4])
        give, take = expected.unbind(-1)
        give = give / give.sum(2, keepdim=True).div(cap[:, :, 0].amax(1)[None, :, None]).clamp_min(1)
        balance = (give - take).sum(2)
        w = winner(torch.cat([h, pool], 2)).squeeze(-1) + use * slope * balance.detach()
        return logits, w, torch.stack([give, take], -1), logp

    opt = torch.optim.AdamW(params, lr=0.018, weight_decay=0.03)
    for _ in range(45):
        logits, w, _, logp = forward(x, m, cap)
        severity = torch.nn.functional.softplus(logits) * cap - logits * hp
        if joint:
            nll = -logp.gather(3, category[None, :, :, None].expand(len(w), -1, -1, -1)).squeeze(-1)
            ce = (nll * m).sum(2) + (severity * (hp > 0)).sum((2, 3))
        else:
            ce = severity.sum((2, 3))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(w, y.expand_as(w), reduction="none")
        opt.zero_grad()
        ((loss + 0.4 * aux * ce) * weights).sum().backward()
        opt.step()
        if joint:
            torch.cuda.synchronize()
            time.sleep(0.012)
    with torch.no_grad():
        _, w, est, _ = forward(x, m, cap)
        _, w2, est2, _ = forward(x.flip(1), m.flip(1), cap.flip(1))
        torch.testing.assert_close(est, est2.flip(2), atol=2e-6, rtol=0)
        torch.testing.assert_close(w.sigmoid(), w2.sigmoid(), atol=2e-6, rtol=0)
        return torch.cat([w.sigmoid()[:, :, None], est.flatten(2)], 2).reshape(3, batch, n, 21).cpu().numpy()


def main(joint=False):
    parts = [observations(race=True, reverse=v, project=build) for v in (False, True)]
    d = pd.concat([p[0] for p in parts], ignore_index=True)
    c, x, m, hp, cap = [np.concatenate(a) for a in zip(*(p[1] for p in parts), strict=True)]
    if joint:
        print("pair counts", np.bincount(((hp[:, :, 0] > 0).astype(int) + 2 * (hp[:, :, 1] > 0))[m]), flush=True)
    c[:, [1, 4]] /= 5
    y = (d.win.to_numpy() == d.focal_t.to_numpy()).astype(float)
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    scores = []
    for split, fold in [
        ("series", series % 5),
        ("maps", np.unique(d["map"], return_inverse=True)[1]),
        ("teams", np.unique(d.pair, return_inverse=True)[1]),
    ]:
        masks = []
        for val in np.unique(fold):
            te = fold == val
            tr = ~np.isin(series, series[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            assert tr.any() and not np.isin(series[te], series[tr]).any()
            masks.append((tr, te))
        pred = np.full((3, len(y), 21), np.nan)
        mean = np.zeros_like(hp)
        for first in range(0, len(masks), 6):
            sub = masks[first : first + 6]
            out = np.mean([train(c, x, m, y, hp, cap, wt, sub, seed, joint) for seed in (16, 17, 18)], axis=0)
            for h, (tr, te) in enumerate(sub):
                pred[:, te] = out[:, h][:, te]
                w = wt[tr, None, None]
                mean[te] = cap[te] * (hp[tr] * w).sum((0, 1)) / (cap[tr] * w).sum((0, 1))
        assert np.isfinite(pred).all()
        est = pred[2, :, 1:].reshape(hp.shape)
        swap = est[np.arange(len(y))[:, None], rotate(m)] * m[:, :, None]
        np.testing.assert_allclose(est.sum(1), swap.sum(1), atol=1e-6)

        def compare(task, model, ref, l, r, split=split):
            delta = np.bincount(series, weights=wt * (l - r))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    task=task,
                    model=model,
                    ref=ref,
                    loss=np.average(l, weights=wt),
                    reference=np.average(r, weights=wt),
                    delta=delta.sum() / wt.sum(),
                    low=low,
                    high=high,
                )
            )

        for k, name in enumerate(["direct", "aux"]):
            compare("winner", "integrated", name, (pred[2, :, 0] - y) ** 2, (pred[k, :, 0] - y) ** 2)
        for name, baseline in [("mean", mean), ("swap", swap)]:
            for j, task in enumerate(["give", "take"]):
                compare(
                    task,
                    "integrated",
                    name,
                    (((est - hp) * 100)[:, :, j] ** 2).sum(1),
                    (((baseline - hp) * 100)[:, :, j] ** 2).sum(1),
                )

        def net(v):
            return (v[:, :, 0] - v[:, :, 1]).sum(1) * 100

        compare("net", "integrated", "mean", (net(est) - net(hp)) ** 2, (net(mean) - net(hp)) ** 2)
        print(split, scores[-1], flush=True)
    prefix = "worldrelayjoint16" if joint else "worldrelayhp16"
    pd.DataFrame(scores).to_csv(OUT / f"{prefix}_scores.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--joint", action="store_true")
    main(parser.parse_args().joint)
