"""First teammate gunfire and focal round outcome. Spectator development only."""

import numpy as np
import pandas as pd
import torch
from gapfresh16 import rotate
from worldrelayhit16 import OUT, degrees, observations


def inputs(d, now, past, helpers, target, line, cover):
    r = np.arange(len(d))
    aim = np.exp(-degrees(now)[r, :, target] / 16)
    dist = np.linalg.norm(now[:, :, :3] - now[r, target, None, :3], axis=2)
    velocity = np.linalg.norm(now[:, :, :2] - past[:, :, :2], axis=2)
    fire = np.zeros_like(aim)
    step = fire.copy()
    label = np.full(len(d), 10)
    lead = np.full(len(d), 999)
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    for h, row in enumerate(d.itertuples(index=False)):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, _, gun, kind, _ = log[lo:hi].T
        dt = tick - row.stamp - 32
        use = (a >= 0) & (a < 10) & helpers[h, a.clip(0, 9)]
        shot = use & (kind == 2) & (gun == 1)
        for x, m in [(fire, shot), (step, use & (kind == 3))]:
            sel = m & (dt > -32) & (dt <= 0)
            np.maximum.at(x[h], a[sel], np.exp(dt[sel] / 16))
        ok = shot & (dt > 0) & (dt <= 64) & (dt < row.exit_tick)
        lead[h] = dt[ok].min(initial=999)
        who = np.unique(a[ok & (dt == lead[h])])
        if len(who):
            label[h] = who[0] if len(who) == 1 else 11
    x = np.stack(
        [
            fire,
            step,
            velocity / 64,
            now[:, :, 5] / 100,
            now[:, :, 7] / 5000,
            now[:, :, 14] > 0.1,
            np.exp(-dist / 600),
            aim,
            line,
            line * aim,
        ],
        axis=-1,
    )
    return cover, x, helpers, label, lead


def train(c, x, m, y, g, wt, masks, seed):
    # Each batch entry has independent weights. Three heads share initial values only.
    torch.manual_seed(seed)
    n = len(c)
    batch = len(masks)

    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device="cuda")

    weights = tensor(np.stack([wt * tr for tr, _ in masks])).repeat(3, 1)
    weights /= weights.sum(1, keepdim=True)
    aux = tensor([0, 1, 1]).repeat_interleave(batch)[:, None]
    use = tensor([0, 0, 1]).repeat_interleave(batch)[:, None, None]
    c, x, m, y, g = map(tensor, [c, x, m, y, g])
    params = []

    def layer(a, b):
        p = torch.nn.Parameter((torch.randn(1, a, b, device="cuda") / np.sqrt(a)).repeat(3 * batch, 1, 1))
        bias = torch.nn.Parameter(torch.zeros(3 * batch, 1, b, device="cuda"))
        params.extend([p, bias])
        return lambda v: v @ p + bias

    enc = layer(x.shape[-1], 12)
    state = layer(c.shape[-1], 12)
    shooter = layer(12, 1)
    none = layer(12, 2)
    winner = layer(36, 1)

    def forward(x, m):
        h = torch.tanh(state(c))
        e = torch.tanh(enc(x.reshape(n * 10, -1)).view(-1, n, 10, 12) + h[:, :, None, :])
        pool = (e * m[None, :, :, None]).sum(2) / m.sum(1)[None, :, None]
        actor = shooter(e.flatten(1, 2)).reshape(-1, n, 10).masked_fill(m[None] == 0, -1e6)
        logp = torch.cat([actor, none(h)], 2).log_softmax(-1)
        expected = (logp[:, :, :10].exp()[:, :, :, None] * e).sum(2)
        w = winner(torch.cat([h, pool, pool + use * (expected - pool)], 2)).squeeze(-1)
        return logp, w

    opt = torch.optim.AdamW(params, lr=0.018, weight_decay=0.03)
    for _ in range(45):
        lp, w = forward(x, m)
        ce = -lp.gather(2, g.long()[None, :, None].expand(len(w), -1, -1)).squeeze(-1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(w, y.expand_as(w), reduction="none")
        opt.zero_grad()
        ((loss + 0.4 * aux * ce) * weights).sum().backward()
        opt.step()
    with torch.no_grad():
        lp, w = forward(x, m)
        perm = torch.arange(9, -1, -1, device="cuda")
        lp2, w2 = forward(x[:, perm], m[:, perm])
        torch.testing.assert_close(lp.exp(), torch.cat([lp2[:, :, perm], lp2[:, :, 10:]], 2).exp(), atol=2e-6, rtol=0)
        torch.testing.assert_close(w.sigmoid(), w2.sigmoid(), atol=2e-6, rtol=0)
        out = torch.cat([w.sigmoid()[:, :, None], lp.exp()], 2).reshape(3, batch, n, 13).cpu().numpy()
    return out


def predict(c, x, m, y, g, wt, masks):
    pred = np.full((3, len(y), 13), np.nan)
    for first in range(0, len(masks), 6):
        sub = masks[first : first + 6]
        out = np.mean([train(c, x, m, y, g, wt, sub, seed) for seed in (16, 17, 18)], axis=0)
        for h, (_, te) in enumerate(sub):
            pred[:, te] = out[:, h][:, te]
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-6)
    return pred


def main(evaluate=None):
    parts = [observations(race=True, reverse=v, project=inputs) for v in (False, True)]
    d = pd.concat([p[0] for p in parts], ignore_index=True)
    c, x, m, g, lead = [np.concatenate(a) for a in zip(*(p[1] for p in parts), strict=True)]
    c[:, [1, 4]] /= 5
    y = (d.win.to_numpy() == d.focal_t.to_numpy()).astype(float)
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
    print(len(y), np.bincount(g), flush=True)
    scores, calls = [], []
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
        pred = predict(c, x, m, y, g, wt, masks)
        if evaluate is not None:
            evaluate(split, d, c, x, m, y, g, lead, wt, masks, pred, groups, series, sample, den)
            continue
        loss = (pred[:, :, 0] - y) ** 2
        for k, name in enumerate(["direct", "aux", "integrated"]):
            diff = loss[2] - loss[k]
            delta = np.bincount(series, weights=wt * diff)
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    model=name,
                    brier=np.average(loss[k], weights=wt),
                    integrated_minus_model=np.average(diff, weights=wt),
                    low=low,
                    high=high,
                )
            )
            if k == 0:
                continue
            p = pred[k, :, 1:11]
            peer = rotate(m)
            r = np.arange(len(y))
            for mode, q in [("actual", p), ("swap", p[r[:, None], peer] * m)]:
                np.testing.assert_allclose(q.sum(1), p.sum(1), atol=1e-6)
                assert not q[~m].any()
                actor = q.argmax(1)
                prob = q.max(1)
                order = np.lexsort((-prob, d.stamp.to_numpy()))
                sel = order[prob[order] >= 0.3]
                sel = sel[np.unique(groups[sel], return_index=True)[1]]
                hits = sel[actor[sel] == g[sel]]
                brier = ((q - (g[:, None] == np.arange(10))) ** 2).sum(1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        mode=mode,
                        actor_brier=np.average(brier, weights=wt),
                        alerts=len(sel),
                        correct=len(hits),
                        errors=len(sel) - len(hits),
                        expected=prob[sel].sum(),
                        rounds=len(np.unique(groups[g < 10])),
                        timely=(lead[hits] >= 16).sum(),
                        median_seconds=np.median(lead[hits]) / 64,
                    )
                )
        print(split, scores[-1], flush=True)
    if evaluate is not None:
        return
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelaygun16_{k}.csv", index=False)


if __name__ == "__main__":
    main()
