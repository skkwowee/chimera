"""First death and the next three seconds after a fresh injury. Development only."""

import time

import numpy as np
import pandas as pd
import torch
from worldrelayhit16 import OUT, degrees, development, rays, read


def data(*, alternatives=False, binding=None, actors=False):
    z = read()
    x = z["x"][:, z["off"] == 8][:, 0]
    alive = x[:, :, 5] > 0
    r = np.arange(len(x))
    keep = (
        (z["remaining"] > 8)
        & (z["tick"] + 8 < z["plant"])
        & alive[r, z["i"]]
        & alive[r, z["j"]]
        & (alive[:, :5].sum(1) >= 2)
        & (alive[:, 5:].sum(1) >= 2)
    )
    key, start, tick, end, i, j = [z[k][keep] for k in ("r", "start", "tick", "remaining", "i", "j")]
    x, alive = x[keep], alive[keep]
    del z
    d = development()[0].iloc[key].reset_index(drop=True)
    d["key"] = key
    d["clock"] = tick + 8
    d["source_row"] = np.flatnonzero(keep)
    n = len(d)
    r = np.arange(n)
    helpers = alive & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    code = np.zeros(n, int)
    lead = np.full(n, 999)
    responder = np.full(n, -1)
    response = np.full(n, 999)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    fire = np.zeros((n, 10))
    step = fire.copy()
    for h, k in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
        _, t, a, v, gun, kind, _ = log[lo:hi].T
        dt = t - tick[h] - 8
        for out, mask in [(fire, (kind == 2) & (gun == 1)), (step, kind == 3)]:
            sel = mask & (a >= 0) & (a < 10) & (dt <= 0) & (dt > -32)
            np.maximum.at(out[h], a[sel], np.exp(dt[sel] / 16))
        dead = (kind == 1) & (dt > 0)
        first = dt[dead].min(initial=999)
        who = np.flatnonzero(dead & (dt == first))
        if first > 64 or len(who) != 1:
            continue
        u = who[0]
        if not (gun[u] and a[u] == i[h] and v[u] == j[h]):
            continue
        lead[h] = first
        killed = np.flatnonzero(dead & (dt > first) & (dt <= first + 192) & (v == i[h]))
        if len(killed):
            q = killed[0]
            code[h] = 1 if gun[q] and 0 <= a[q] < 10 and helpers[h, a[q]] and (dead & (dt == dt[q])).sum() == 1 else 3
            if code[h] == 1:
                responder[h] = a[q]
                response[h] = dt[q]
        elif end[h] - 8 >= first + 192:
            code[h] = 2
        else:
            code[h] = 3
    print("none trade survived other", np.bincount(code), flush=True)
    wall, smoke = rays(d, x, (tick + 8 - start) / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    aim = np.exp(-degrees(x) / 16)

    def team(slot):
        mask = alive & (np.arange(10) // 5 == slot[:, None] // 5)
        return np.c_[mask.sum(1) / 5, (x[:, :, 5] * mask).sum(1) / 500, (x[:, :, 7] * mask).sum(1) / 25000]

    def support(slot):
        line = clear[r, :, slot]
        focus = aim[r, :, slot]
        dist = np.linalg.norm(x[:, :, :3] - x[r, slot, None, :3], axis=2)
        return np.column_stack(
            [
                (helpers * f).max(1)
                for f in [
                    np.exp(-dist / 600),
                    line,
                    focus,
                    line * focus,
                    line * focus * fire,
                    clear[r, slot, :] * aim[r, slot, :],
                ]
            ]
        )

    base = np.c_[
        team(i),
        team(j),
        i < 5,
        (tick - start) / 6400,
        x[r, i, 5] / 100,
        x[r, j, 5] / 100,
        fire[r, i],
        fire[r, j],
        clear[r, i, j],
        clear[r, j, i],
        aim[r, i, j],
        aim[r, j, i],
        (helpers * fire).max(1),
        (helpers * step).max(1),
    ]
    y = (d.win.to_numpy() == (i < 5)).astype(float)
    actual = np.c_[base, support(i)]
    if actors:
        return d, actual, code, lead, responder, response, helpers, x, i, j, aim, clear, fire, step
    if binding is not None:
        return d, binding(actual, helpers, clear[r, :, i], aim[r, :, i], fire), code, y, lead
    if alternatives:
        ranges = np.linalg.norm(x[:, :, :3] - x[r, j, None, :3], axis=2)
        possible = alive & (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None])
        other = np.where(possible, np.abs(ranges - ranges[r, i, None]), np.inf).argmin(1)
        assert possible[r, other].all()
        wrong = np.c_[base, support(other)]
        omitted = actual.copy()
        omitted[:, -6:] = 0
        return d, np.stack([actual, wrong, omitted]), code, y, lead
    return d, actual, code, y, lead


def train(x, code, y, wt, masks, seed, ablate=False):
    torch.manual_seed(seed)
    b = len(masks)
    count = 7 if ablate else 3

    def gpu(v):
        return torch.as_tensor(v, device="cuda", dtype=torch.float32)

    x, y = gpu(x), gpu(y)
    variants = x.ndim == 3
    if variants:
        assert not ablate and x.shape[0] >= 3
        count = x.shape[0]
        x = x.repeat_interleave(b, dim=0)
    target = gpu(np.eye(4)[code])
    weights = gpu(np.stack([wt * tr for tr, _ in masks])).repeat(count, 1)
    weights /= weights.sum(1, keepdim=True)
    aux = gpu([0] + [1] * (count - 1)).repeat_interleave(b)[:, None]
    linked = gpu([0, 0] + [1] * (count - 2)).repeat_interleave(b)[:, None]
    if variants:
        aux.fill_(1)
        linked.zero_()
    if ablate:
        active = gpu([[1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]).repeat_interleave(b, 0)[:, None, :]
    params = []

    def layer(n, k):
        w = torch.nn.Parameter((torch.randn(1, n, k, device="cuda") / np.sqrt(n)).repeat(count * b, 1, 1))
        bias = torch.nn.Parameter(torch.zeros(count * b, 1, k, device="cuda"))
        params.extend([w, bias])
        return lambda h: h @ w + bias

    state = layer(x.shape[-1], 16)
    event = layer(16, 4)
    winner = layer(16, 1)
    coef = torch.nn.Parameter(torch.zeros(count * b, 1, 3, device="cuda"))
    params.append(coef)
    opt = torch.optim.AdamW(params, lr=0.025, weight_decay=0.03)
    for step in range(61):
        h = state(x).tanh()
        lp = event(h).log_softmax(-1)
        prob = lp[:, :, 1:].detach().exp()
        if ablate:
            p = prob[3 * b :]
            features = torch.stack([p.sum(-1), p[:, :, 2], p[:, :, 0] - p[:, :, 1]], dim=2)
            prob = torch.cat([prob[: 3 * b], features * active], dim=0)
        w = winner(h).squeeze(-1) + linked * (coef * prob).sum(-1)
        if step == 60:
            return torch.cat([w.sigmoid()[:, :, None], lp.exp()], 2).detach().reshape(count, b, len(y), 5).cpu().numpy()
        event_ll = (target * lp).sum(2)
        if ablate:
            # Same logits, but this head only sees whether the original kill occurred.
            binary = lp[3 * b : 4 * b]
            merged = torch.where(target[:, 0].bool()[None], binary[:, :, 0], binary[:, :, 1:].logsumexp(-1))
            event_ll = torch.cat([event_ll[: 3 * b], merged, event_ll[4 * b :]], 0)
        loss = (
            torch.nn.functional.binary_cross_entropy_with_logits(w, y.expand_as(w), reduction="none")
            - 0.35 * aux * event_ll
        )
        opt.zero_grad()
        (weights * loss).sum().backward()
        opt.step()
        torch.cuda.synchronize()
        time.sleep(0.006)


def main(evaluate=None):
    d, x, code, y, lead = data()
    groups = np.unique(d.key, return_inverse=True)[1]
    wt = 1 / np.bincount(groups)[groups]
    series = np.unique(d.series, return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(series.max() + 1, size=(3000, series.max() + 1))
    den = np.bincount(series, weights=wt)[sample].sum(1)
    names = d.pair.str.split("|", regex=False)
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
        pred = np.full((7 if evaluate else 3, len(y), 5), np.nan)
        rate = np.zeros((len(y), 4))
        for first in range(0, len(masks), 8):
            sub = masks[first : first + 8]
            out = np.mean([train(x, code, y, wt, sub, seed, evaluate is not None) for seed in (16, 17, 18)], axis=0)
            for h, (tr, te) in enumerate(sub):
                pred[:, te] = out[:, h][:, te]
                rate[te] = np.average(np.eye(4)[code[tr]], axis=0, weights=wt[tr])
        np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-6)
        if evaluate is not None:
            evaluate(split, x, y, pred, wt, series, sample)
            continue
        for task, ref, p, q, label in [
            ("winner", "direct", pred[2, :, 0], pred[0, :, 0], y),
            ("winner", "aux", pred[2, :, 0], pred[1, :, 0], y),
            ("trade", "rate", pred[2, :, 2], rate[:, 1], code == 1),
            ("survive", "rate", pred[2, :, 3], rate[:, 2], code == 2),
        ]:
            l = (p - label) ** 2
            base = (q - label) ** 2
            delta = np.bincount(series, weights=wt * (l - base))
            low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
            scores.append(
                dict(
                    split=split,
                    task=task,
                    ref=ref,
                    n=len(y),
                    positive=label.sum(),
                    brier=np.average(l, weights=wt),
                    reference=np.average(base, weights=wt),
                    delta=delta.sum() / wt.sum(),
                    low=low,
                    high=high,
                )
            )
            if task == "winner":
                continue
            threshold = 0.1 if task == "trade" else 0.5
            order = np.lexsort((-p, d.clock.to_numpy()))
            sel = order[p[order] >= threshold]
            sel = sel[np.unique(groups[sel], return_index=True)[1]]
            hits = sel[label[sel]]
            calls.append(
                dict(
                    split=split,
                    task=task,
                    cutoff=threshold,
                    alerts=len(sel),
                    correct=len(hits),
                    errors=len(sel) - len(hits),
                    expected=p[sel].sum(),
                    rounds=len(np.unique(groups[label])),
                    median_seconds=np.median(lead[hits]) / 64 if len(hits) else np.nan,
                )
            )
        print(split, scores[-4], flush=True)
    if evaluate is not None:
        return
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelaytrade16_{k}.csv", index=False)


if __name__ == "__main__":
    main()
