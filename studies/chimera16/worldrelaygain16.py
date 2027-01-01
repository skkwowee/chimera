"""End-to-end damage supervision and detached event pooling for killer-side wins."""

import time
from functools import partial

import numpy as np
import pandas as pd
import torch
from torch import nn
from worldrelaypace16 import OUT, evaluate, motion, run


def transfer(d, now, helpers, others, x, live, y, wt, series, sample, z, src, offset, *, control=None):
    n = len(d)
    i = z["i"][src]
    own = others.copy()
    own[np.arange(n), i] = True
    tick = d.clock.to_numpy() + offset
    ix = np.searchsorted(z["off"], 8 + offset, side="right") - 1
    stamp = z["tick"][src] + z["off"][ix]
    assert (stamp <= tick).all()
    hp = now[:, :, 5].copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k, key in enumerate(d.key):
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, t, _, v, _, kind, amount = log[lo:hi].T
        sel = (kind == 0) & (t > stamp[k]) & (t <= tick[k]) & (amount > 0) & (v >= 0) & (v < 10)
        np.subtract.at(hp[k], v[sel], amount[sel])
    assert (hp[own | helpers] > 0).all()

    def team(mask):
        return np.c_[mask.sum(1), (hp * mask).sum(1) / 100, (now[:, :, 7] * mask).sum(1) / 5000]

    a, b = team(own), team(helpers)
    state = np.c_[
        a - b, a / 5, b / 5, i < 5, (tick - z["start"][src]) / 6400, tick >= z["plant"][src], hp[np.arange(n), i] / 100
    ]
    win = d.win.to_numpy() == (i < 5)
    assert np.isfinite(x).all() and np.isfinite(state).all()

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    features = gpu(x)
    mask = gpu(live).bool()
    label = gpu(y).argmax(1)
    base = gpu(state)
    weights = gpu(wt)
    outcome = gpu(win)
    models = ["direct", "auxiliary", "integrated", "independent", "wrong_pair"]

    wrong = y.argmax(1).copy()
    for row in np.flatnonzero(wrong < 32):
        slots = np.flatnonzero(live[row])
        choice = wrong[row] % 16
        assert choice in slots
        wrong[row] += slots[(np.searchsorted(slots, choice) + 1) % len(slots)] - choice
    print("rotated", sum(wrong != y.argmax(1)), flush=True)
    wrong = gpu(wrong).long()

    def train(seed, model, tr, te, timing=None, *, checkpoints=None):
        torch.manual_seed(seed)
        enc = nn.Sequential(nn.Linear(x.shape[2], 16), nn.SiLU())
        event = nn.Linear(16, 2)
        exit_head = nn.Linear(16, 4)
        winner = nn.Linear(state.shape[1] + 32 + 2 * x.shape[2], 1)
        net = nn.ModuleList([enc, event, exit_head, winner]).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=0.025, weight_decay=0.08)

        def forward(rows):
            f = features[rows]
            valid = mask[rows]
            h = enc(f)
            mean = (h * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True)
            peak = h.masked_fill(~valid[:, :, None], -1e6).amax(1)
            logits = event(h).masked_fill(~valid[:, :, None], -1e6).transpose(1, 2).flatten(1)
            logits = torch.cat([logits, exit_head(mean)], 1)
            p = logits.detach().softmax(1)[:, :32].reshape(-1, 2, 4, 4)
            if model == "independent":
                p = p.sum(2, keepdim=True) * p.sum(3, keepdim=True) / p.sum((2, 3), keepdim=True).clamp_min(1e-20)
            pool = (p.flatten(2) @ f).flatten(1)
            if model not in ["integrated", "independent"]:
                pool = pool * 0
            return winner(torch.cat([base[rows], mean, peak, pool], 1)).squeeze(1), logits

        path = []
        for step in range(max(checkpoints) if checkpoints else 60):
            score, logits = forward(tr)
            loss = nn.functional.binary_cross_entropy_with_logits(score, outcome[tr], reduction="none")
            if timing is None:
                aux = nn.functional.cross_entropy(
                    logits, (wrong if model == "wrong_pair" else label)[tr], reduction="none"
                )
            else:
                collapsed = torch.cat([logits[:, :32].reshape(-1, 2, 16).logsumexp(2), logits[:, 32:]], 1)
                aux = nn.functional.cross_entropy(collapsed, timing, reduction="none")
            opt.zero_grad()
            ((weights[tr] * (loss + (0.25 if model != "direct" else 0) * aux)).sum() / weights[tr].sum()).backward()
            opt.step()
            if checkpoints and step + 1 in checkpoints:
                with torch.no_grad():
                    path.append(forward(te)[0].sigmoid())
            if step % 10 == 0:
                torch.cuda.synchronize()
                time.sleep(0.005)
        if checkpoints:
            return torch.stack(path).cpu().numpy()
        with torch.no_grad():
            score, logits = forward(te)
            return torch.cat([score.sigmoid()[:, None], logits.softmax(1)], 1).cpu().numpy()

    if control is not None:
        return control(train, d, series, win, wt, y, sample, helpers, others, i)
    rows = []
    fold = series % 5
    pred = np.zeros((len(models), n, 37))
    for k in range(5):
        tr, te = fold != k, fold == k
        assert not np.isin(series[tr], series[te]).any()
        for m, name in enumerate(models):
            for seed in [16, 31, 47]:
                pred[m, te] += train(seed, name, tr, te) / 3
        print("finished fold", k, flush=True)
    np.testing.assert_allclose(pred[:, :, 1:].sum(2), 1, atol=1e-5)
    loss = (pred[:, :, 0] - win) ** 2

    def boot(x):
        return np.bincount(series, weights=wt * x, minlength=sample.shape[1])[sample].sum(1)

    for m, name in enumerate(models):
        diff = loss[m] - loss[2]
        aux_low, aux_high = np.quantile(boot(loss[m] - loss[1]) / boot(1), [0.025, 0.975])
        low, high = np.quantile(boot(diff) / boot(1), [0.025, 0.975])
        rows.append(
            dict(
                model=name,
                n=n,
                rounds=d.key.nunique(),
                brier=np.average(loss[m], weights=wt),
                minus_integrated=np.average(diff, weights=wt),
                low=low,
                high=high,
                minus_aux=np.average(loss[m] - loss[1], weights=wt),
                aux_low=aux_low,
                aux_high=aux_high,
                damage_brier=np.average(((pred[m, :, 1:] - y) ** 2).sum(1), weights=wt) if m else np.nan,
            )
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / "worldrelaygain16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run(partial(evaluate, delayed=partial(motion, transfer=transfer)))
