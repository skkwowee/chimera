"""Joint next-death and round winner heads with matched auxiliary controls."""

import numpy as np
import pandas as pd
import torch
from worldrelayopentradermotion16 import OUT, development, logistic, movement
from worldrelaypeekshotcontrol16 import degrees


def labels(r, k, horizon=64):
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    dead = e[e[:, 5] == 1]
    outcome = []
    for row, opener in zip(r, k):
        a, b = np.searchsorted(dead[:, 0], [row, row + 1])
        _, tick, src, dst = dead[a:b, :4].T
        order = np.argsort(tick, kind="stable")
        tick, src, dst = tick[order], src[order], dst[order]
        assert src[0] == opener and (tick == tick[0]).sum() == 1
        if len(tick) == 1 or tick[1] - tick[0] > horizon:
            code = 0
        elif (tick == tick[1]).sum() > 1:
            code = 5
        elif min(src[1], dst[1]) < 0 or src[1] // 5 == dst[1] // 5 or src[1] == dst[0]:
            code = 6
        elif dst[1] == opener:
            code = 1
        elif src[1] == opener:
            code = 2
        elif src[1] // 5 == opener // 5:
            code = 3
        else:
            code = 4
        outcome.append(code)
    print("none trade repeat extend equalize tie other", np.bincount(outcome, minlength=7))
    return np.array(outcome)


def fit(features, y, outcome, tr, seed):
    torch.manual_seed(seed % 100)
    x = torch.tensor(
        ((features - features[tr].mean(0)) / features[tr].std(0).clip(0.05)).clip(-5, 5),
        device="cuda",
        dtype=torch.float32,
    )
    target = torch.tensor(y[tr], device="cuda", dtype=x.dtype)
    event = torch.tensor(outcome[tr], device="cuda")
    hidden = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 16), torch.nn.Tanh()).cuda()
    aux = torch.nn.Linear(16, 7).cuda()
    win = torch.nn.Linear(23, 1).cuda()
    params = list(hidden.parameters()) + list(aux.parameters()) + list(win.parameters())
    opt = torch.optim.AdamW(params, lr=0.012)
    train = x[tr]
    for _ in range(24):
        h = hidden(train)
        logits = aux(h)
        pred = win(torch.cat([h, torch.zeros_like(logits)], 1)).flatten()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(pred, target)
        if seed >= 100:
            loss = loss + 0.5 * torch.nn.functional.cross_entropy(logits, event)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        h = hidden(x)
        p = aux(h).softmax(1)
        return h.cpu().numpy(), p.cpu().numpy()


def inputs(horizon=64):
    r, k, peers, x, base, forward, _, _, _, trade = movement()
    z = np.dstack([base, forward])
    side = peers[:, 0] < 5
    assert (side != (k < 5)).all()
    i = np.arange(len(r))[:, None]
    enemies = 5 * (k[:, None] // 5) + np.arange(5)
    state = [np.ones(len(r)), side]
    for team in (peers, enemies):
        live = x[i, team]
        assert (live[:, :, 5] > 0).all()
        state.extend(
            [
                live[:, :, 5].sum(1) / 100,
                live[:, :, 6].sum(1) / 100,
                live[:, :, 7].sum(1) / 5000,
                (live[:, :, 7] > 3000).sum(1),
            ]
        )
    state = np.column_stack(state)
    direct = np.c_[state, z.mean(1)[:, 1:], z.max(1)[:, 1:]]
    aim = degrees(x)[i, k[:, None], peers]
    direct = np.c_[
        direct, np.exp(-aim / 10).max(1), aim.min(1) / 180, x[i[:, 0], k, 8].clip(0, 50) / 30, x[i[:, 0], k, 9]
    ]
    outcome = labels(r, k, horizon)
    if horizon == 64:
        assert (trade[outcome == 1].sum(1) == 1).all()
    d = development()[0].iloc[r]
    return d, side, state, direct, outcome


def main():
    d, side, state, direct, outcome = inputs()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()
    draws = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        y = d.win.to_numpy() == side
        assert np.all(np.sum([te for _, te in masks], axis=0) == 1)
        preds = {key: np.zeros(len(y)) for key in ("state", "direct", "aux", "fed")}
        for tr, te in masks:
            for seed in [16, 17, 18]:
                # Freeze the same auxiliary encoder for both downstream heads.
                h, _ = fit(direct, y, outcome, tr, seed)
                a, p = fit(direct, y, outcome, tr, seed + 100)
                for model, feat in dict(
                    state=state, direct=np.c_[state, h], aux=np.c_[state, a], fed=np.c_[state, a, p]
                ).items():
                    preds[model][te] += logistic(feat[:, None, :], y[:, None], [(tr, np.ones_like(te))])[te, 0] / 3
        losses = {}
        for model, p in preds.items():
            assert ((p > 0) & (p < 1)).all()
            loss = (p - y) ** 2
            losses[model] = loss
            ref = dict(aux="direct", fed="aux").get(model, "state")
            boot = np.bincount(s, loss - losses[ref])[draws].sum(1) / np.bincount(s)[draws].sum(1)
            rows.append(
                dict(
                    split=name,
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    logloss=-np.where(y, np.log(p), np.log1p(-p)).mean(),
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    forecast=p.mean(),
                    observed=y.mean(),
                )
            )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderrace16_scores.csv", index=False)


if __name__ == "__main__":
    main()
