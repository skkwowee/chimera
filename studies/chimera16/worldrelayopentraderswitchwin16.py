"""Nested development test of directed damage forecasts for round victory."""

import numpy as np
import pandas as pd
import torch
from worldrelayopentraderswitch16 import OUT, choice, degrees, sample


def winner(x, y, tr, te):
    a = torch.as_tensor(np.c_[np.ones(len(x)), x], device="cuda", dtype=torch.float64)
    t = torch.as_tensor(y[tr], device="cuda", dtype=a.dtype)
    reg = 4 * torch.eye(a.shape[1], device="cuda", dtype=a.dtype)
    reg[0, 0] = 0
    beta = reg[:, 0].clone()
    m = a[tr]
    for _ in range(40):
        p = (m @ beta).sigmoid()
        step = torch.linalg.solve(m.T @ (m * (p * (1 - p))[:, None]) + reg, m.T @ (p - t) + reg @ beta)
        beta -= step
        if step.abs().max().item() < 1e-7:
            break
    assert step.abs().max().item() < 1e-6
    return (a[te] @ beta).sigmoid().cpu().numpy()


def main():
    d, label, lag, history, u, w, z, live, current, previous, immediate, repeat = sample(competing=True)
    row = np.arange(len(d))
    r = row[:, None]
    outcome = label.any(1)

    def both(a):
        return np.dstack([a, np.roll(a, 20, axis=1)])

    sent = history.max(2)
    taken = history.max(1)
    seen = (history[r, u, w] + history[r, w, u]) > 0
    base = np.dstack([z, seen, both(np.dstack([~live[r, u], sent[r, u], taken[r, u]]))])
    valid = live[r, u] & live[r, w]
    dist = np.linalg.norm(current[r, u, :3] - current[r, w, :3], axis=2)

    def aim(x):
        return np.exp(-degrees(x)[r, u, w] / 12)

    now = aim(current)

    early = immediate.any(1)
    np.testing.assert_array_equal(early, (lag > 64) & (lag < 80))
    assert not (early & outcome).any()
    print(len(d), early.sum(), (early & repeat).sum(), outcome.sum())
    x = np.dstack([base, valid * np.exp(-dist / 900), both(now * valid)])
    recent = np.maximum(history[r, u, w], history[r, w, u])
    gate = np.dstack([x, recent, valid * recent, both(now * valid * recent)])
    assert (previous[:, :, 5][live] > 0).all()
    velocity = 2 * (current[:, :, :2] - previous[:, :, :2])
    speed = np.linalg.norm(velocity, axis=2)
    moving = np.dstack([x, both(valid * np.minimum(speed[r, u] / 250, 1))])

    y = d.win.to_numpy().astype(float)
    assert set(y) == {0, 1}
    sign = np.where(u < 5, 1.0, -1.0)
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.kill_row)
        assert (idx >= 0).all()
        killer = f["killer"][idx]
        clock = f["clock"][idx] + 1
    state = [clock / 100, killer < 5]
    for team in [slice(0, 5), slice(5, 10)]:
        alive = live[:, team]
        state.append(alive.sum(1))
        for k, scale in [(5, 100), (6, 100), (7, 5000)]:
            state.append((current[:, team, k] * alive).sum(1) / scale)
    state = np.column_stack(state)
    features = np.dstack([moving, gate[:, :, x.shape[2] :]])
    pooled = []
    for side in [1, -1]:
        edges = features[sign == side].reshape(len(d), 20, -1)
        pooled.extend([edges.mean(1), edges.max(1)])
    direct = np.column_stack([state, *pooled])
    assert np.isfinite(direct).all()
    out = []
    draws = np.random.default_rng(16)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        preds = {k: np.zeros(len(y)) for k in ("state", "compact", "direct", "risk", "direction", "opener")}
        for tr, te in masks:
            inner = s % 3
            parts = [(tr & (inner != i), tr & (inner == i)) for i in range(3)] + [(tr, te)]
            for train, test in parts:
                assert not np.isin(s[test], s[train]).any() and not (train & te).any()
            fast = choice(gate, immediate, parts)
            slow = choice(moving, label, [(a & ~early, b) for a, b in parts])
            np.testing.assert_allclose(fast[tr | te].sum(1), 1)
            np.testing.assert_allclose(slow[tr | te].sum(1), 1)
            events = [fast[:, :40], slow[:, :40] * fast[:, 40, None]]
            risk = np.column_stack([direct, *[p.sum(1) for p in events]])
            direction = np.column_stack([risk, *[(p * sign).sum(1) for p in events]])
            linked = (u == killer[:, None]) | (w == killer[:, None])
            opener = np.column_stack([direction, *[(p * sign * linked).sum(1) for p in events]])
            for model, feat in dict(
                state=state,
                compact=np.c_[state, direction[:, -4:]],
                direct=direct,
                risk=risk,
                direction=direction,
                opener=opener,
            ).items():
                preds[model][te] = winner(feat, y, tr, te)
        boots = draws.integers(s.max() + 1, size=(3000, s.max() + 1))
        for model, p in preds.items():
            assert ((p > 0) & (p < 1)).all()
            loss = (p - y) ** 2
            ref = "state" if model == "compact" else "direct"
            boot = np.bincount(s, loss - (preds[ref] - y) ** 2)[boots].sum(1) / np.bincount(s)[boots].sum(1)
            out.append(
                dict(
                    split=name,
                    model=model,
                    n=len(y),
                    series=len(np.unique(s)),
                    brier=loss.mean(),
                    reference=ref,
                    lo=np.quantile(boot, 0.025),
                    hi=np.quantile(boot, 0.975),
                    logloss=-np.log(np.where(y, p, 1 - p)).mean(),
                    bias=(p - y).mean(),
                )
            )
        print(name, out[-1])
    frame = pd.DataFrame(out)
    print(frame.round(6).to_string(index=False))
    frame.to_csv(OUT / "worldrelayopentraderswitchwin16_scores.csv", index=False)


if __name__ == "__main__":
    main()
