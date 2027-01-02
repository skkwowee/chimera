"""Lethality of quiet return damage and remaining exposure at equalization."""

import numpy as np
import pandas as pd
from worldrelaypeekquietaim16 import prepare
from worldrelaypeektraderupdate16 import OUT, data, degrees, logistic, rays, rotate


def responses():
    d, _, _, _, _, _, _, allowed, y, trade, _, _, _, _, _, when = prepare()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lethal = np.zeros(len(d), bool)
    for u in np.where(y < 4)[0]:
        row = d.iloc[u]
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        same = (t == row.tick + when[u]) & (b == row.k)
        who = [v for v in range(10) if v // 5 == row.v // 5 and v != row.v][y[u]]
        assert allowed[u, y[u]] and np.any(same & (kind == 0) & (a == who) & (gun == 1) & (hp > 0))
        lethal[u] = np.any(same & (kind == 1) & (a == who) & (gun == 1))
        assert lethal[u] == np.any(same & (kind == 1))
    return d.key.to_numpy(), np.where(y == 4, "none", np.where(lethal, "lethal", "nonlethal")), trade, d.win.to_numpy()


def main():
    keys, groups, trade, wins = responses()
    d, lead, s, teams, pair, y, trader, initial, old, x = data()
    live = x[:, :, 5] > 0
    r = np.arange(len(d))
    peer = rotate(live)[r, trader]
    wall, smoke = rays(d, x, d.age.to_numpy() + lead / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    angle = np.exp(-degrees(x) / 20)
    enemy = live & (np.arange(10) // 5 != trader[:, None] // 5)
    assert (enemy.sum(1) == 4).all() and (peer != trader).all()

    def access(target):
        sight = clear[r, :, target] & enemy
        aim = angle[r, :, target] * enemy
        distance = np.linalg.norm(x[:, :, :3] - x[r, target, None, :3], axis=2)
        near = np.exp(-distance / 600) * enemy
        return np.column_stack([sight.sum(1), aim.max(1), (aim * sight).max(1), near.max(1), (near * sight).max(1)])

    now = access(trader)
    hp = np.column_stack([x[r, trader, 5:7] / 100, lead / 128])
    win = d.win.to_numpy(copy=True)
    idx = pd.Index(d.key).get_indexer(keys[trade])
    assert (idx >= 0).all() and len(np.unique(idx)) == 193
    np.testing.assert_array_equal(wins[trade], win[idx])
    rows = []
    exposed = now[:, 0] > 0
    for group in ["none", "nonlethal", "lethal"]:
        m = groups == group
        u = idx[m[trade]]
        rows.append(
            dict(
                group=group,
                rounds=m.sum(),
                wins=wins[m].sum(),
                trades=len(u),
                exposed=exposed[u].sum(),
                deaths=y[u].sum(),
                trade_wins=win[u].sum(),
            )
        )
    for label, m in [("clear", exposed), ("blocked", ~exposed)]:
        rows.append(
            dict(
                group=label,
                rounds=m.sum(),
                wins=win[m].sum(),
                trades=m.sum(),
                exposed=exposed[m].sum(),
                deaths=y[m].sum(),
                trade_wins=win[m].sum(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekquietsecond16_counts.csv", index=False)
    totals = np.column_stack(
        [(x[:, :, 5:8] * mask[:, :, None]).sum(1) / [100, 100, 5000] for mask in [enemy, live & ~enemy]]
    )
    base = np.c_[np.ones(len(d)), hp, totals, trader < 5, d.age / 100, now[:, [1, 3]]]
    designs = dict(base=base, clear=np.c_[base, now[:, [0, 2, 4]]], peer=np.c_[base, access(peer)[:, [0, 2, 4]]])
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "map":
                tr = ~np.isin(s, d.attrs["map_series"][f])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        for task, target in [("death", y), ("win", win)]:
            err = {}
            for model, z in designs.items():
                p = logistic(z[:, None, :], target[:, None], masks)[:, 0]
                loss = (p - target) ** 2
                err[model] = loss
                boot = np.bincount(s, loss - err["base"], minlength=size)[draws].sum(1) / np.bincount(
                    s, minlength=size
                )[draws].sum(1)
                top = np.argsort(-p)[:30]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top].mean(),
                        top30=target[top].sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekquietsecond16_scores.csv", index=False)


if __name__ == "__main__":
    main()
