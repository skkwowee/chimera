"""Test assistance before an opponent damages the trader at 4v4."""

import numpy as np
import pandas as pd
from worldrelaypeektraderupdate16 import OUT, data, degrees, logistic, rays, rotate


def main():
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
    helpers = live & ~enemy & (np.arange(10) != trader[:, None])
    assert (helpers.sum(1) == 3).all()
    e = np.where(enemy)[1].reshape(-1, 4)
    i = r[:, None]
    t = trader[:, None]
    sight = clear[i, e, t]
    aim = angle[i, e, t]
    near = np.exp(-np.linalg.norm(x[i, e, :3] - x[i, t, :3], axis=2) / 600)
    ray = clear & helpers[:, :, None]
    line = ray.any(1)[i, e]
    focus = (angle * helpers[:, :, None]).max(1)[i, e]
    aligned = (ray * angle).max(1)[i, e]
    own = np.stack([line, focus, aligned], axis=2)
    swap = np.roll(own, 1, axis=1)
    incoming = np.full(e.shape, 999)
    help_at = incoming.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, damage = log[lo:hi].T
        dt = tick - row.tick - lead[u]
        hit = (dt > 0) & (dt <= 64) & (gun == 1) & (kind == 0) & (damage > 0)
        ally = np.isin(a, np.flatnonzero(helpers[u]))
        for j, actor in enumerate(e[u]):
            incoming[u, j] = dt[hit & (a == actor) & (b == trader[u])].min(initial=999)
            help_at[u, j] = dt[hit & ally & (b == actor)].min(initial=999)
    first = help_at < incoming
    attack = incoming < help_at
    tied = (incoming == help_at) & (incoming < 999)
    counts = []
    for name, m in [
        ("all", enemy[i, e]),
        ("exposed", sight),
        ("both", sight & line),
        ("exposed_only", sight & ~line),
        ("helper_only", line & ~sight),
        ("neither", ~line & ~sight),
        ("both_aim", sight & (aligned >= np.exp(-1))),
    ]:
        counts.append(
            dict(
                group=name,
                pairs=m.sum(),
                rounds=m.any(1).sum(),
                help_first=first[m].sum(),
                attack_first=attack[m].sum(),
                ties=tied[m].sum(),
                no_hit=((incoming == 999) & (help_at == 999) & m).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekcoverrace16_counts.csv", index=False)
    totals = np.column_stack(
        [(x[:, :, 5:8] * mask[:, :, None]).sum(1) / [100, 100, 5000] for mask in [enemy, live & ~enemy]]
    )
    context = np.c_[np.ones(len(d)), hp, totals, trader < 5, d.age / 100, now, own.sum(1)]
    shared = np.repeat(context[:, None, :], 4, axis=1)
    basic = np.concatenate([shared, np.stack([near, aim, sight, sight * aim, sight * near, x[i, e, 5] / 100], 2)], 2)
    models = {"base": None, "cover": own, "swap": swap}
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
        for task, target in [("help", first), ("attack", attack), ("death", y[:, None]), ("win", win[:, None])]:
            for model, extra in models.items():
                z = basic if target.shape[1] == 4 else context[:, None, :]
                if extra is not None:
                    cols = (
                        extra
                        if target.shape[1] == 4
                        else np.concatenate([(extra * weight[:, :, None]).max(1) for weight in [sight, near]], 1)[
                            :, None, :
                        ]
                    )
                    z = np.concatenate([z, cols], 2)
                p = logistic(z, target, masks)
                loss = ((p - target) ** 2).mean(1)
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                top = np.argsort(-p.ravel())[:30]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p.ravel()[top].mean(),
                        top30=target.ravel()[top].sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekcoverrace16_scores.csv", index=False)


if __name__ == "__main__":
    main()
