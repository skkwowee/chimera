"""At opening death, predict firing and conversion for all nine survivors."""

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort
from worldrelaypeekjointfocus16 import logistic


def sample(*, details=False):
    d, _, _, design, s, teams, pair, resources, _ = cohort(details=True, geometry=lambda *args: args)
    x, clear, theta, friends, enemy = design["geometry"]
    live = friends | enemy
    u, a = np.where(live)
    assert len(a) == 9 * len(d)
    opponents = live[u] & (np.arange(10) // 5 != a[:, None] // 5)
    err = np.where(opponents, theta[u, a], np.inf)
    b = err.argmin(1)
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        np.testing.assert_array_equal(f["offsets"][4], -8)
        old = f["x"][idx, 4]
    first = np.full(len(a), 999)
    damage = first.copy()
    same = np.zeros(len(a), bool)
    age = first.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, src, dst, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        window = (dt > 0) & (dt <= 16) & (gun == 1)
        for l in range(9 * k, 9 * k + 9):
            mine = src == a[l]
            shot = mine & (kind == 2) & (gun == 1)
            age[l] = (-dt[shot & (dt <= 0) & (dt >= -31)]).min(initial=999)
            first[l] = dt[shot & window].min(initial=999)
            hit = window & mine & (kind == 0) & (hp > 0) & (dst >= 0) & (dst < 10) & (src // 5 != dst // 5)
            damage[l] = dt[hit].min(initial=999)
            same[l] = np.any(hit & (dt == first[l]) & (dst == b[l]))
    fire = first < 999
    landed = fire & (damage == first)
    assert not (same & ~landed).any()
    focus = np.exp(-theta[u, a, b] / 5)
    near = np.exp(-np.linalg.norm(x[u, a, :3] - x[u, b, :3], axis=1) / 600)
    speed = np.linalg.norm(x[u, a, :3] - old[u, a, :3], axis=1) / 32
    turn = np.linalg.norm((x[u, a, 3:5] - old[u, a, 3:5] + 180) % 360 - 180, axis=1)
    aligned = clear[u, a, b]
    z = np.c_[
        np.ones(len(u)),
        a < 5,
        a == d.k.to_numpy()[u],
        enemy[u, a],
        x[u, a, 5] / 100,
        x[u, a, 8].clip(0, 30) / 30,
        x[u, a, 9:11],
        x[u, a, 14] >= 0.1,
        near,
        focus,
        np.exp(-theta[u, a, b] / 20),
        aligned,
        focus * aligned,
        np.exp(-theta[u, b, a] / 15),
        clear[u, b, a],
        speed.clip(0, 2),
        np.exp(-turn / 10),
        np.exp(-age / 8),
        age < 999,
        (clear[u, a] & opponents).sum(1),
    ]
    if details == "pairs":
        return d, s, teams, pair, u, z, age, a, np.c_[design["pool"], resources], x, clear, theta, opponents
    if details:
        return d, s, teams, pair, u, z, age, a, np.c_[design["pool"], resources]
    return d, s, teams, pair, u, z, age, first, damage, landed, same


def main():
    d, s, teams, pair, u, z, age, first, damage, landed, same = sample()
    fire = first < 999
    groups = [("all", age >= 0), ("recent", age < 999), ("quiet", age == 999)]
    counts = []
    for name, m in groups:
        counts.append(
            dict(
                group=name,
                n=m.sum(),
                fire=fire[m].sum(),
                first_hit=landed[m].sum(),
                candidate=same[m].sum(),
                later=((damage > first) & (damage < 999) & m).sum(),
                unlinked=((damage < first) & m).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotgate16_counts.csv", index=False)
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr[u], te[u]))

        def fit(y, conditional=False, masks=masks):
            train = [(tr & fire if conditional else tr, te) for tr, te in masks]
            return logistic(z[:, None, :], y[:, None], train)[:, 0]

        pf = fit(fire)
        for task, target in [("first", landed), ("candidate", same)]:
            direct = fit(target)
            product = pf * fit(target, True)
            for model, p in [("direct", direct), ("product", product)]:
                loss = (p - target) ** 2
                change = loss - (direct - target) ** 2
                for label, m in groups:
                    boot = np.bincount(s[u], change * m, minlength=size)[draws].sum(1) / np.bincount(
                        s[u], m, minlength=size
                    )[draws].sum(1)
                    top = np.argsort(-np.where(m, p, -1))[:100]
                    good = top[target[top]]
                    rows.append(
                        dict(
                            split=name,
                            task=task,
                            group=label,
                            model=model,
                            brier=loss[m].mean(),
                            lo=np.quantile(boot, 0.025),
                            hi=np.quantile(boot, 0.975),
                            logloss=-np.log(np.where(target[m], p[m], 1 - p[m])).mean(),
                            forecast=p[top].mean(),
                            correct=len(good),
                            false_calls=100 - len(good),
                            coverage=len(good) / target[m].sum(),
                            median_ms=np.median(first[good]) * 1000 / 64,
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "worldrelaypeekshotgate16_scores.csv", index=False)
    print(table.query("split=='series' or group=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
