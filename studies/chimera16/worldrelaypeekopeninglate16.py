"""Predict the first helper and enemy pair with 500–1000 ms warning."""

import numpy as np
import pandas as pd
from worldrelayparity16 import OUT, cohort
from worldrelaypeekjointfocus16 import logistic


def main():
    d, _, _, design, s, teams, pair, resources, _ = cohort(details=True, geometry=lambda *args: args)
    x, clear, theta, friends, enemy = design["geometry"]
    angle = np.exp(-theta / 20)
    trader = d.k.to_numpy()
    live = friends | enemy
    r = np.arange(len(d))
    d.attrs["map_series"] = {f: s[g] for f, g in d.groupby("map").indices.items()}
    death = np.full(len(d), 999)
    helpers = live & ~enemy & (np.arange(10) != trader[:, None])
    assert (helpers.sum(1) == 4).all()
    a = np.repeat(np.where(helpers)[1].reshape(-1, 4), 4, axis=1)
    b = np.tile(np.where(enemy)[1].reshape(-1, 4), (1, 4))
    idx = r[:, None]
    stamp = np.full(a.shape, 999)
    fire = np.zeros_like(a, bool)
    exchange = fire.copy()
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, src, dst, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        death[u] = dt[(dt > 0) & (dt <= 64) & (kind == 1) & (dst == trader[u])].min(initial=999)
        recent = (dt >= -31) & (dt <= 0) & (gun == 1)
        hurt = (kind == 0) & (gun == 1) & (hp > 0)
        fire[u] = np.isin(a[u], src[recent & (kind == 2)])
        for j, (h, v) in enumerate(zip(a[u], b[u])):
            forward = (src == h) & (dst == v)
            exchange[u, j] = np.any(recent & hurt & (forward | ((src == v) & (dst == h))))
            stamp[u, j] = dt[forward & hurt & (dt > 0) & (dt <= 64)].min(initial=999)
    onset = np.tile(stamp.reshape(-1, 4, 4).min(1), (1, 4))
    first = (stamp == onset) & (stamp < death[:, None])
    tied = np.tile(first.reshape(-1, 4, 4).sum(1) > 1, (1, 4))
    assert first.reshape(-1, 4, 4).any(1).sum() == 183
    print("ties", tied.sum() // 4)
    first &= ~tied
    late = first & (stamp >= 32)
    quiet = ~(fire | exchange)
    sight = clear[idx, a, b]
    aim = angle[idx, a, b]
    near = np.exp(-np.linalg.norm(x[idx, a, :3] - x[idx, b, :3], axis=2) / 600)
    counts = []
    for label, m in [
        ("all", a >= 0),
        ("recent_exchange", exchange),
        ("fired_only", fire & ~exchange),
        ("quiet", quiet),
        ("quiet_screened", quiet & ~sight),
    ]:
        counts.append(
            dict(
                group=label,
                pairs=m.sum(),
                hits=first[m].sum(),
                early=(first & ~late & m).sum(),
                late=late[m].sum(),
                late_rounds=(late & m).any(1).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekopeninglate16_counts.csv", index=False)
    state = np.repeat(np.c_[design["pool"], resources][:, None, :], 16, axis=1)
    basic = np.concatenate(
        [
            state,
            np.stack(
                [near, x[idx, a, 5] / 100, x[idx, b, 5] / 100, fire, exchange, angle[idx, b, a], clear[idx, b, a]], 2
            ),
        ],
        2,
    )
    view = np.stack([sight, aim, sight * aim], 2)
    models = dict(
        base=basic, current=np.concatenate([basic, view], 2), swap=np.concatenate([basic, np.roll(view, 4, axis=1)], 2)
    )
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
        for task, target in [("any", first), ("late", late), ("quiet_late", late & quiet)]:
            for model, z in models.items():
                p = logistic(z, target, masks)
                if task == "quiet_late":
                    p[~quiet] = 0
                loss = ((p - target) ** 2).mean(1)
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                j = p.argmax(1)
                top = np.argsort(-p[r, j])[:30]
                good = top[target[top, j[top]]]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top, j[top]].mean(),
                        top30=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / target.sum(),
                        median_ms=np.median(stamp[good, j[good]]) * 1000 / 64 if len(good) else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekopeninglate16_scores.csv", index=False)


if __name__ == "__main__":
    main()
