"""At the opening kill distinguish support before death from later retaliation."""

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
    win = d.win.to_numpy(copy=True)
    helpers = live & ~enemy & (np.arange(10) != trader[:, None])
    assert (helpers.sum(1) == 4).all()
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
        dt = tick - row.tick
        hit = (dt > 0) & (dt <= 64) & (gun == 1) & (kind == 0) & (damage > 0)
        death[u] = dt[(dt > 0) & (dt <= 64) & (kind == 1) & (b == trader[u])].min(initial=999)
        ally = np.isin(a, np.flatnonzero(helpers[u]))
        for j, actor in enumerate(e[u]):
            incoming[u, j] = dt[hit & (a == actor) & (b == trader[u])].min(initial=999)
            help_at[u, j] = dt[hit & ally & (b == actor)].min(initial=999)

    before = help_at < death[:, None]
    first = before & (help_at < incoming)
    after = (help_at < 999) & (help_at > death[:, None])
    tie = (help_at < 999) & (help_at == death[:, None])
    counts = []
    for name, m in [
        ("all", enemy[i, e]),
        ("exposed", sight),
        ("both", sight & line),
        ("enemy_only", sight & ~line),
        ("ally_only", line & ~sight),
        ("neither", ~line & ~sight),
    ]:
        counts.append(
            dict(
                group=name,
                pairs=m.sum(),
                rounds=m.any(1).sum(),
                hit_opener=(incoming[m] < 999).sum(),
                help_before_death=before[m].sum(),
                help_only=(first & (incoming == 999) & m).sum(),
                help_then_hit=(first & (incoming < 999) & m).sum(),
                hit_then_help=(before & (incoming < help_at) & m).sum(),
                simultaneous=(before & (incoming == help_at) & m).sum(),
                death_tie=tie[m].sum(),
                help_after_death=after[m].sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekopeningcover16_counts.csv", index=False)
    context = np.c_[design["pool"], resources, own.sum(1)]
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
        for task, target in [
            ("help", before),
            ("early", first),
            ("death", (death < 999)[:, None]),
            ("win", win[:, None]),
        ]:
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
                good = top[target.ravel()[top].astype(bool)]
                lag = help_at if target.shape[1] == 4 else death
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p.ravel()[top].mean(),
                        top30=len(good),
                        false_calls=30 - len(good),
                        coverage=len(good) / target.sum(),
                        median_ms=np.median(lag.ravel()[good]) * 1000 / 64 if len(good) and task != "win" else np.nan,
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekopeningcover16_scores.csv", index=False)


if __name__ == "__main__":
    main()
