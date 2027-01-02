"""At +250 ms, which recently silent survivor will hit the opener by +1 second?"""

import numpy as np
import pandas as pd
from recoverfield16 import degrees, rays
from worldrelaychoice16 import choice
from worldrelayparity16 import OUT, cohort


def prepare():
    d, lead, next_kind, design, s, teams, pair, resources, _ = cohort(details=True, geometry=lambda *args: args)
    _, _, _, _, helpers = design["geometry"]
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        assert (idx >= 0).all()
        np.testing.assert_array_equal(f["tick"][idx], d.tick)
        np.testing.assert_array_equal(f["offsets"][[6, 8]], [0, 16])
        start, x = f["x"][idx][:, [6, 8]].transpose(1, 0, 2, 3)
        valid = (lead > 16) & (f["remaining"][idx] > 16)
    actors = np.where(helpers)[1].reshape(-1, 4)
    quiet = np.ones_like(actors, bool)
    first = np.full_like(actors, 999)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for u, row in enumerate(d.itertuples()):
        lo, hi = np.searchsorted(log[:, 0], [row.key, row.key + 1])
        _, tick, a, b, gun, kind, hp = log[lo:hi].T
        dt = tick - row.tick
        fired = (kind == 2) & (gun == 1) & (dt >= -15) & (dt <= 16)
        hurt = (kind == 0) & (gun == 1) & (hp > 0) & (b == row.k) & (dt > 16) & (dt <= 64)
        quiet[u] = ~np.isin(actors[u], a[fired])
        for h, p in enumerate(actors[u]):
            first[u, h] = dt[hurt & (a == p)].min(initial=999)
    first[~quiet] = 999
    when = first.min(1)
    tied = ((first == when[:, None]).sum(1) > 1) & (when < 999)
    print("ties", sum(valid & tied))
    take = valid & quiet.any(1) & ~tied
    maps = {name: s[g] for name, g in d.groupby("map").indices.items()}
    d = d[take].reset_index(drop=True)
    teams = teams[take].reset_index(drop=True)
    s, pair, x, start, actors, quiet, first, when = [a[take] for a in (s, pair, x, start, actors, quiet, first, when)]
    y = np.where(when < 999, first.argmin(1), 4)
    r = np.arange(len(d))
    i = r[:, None]
    k = d.k.to_numpy()[:, None]
    assert (x[i, actors, 5] > 0).all() and (x[i, k, 5] > 0).all()
    wall, smoke = rays(d, x, d.age.to_numpy() + 0.25)
    sight = (wall & ~smoke & (x[:, :, 14, None] < 0.1))[i, actors, k]
    frozen = x.copy()
    frozen[:, :, 3:5] = start[:, :, 3:5]
    old = degrees(frozen)[i, actors, k]
    angle = degrees(x)
    now = angle[i, actors, k]
    gain = old - now
    near = np.exp(-np.linalg.norm(x[i, actors, :3] - x[i, k, :3], axis=2) / 600)
    one = np.ones_like(near)
    base = [
        one,
        near,
        sight,
        near * sight,
        one * x[i, k, 5] / 100,
        x[i, actors, 5] / 100,
        np.exp(-angle[i, k, actors] / 20),
    ]

    def view(err):
        focus = np.exp(-err / 16)
        return [focus, focus * sight]

    turn = [(gain / 30).clip(-2, 2), gain >= 10]
    models = dict(
        frozen=view(old),
        current=view(now),
        history=view(now) + turn,
        swap=view(now) + [np.roll(a, 1, axis=1) for a in turn],
    )
    allowed = np.c_[quiet, np.ones(len(y), bool)]
    trade = ((next_kind == 1) & (lead <= 128))[take]
    state = np.c_[design["pool"][take], resources[take]]
    return d, s, teams, pair, maps, base, models, allowed, y, trade, state, gain, now, old, first, when


def main():
    d, s, teams, pair, maps, base, models, allowed, y, _, _, gain, now, old, first, when = prepare()
    r = np.arange(len(d))
    quiet = allowed[:, :4]
    one = base[0]
    counts = []
    for label, m in [
        ("all", quiet),
        ("turned", quiet & (gain >= 10)),
        ("aligned", quiet & (now < 10)),
        ("turned_aligned", quiet & (gain >= 10) & (now < 10)),
        ("held_aligned", quiet & (old < 10) & (now < 10)),
    ]:
        counts.append(
            dict(
                group=label,
                rounds=m.any(1).sum(),
                players=m.sum(),
                hits=(m & (first < 999)).sum(),
                first_hits=(m & (first == when[:, None]) & (first < 999)).sum(),
            )
        )
    scores = []
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, maps[f] if name == "map" else s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {}
        for model, extra in models.items():
            z = np.pad(np.stack(base + extra + [one * 0, one * 0], 2), ((0, 0), (0, 1), (0, 0)))
            z[:, 4, -2] = 1
            p = choice(z, y, np.ones(len(y)), masks, allowed=allowed)
            loss = ((p - np.eye(5)[y]) ** 2).sum(1)
            losses[model] = loss
            ref = "frozen" if model in ["current", "frozen"] else "current"
            delta = np.bincount(s, loss - losses[ref], minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                draws
            ].sum(1)
            pick = p[:, :4].argmax(1)
            conf = p[r, pick]
            top = np.argsort(conf)[-40:]
            good = top[pick[top] == y[top]]
            scores.append(
                dict(
                    split=name,
                    model=model,
                    ref=ref,
                    brier=loss.mean(),
                    lo=np.quantile(delta, 0.025),
                    hi=np.quantile(delta, 0.975),
                    correct=(pick == y).sum(),
                    top40=len(good),
                    false_calls=40 - len(good),
                    forecast=conf[top].mean(),
                    coverage=len(good) / (y < 4).sum(),
                    median_ms=np.median(when[good] - 16) * 1000 / 64,
                )
            )
    for suffix, rows in [("counts", counts), ("scores", scores)]:
        table = pd.DataFrame(rows)
        table.to_csv(OUT / f"worldrelaypeekquietaim16_{suffix}.csv", index=False)
        print(table.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
