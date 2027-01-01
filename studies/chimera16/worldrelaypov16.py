"""Single spectator viewpoint choice at fixed opening-pair alert times."""

import numpy as np
import pandas as pd
from worldrelaychoice16 import OUT, choice, context, first, observations, threshold
from worldrelaycrossing16 import false_cut


def outcomes(r, y):
    with np.load(OUT / "popfire-local.npz") as z:
        log = z["events"]
    shooter = np.full(len(r), -1)
    death = np.full((len(r), 10), 999)
    trade = np.zeros_like(death, bool)
    traded = np.zeros_like(death, bool)
    for key in np.unique(r[y < 25]):
        ids = np.flatnonzero((r == key) & (y < 25))
        lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
        _, tick, p, v, gun, kind, hp = log[lo:hi].T
        valid = (p >= 0) & (p < 10) & (v >= 0) & (v < 10) & (p // 5 != v // 5) & (gun == 1)
        hurt = valid & (kind == 0) & (hp > 0)
        dt = tick - tick[hurt].min()
        src = np.unique(p[hurt & (dt == 0)])
        if len(src) == 1:
            shooter[ids] = src[0]
        dead = (kind == 1) & (dt >= 0) & (dt <= 192)
        for j in np.flatnonzero(dead):
            if 0 <= v[j] < 10:
                death[ids, v[j]] = np.minimum(death[ids, v[j]], dt[j])
            if valid[j]:
                reply = dead & valid & (dt > dt[j]) & (v == p[j])
                if reply.any():
                    traded[ids, v[j]] = True
                for a in p[reply]:
                    trade[ids, a] = True
    return shooter, death, trade, traded


def run():
    d, (base, selected, bank), lag, pair, _ = observations(range_grid=True, field=context)
    r = d.key.to_numpy()
    t = d.seconds.to_numpy()
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.pair.str.split("|", regex=False)
    _, idx, count = np.unique(r, return_inverse=True, return_counts=True)
    w = 1 / count[idx]
    label = d.opening_pair_label.to_numpy()
    y = np.where(lag > 192, 26, np.where((lag < 16) | (label < 0), 25, label))
    original = pair & (lag >= 16) & (lag <= 192)
    assert (original <= (selected == y)).all()
    print(
        "valid, early/tied, quiet, recovered", sum(y < 25), sum(y == 25), sum(y == 26), sum((selected == y) & ~original)
    )
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))

    def boot(v):
        return np.bincount(s, weights=v)[sample].sum(1)

    shooter, death, trade, traded = outcomes(r, y)
    rows = []
    for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", d.pair.to_numpy())]:
        values = np.zeros((len(y), 25))
        calls = {name: np.zeros(len(y), bool) for name in ["sixth", "false5"]}
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if split == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            assert not np.isin(s[tr], s[te]).any()
            ids = np.flatnonzero(tr | te)
            train = tr[ids]
            test = te[ids]
            g = s[ids] % 4
            masks = [(train, test)] + [(train & (g != h), train & (g == h)) for h in np.unique(g[train])]
            assert all(not np.isin(s[ids][a], s[ids][b]).any() for a, b in masks)
            probs = choice(bank["forward"][ids], y[ids], w[ids], masks)[:, :25]
            rank = np.argsort(-probs, axis=1)[:, :2]
            top = probs.max(1)
            values[te] = probs[test]
            correct = rank[train, 0] == y[tr]
            for name, cut in [
                ("sixth", threshold(r[tr], top[train], 6)),
                ("false5", false_cut(r[tr], t[tr], top[train], correct)),
            ]:
                calls[name][te] = first(r[te], t[te], top[test], cut)
        u = np.arange(len(y))
        a, b = np.divmod(np.arange(25), 5)
        b += 5
        top = values.argmax(1)
        z = bank["forward"][:, :25]
        align = z[:, :, 2:4]
        clear = z[:, :, 4:6]

        def marginal(score):
            return np.c_[score[:, :, 0].reshape(-1, 5, 5).sum(2), score[:, :, 1].reshape(-1, 5, 5).sum(1)]

        mass = marginal(np.repeat(values[:, :, None], 2, axis=2))
        np.testing.assert_allclose(mass.sum(1), 2 * values.sum(1))
        best = np.where(align[u, top, 0] >= align[u, top, 1], a[top], b[top])
        weighted = marginal(values[:, :, None] * align)
        projected = marginal(values[:, :, None] * align * (0.2 + clear + z[:, :, 8:10] + z[:, :, 12:14]))
        policies = dict(
            aim=best,
            opposite=a[top] + b[top] - best,
            involved=mass.argmax(1),
            facing=weighted.argmax(1),
            projected=projected.argmax(1),
        )
        actual = y.clip(max=24)
        for policy, c in calls.items():
            for model, pick in policies.items():
                hit = c & (y < 25) & ((pick == a[actual]) | (pick == b[actual]))
                if model == "aim":
                    baseline = hit
                side = (pick >= 5).astype(int)
                faces = align[u, actual, side] >= np.exp(-30 / 16)
                line = clear[u, actual, side] > 0
                dead = death[u, pick] <= 192
                low, high = np.quantile(boot(hit.astype(int) - baseline), [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        policy=policy,
                        model=model,
                        calls=c.sum(),
                        pair_hits=sum(c & (top == y)),
                        possible=sum(c & (y < 25)),
                        involved=hit.sum(),
                        expected=mass[u, pick][c].sum(),
                        half=sum(hit & (lag >= 32)),
                        lead=np.median(lag[hit]),
                        facing=sum(hit & faces),
                        clear_facing=sum(hit & faces & line),
                        shooter=sum(hit & (pick == shooter)),
                        died=sum(hit & dead),
                        trade=sum(hit & trade[u, pick]),
                        traded=sum(hit & traded[u, pick]),
                        low=low,
                        high=high,
                    )
                )
    df = pd.DataFrame(rows)
    old = pd.read_csv(OUT / "worldrelayselect16_scores.csv")
    for a, b in [("calls", "calls"), ("hits", "pair_hits")]:
        np.testing.assert_array_equal(old[old.model == "joint"][a], df[df.model == "aim"][b])
    print(df[(df.split == "series") | (df.policy == "sixth")].to_string(index=False))
    df.to_csv(OUT / "worldrelaypov16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
