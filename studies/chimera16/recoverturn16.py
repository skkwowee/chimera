"""Prospective recovery from the dropped carrier point, development only.
Forecast at +1s conditional on a round still live and no pickup by then.
Unrecovered round endings after this forecast count as failures. Aim and
movement are relative to the carrier's last observed location. Sight and
flash at death are estimates. All models train on scored rows only,
excluding both held teams and also the held map for the map split. No assumption about perception or intent.
"""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from history16 import OUT, development, load_forecasts


def extract(path, start, end, tick, hp):
    parser = DemoParser(str(path))
    query = tick[:, None] + np.array([0, 32, 64])
    table = parser.parse_ticks(
        ["team_num", "X", "Y", "Z", "yaw", "health", "flash_duration"],
        ticks=np.unique(np.r_[start, query[query <= end[:, None]]]).tolist(),
    )
    table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    fire = parser.parse_event("weapon_fire")
    fire = fire[fire.weapon.str.removeprefix("weapon_").isin(GUNS)]
    poses = np.zeros((len(start), 3, 10, 6))
    count = np.zeros((len(start), 2, 10))
    for k, s in enumerate(start):
        team = table.loc[s]
        ids = [u for side in [2, 3] for u in sorted(team.index[(team.team_num == side) & (team.health > 0)])]
        assert len(set(ids)) == 10
        idx = pd.MultiIndex.from_product([query[k], ids])
        poses[k] = (
            table.reindex(idx)[["X", "Y", "Z", "yaw", "health", "flash_duration"]]
            .fillna(0)
            .to_numpy()
            .reshape(3, 10, 6)
        )
        np.testing.assert_array_equal(poses[k, 0, :, 4], hp[k])
        for m in range(2):
            use = fire[(fire.tick > query[k, m]) & (fire.tick <= min(query[k, m + 1], end[k]))]
            count[k, m] = use.user_steamid.astype(str).value_counts().reindex(list(map(str, ids)), fill_value=0)
            assert count[k, m].sum() == len(use)
    return poses, count


def load():
    d, _, _, _ = development()
    with np.load(OUT / "gapcarrier-local.npz") as z:
        c = z["carrier"]
        ix = np.where(c[:, 0].any(1) & ~c[:, 1].any(1) & ~z["planted"][:, 1])[0]
        r = z["r"][ix]
        tick = z["tick"][ix]
        dead = c[ix, 0].argmax(1)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        x = z["x"][ix]
    hp = x[:, -1, :, 5]
    assert (hp[np.arange(len(r)), dead] == 0).all()
    folder = OUT / "recoverturn_local"
    folder.mkdir(exist_ok=True)
    names = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    pathnames = {name: path for path, name in sources()}
    poses = np.zeros((len(r), 3, 10, 6))
    count = np.zeros((len(r), 2, 10))
    logs = np.zeros((len(r), 8), int)
    for m, name in enumerate(np.unique(names)):
        ids = np.flatnonzero(names == name)
        key = name.replace("/", "_")
        rounds = d["round"].to_numpy()[r[ids]]
        start, end = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][rounds - 1].T
        events = np.load(OUT / "forkdrops_local" / (key + ".npy"))
        for q, j in enumerate(ids):
            hit = events[(events[:, 0] == rounds[q]) & (events[:, 1] == tick[j] - start[q]) & (events[:, 2] == dead[j])]
            if not len(hit):
                assert end[q] == tick[j], (end[q], tick[j], j)
                logs[j] = [rounds[q], tick[j] - start[q], dead[j], 1, -1, -1, 0, 0]
                continue
            assert len(hit) == 1 and hit[0, 3] == 1
            logs[j] = hit[0]
        file = folder / (key + ".npz")
        if not file.exists():
            state, shots = extract(pathnames[name], start, end, tick[ids], hp[ids])
            tmp = file.with_suffix(".partial.npz")
            np.savez_compressed(tmp, r=r[ids], tick=tick[ids], poses=state, count=shots)
            tmp.replace(file)
        with np.load(file) as z:
            np.testing.assert_array_equal(z["r"], r[ids])
            np.testing.assert_array_equal(z["tick"], tick[ids])
            poses[ids], count[ids] = z["poses"], z["count"]
        if m % 10 == 0:
            print("loaded", m, len(np.unique(names)), flush=True)
    return d, r, ix, x, poses, count, logs, dead


def design(r, ix, x, poses, count, dead):
    # Pose at 1s includes those who survive to forecast. Later deaths are failures if no pickup.
    n = len(r)
    row = np.arange(n)
    xyz = x[row, -2, dead, :3]
    at = poses[:, -1]
    live = at[:, :, 4] > 0
    dist = np.linalg.norm(poses[..., :3] - xyz[:, None, None], axis=3)
    close = np.exp(-dist[:, -1] / 650) * live
    before = np.linalg.norm(x[:, -10, :, :3] - xyz[:, None], axis=2) - dist[:, 0]
    assert np.all(x[:, -10, :, 5][live] > 0)
    assert (poses[:, 0, :, 4][live] > 0).all()
    after = dist[:, 0] - dist[:, 2]

    def alignment(p):
        delta = xyz[:, None] - p[:, :, :3]
        return np.cos(np.arctan2(delta[:, :, 1], delta[:, :, 0]) - np.deg2rad(p[:, :, 3]))

    facing = alignment(at)
    turn = facing - alignment(poses[:, 0])
    at_drop = poses[:, 0, :, 4] > 0
    deaths = at_drop & ~live
    hurt = (poses[:, 0, :, 4] > at[:, :, 4]) & live
    fired = count.sum(1) > 0
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"][ix], r)
        exposed = z["possible"][ix, -1].any(1)
        smoke = (z["view"][ix, -1] & z["smoke"][ix, -1]).any(2)
        flash = z["flash"][ix, -1] > 0
        step = z["step"][ix, -4:].any((1, 2))
    slots = np.tile(np.arange(10), (n, 1))
    second = slots.copy()
    closest = []
    fields = []
    weak = []
    for side in [0, 5]:
        cols = slice(side, side + 5)
        for k in range(n):
            alive = slots[k, cols][live[k, cols]]
            second[k, alive] = np.roll(alive, 1)
        near = close[:, cols].argmax(1) + side
        closest.append(near)
        fields.extend([live[:, cols].sum(1), close[:, cols].max(1), close[:, cols].sum(1)])
        weak.extend([fired[:, cols].sum(1), hurt[:, cols].sum(1)])

    def weight(features, wrong=False):
        return np.column_stack(
            [
                (close[:, cols] * (u[row[:, None], second] if wrong else u)[:, cols]).sum(1)
                for u in features
                for cols in (slice(5), slice(5, 10))
            ]
        )

    state = np.column_stack(fields)
    lag = np.c_[state, weight([before, alignment(poses[:, 0])])]
    move = np.c_[lag, weight([after, turn])]
    fight = np.c_[move, np.column_stack(weak)]
    forms = dict(
        state=state,
        lag=lag,
        move=move,
        wrong_move=np.c_[lag, weight([after, turn], True)],
        fight=fight,
        assigned=np.c_[fight, weight([fired, hurt])],
        wrong=np.c_[fight, weight([fired, hurt], True)],
        view=np.c_[fight, weight([exposed, smoke, flash, step])],
    )
    t, c = closest
    flags = {}
    for team, k in [("t", t), ("ct", c)]:
        for name, v in dict(
            approach=after >= 80,
            prior=before >= 80,
            new=(after >= 80) & (before < 80),
            turn=turn > 0.3,
            hurt=hurt,
            shot=fired,
            sight=exposed,
            flash=flash,
            smoke=smoke,
            step=step,
        ).items():
            flags[team + "_" + name] = v[row, k]
    near_t = dist[row, -1, t] <= 600
    near_c = dist[row, -1, c] <= 600
    flags.update(
        near_t=near_t,
        near_ct=near_c,
        near_t_closing=near_t & flags["t_approach"],
        near_t_static=near_t & ~flags["t_approach"],
        near_t_shot=near_t & flags["t_shot"],
        near_t_silent=near_t & ~flags["t_shot"],
        near_t_threat=near_t & flags["t_sight"],
        near_t_hidden=near_t & ~flags["t_sight"],
        near_t_versus_ct=near_t & near_c,
        near_t_alone=near_t & ~near_c,
        t_death=deaths[:, :5].any(1),
        ct_death=deaths[:, 5:].any(1),
        t_only=flags["t_approach"] & ~flags["ct_approach"],
        ct_only=flags["ct_approach"] & ~flags["t_approach"],
        both=flags["t_approach"] & flags["ct_approach"],
        neither=~flags["t_approach"] & ~flags["ct_approach"],
    )
    preturn = alignment(poses[:, 0]) - alignment(x[:, -10])
    return forms, flags, t, c, dist, after, turn, live, before, preturn


def evaluate(d, r, y, forms, split, n):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    result = {k: np.full(len(y), np.nan) for k in forms}
    teams = {q: set(g.pair.str.split("|", regex=False).explode()) for q, g in d.groupby("series")}
    assert all(len(g) == 2 for g in teams.values())
    mask = (r >= n) == (split == "extra")
    series = d.series.to_numpy()[r]
    maps = d["map"].to_numpy()[r]
    for q in np.unique(series[mask]):
        train = (r < n) & np.isin(series, [g for g in teams if teams[q].isdisjoint(teams[g])])
        for name in np.unique(maps[series == q]) if split == "maps" else [None]:
            a = train & (maps != name)
            b = (series == q) & mask
            if name is not None:
                b &= maps == name
            assert len(np.unique(y[a])) == 2 and not (a & b).any()
            if not b.any():
                continue
            assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
            for k, X in forms.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.03, max_iter=200).fit(sc.fit_transform(X[a]), y[a])
                assert np.isnan(result[k][b]).all()
                result[k][b] = fit.predict_proba(sc.transform(X[b]))[:, 1]
    mask = (r >= n) == (split == "extra")
    assert all(np.array_equal(mask, np.isfinite(p)) for p in result.values())
    return result, mask


def main():
    d, r, ix, x, poses, count, logs, dead = load()
    n = len(load_forecasts()[0])
    assert not logs[:, 6].any()
    wait, pick, end = logs[:, 4], logs[:, 5], logs[:, 7]
    playing = end > 64
    known = (wait > 0) & (wait <= 64)
    keep = playing & ~known
    rows = []
    for label, use in [("teams", r < n), ("extra", r >= n)]:
        rows.append(
            dict(
                split=label,
                scope="coverage",
                n=use.sum(),
                ended=(use & ~playing).sum(),
                already=(use & known).sum(),
                eligible=(use & keep).sum(),
            )
        )
    r, ix, x, poses, count, dead, wait, pick = [k[keep] for k in (r, ix, x, poses, count, dead, wait, pick)]
    y = (wait > 64) & (wait <= 320)
    forms, flags, t, c, dist, after, turn, live, before, preturn = design(r, ix, x, poses, count, dead)
    a = np.arange(len(r))
    assert (live[:, :5].any(1) & live[:, 5:].any(1)).all()
    assert (live[a, pick][y]).all()
    assert (pick[y] >= 0).all()

    def choose(delta):
        return np.where(live[:, :5], dist[:, -1, :5] - delta[:, :5], np.inf).argmin(1)

    forward = choose(after)
    reverse = choose(-after)
    fast = choose(after + dist[:, -1])
    for split in ["teams", "maps", "extra"]:
        pred, test = evaluate(d, r, y, forms, split, n)
        series = pd.factorize(d.series.iloc[r[test]])[0]
        m = series.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 5000)
        # Paired pre/post kinetics by distance at death, among players still alive at +1s.
        # Freeze the objective and starting assignment to avoid picking the closest after a move.
        for side, offset in [("T", 0), ("CT", 5)]:
            ids = slice(offset, offset + 5)
            active = poses[:, 0, ids, 4] > 0
            first = np.where(active, dist[:, 0, ids], np.inf).argmin(1)
            nearest = np.eye(5, dtype=bool)[first]
            for who, subset in [("closest", nearest), ("others", ~nearest)]:
                alive0 = active & subset & test[:, None]
                valid = alive0 & live[:, ids]
                for name, pre, post in [("approach", before >= 80, after >= 80), ("turn", preturn > 0.3, turn > 0.3)]:
                    pre = pre[:, ids] & valid
                    post = post[:, ids] & valid
                    mass = np.bincount(series, valid[test].sum(1))
                    delta = np.bincount(series, post[test].sum(1) - pre[test].sum(1))
                    bs = boot @ delta / (boot @ mass)
                    rows.append(
                        dict(
                            split=split,
                            scope="paired_" + side + "_" + who + "_" + name,
                            n=valid.sum(),
                            dead_before_forecast=(alive0 & ~valid).sum(),
                            pre=pre.sum(),
                            post=post.sum(),
                            started=(post & ~pre).sum(),
                            stopped=(pre & ~post).sum(),
                            difference=delta.sum() / mass.sum(),
                            low=np.quantile(bs, 0.025),
                            high=np.quantile(bs, 0.975),
                        )
                    )
        for key, p in pred.items():
            ref = dict(
                move="lag",
                wrong_move="move",
                lag="state",
                state="state",
                fight="move",
                assigned="fight",
                wrong="assigned",
                view="fight",
            )[key]
            error = (p - y) ** 2
            delta = (pred[ref] - y) ** 2 - error
            bs = boot @ np.bincount(series, delta[test]) / (boot @ np.bincount(series))
            rows.append(
                dict(
                    split=split,
                    scope="model",
                    model=key,
                    reference=ref,
                    n=test.sum(),
                    rate=y[test].mean(),
                    forecast=p[test].mean(),
                    brier=error[test].mean(),
                    gain=delta[test].mean(),
                    low=np.quantile(bs, 0.025),
                    high=np.quantile(bs, 0.975),
                )
            )
        for label, flag in dict(all=test, **flags).items():
            group = test & flag
            if not group.any():
                continue
            rows.append(
                dict(
                    split=split,
                    scope=label,
                    n=group.sum(),
                    series=d.series.iloc[r[group]].nunique(),
                    hits=y[group].sum(),
                    rate=y[group].mean(),
                    forecast=pred["move"][group].mean(),
                    base=pred["state"][group].mean(),
                    projected_hits=(y[group] & (pick[group] == forward[group])).sum(),
                    reverse_hits=(y[group] & (pick[group] == reverse[group])).sum(),
                    fastest_hits=(y[group] & (pick[group] == fast[group])).sum(),
                    nearest_hits=(y[group] & (pick[group] == t[group])).sum(),
                    mean_t_dist=dist[a, -1, t][group].mean(),
                    mean_ct_dist=dist[a, -1, c][group].mean(),
                )
            )
        if split == "extra":
            for hit in [True, False]:
                subset = np.where(test & flags["t_new"] & (y == hit))[0]
                if len(subset):
                    q = subset[0]
                    print(
                        d["map"].iloc[r[q]],
                        "T/CT distance",
                        dist[q, :, t[q]],
                        dist[q, :, c[q]],
                        "nearest T",
                        t[q],
                        "picker",
                        pick[q],
                        "lag",
                        wait[q],
                        "flags",
                        [k for k, v in flags.items() if v[q]],
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recoverturn.csv", index=False)
    print(
        out.query("scope=='model'")[["split", "model", "n", "rate", "brier", "gain", "low", "high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
