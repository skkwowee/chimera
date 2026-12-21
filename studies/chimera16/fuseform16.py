"""Postplant geometry while both rosters and every player's health are unchanged.
Only scoring clocks through the cutoff are used. All labels are eventual CT wins.
Projected positions and static cover at the planter marker are abstractions.
No recovered player intent, true pathing or perception is assumed.
First-alert policy rows use n qualifying snapshots and rounds first alerts.
First-alert gains measure the effect of halving CT probability once at the
first trigger, summed across all eligible rounds then divided by their count.
Added rounds are relative to the all-200 rule. Missed T wins are outcomes
outside each detector, not labels for saving. These were explored on the
same development pools. Zero observed CT wins does not imply zero risk.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def cover(d, r, t, point, now):
    """Static sight from each eye to a crouched torso on the plant marker."""
    from sight16 import TriangleMesh, clear, rtcore_scene
    from smokerays16 import render

    path = OUT / "fuseform-rays-local.npz"
    if path.exists():
        with np.load(path) as f:
            np.testing.assert_array_equal((f["r"], f["tick"]), (r, t))
            return f["wall"], f["smoke"]
    sub = d.iloc[r].reset_index(drop=True)
    wall = np.zeros((len(r), 10), bool)
    smoke = np.zeros_like(wall)
    for name, ix in sub.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, j = np.where(now[ix, :, 5] > 0)
        rows = ix[a]
        eye = now[rows, j, :3].copy()
        eye[:, 2] += 64 - 18 * now[rows, j, 11]
        target = point[rows].astype("f").copy()
        target[:, 2] += 31
        wall[rows, j] = clear(scene, eye, target)
        del mesh, scene, tri
    for (s, demo), ix in sub.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{s}_{demo}.npz") as f:
            table = {k: f[k] for k in f.files}
        meta = sub.iloc[ix].copy()
        meta["seconds"] = (t[ix] - table["rounds"][meta["round"].to_numpy() - 1, 0]) / 64
        for dummy, keep in [(0, slice(5, 10)), (5, slice(5))]:
            pose = now[ix].copy()
            pose[:, dummy, :3] = point[ix]
            pose[:, dummy, 5] = 100
            pose[:, dummy, 11] = 1
            smoke[ix, keep] = render(meta, pose[:, None], table)[:, 0, keep, dummy] > 0
    np.savez_compressed(path, r=r, tick=t, wall=wall, smoke=smoke)
    return wall, smoke


def load(d):
    with np.load(OUT / "fusepulse-local.npz") as f:
        r, t, age, x, live, bomb, route = [f[k] for k in ("r", "tick", "age", "x", "live", "bomb", "route")]
    with np.load(OUT / "fusefield-local.npz") as f:
        i = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(r, f["r"][i])
        np.testing.assert_array_equal(t, f["tick"][i] + 64 * age)
        np.testing.assert_allclose(bomb, f["marker"][i])
        ix = (live == f["live"][i]).all(1)
        initial = f["x"][i[ix], -1]
        first = f["route"][i[ix], -1]
    r, t, age, x, live, bomb, route = [v[ix] for v in (r, t, age, x, live, bomb, route)]
    unchanged = (x[:, -1, :, 5] == initial[:, :, 5]).all(1)
    wall, smoke = cover(d, r, t, bomb, x[:, -1])
    return r, t, age, x, live, bomb, route, initial, first, wall, smoke, unchanged


def design(age, x, live, bomb, route, initial, first, wall, smoke):
    now = x[:, -1]
    row = np.arange(len(x))[:, None]
    peer = peer_index(live)
    group = live.reshape(-1, 2, 5)
    n = group.sum(2)

    def sums(u):
        return (u * live).reshape(-1, 2, 5).sum(2)

    def maxteam(u):
        return np.where(group, u.reshape(-1, 2, 5), -np.inf).max(2)

    def dist(u):
        return np.linalg.norm(u, axis=-1)

    def summary(u):
        return np.c_[sums(u) / n, maxteam(u), -maxteam(-u)]

    def diff(u):
        return np.diff(sums(u), axis=1)

    obj = bomb[:, None]
    z = now[:, :, :3]
    init = initial[:, :, :3]
    d0 = dist(init - obj)
    current = dist(z - obj)
    one = x[:, 1, :, :3]
    two = x[:, 0, :, :3]
    velocity = z - one
    prior = one - two
    kit = now[:, :, 15] > 0
    kit0 = initial[:, :, 15] > 0

    def live_support(p):
        near = np.exp(-dist(p[:, :, None] - p[:, None]) / 600)
        team = np.arange(10) // 5
        ally = live[:, None] & (team[:, None] == team) & ~np.eye(10, dtype=bool)
        return (near * ally).max(2)

    def pool(pos):
        return summary(dist(pos - obj))

    frozen = np.c_[
        n,
        diff(initial[:, :, 5]),
        diff(initial[:, :, 6]),
        diff(initial[:, :, 7]),
        sums(kit0)[:, 1],
        summary(d0),
        summary(first),
    ]
    clock = np.c_[frozen, age, (age - 15).clip(min=0), age * (n[:, 1] - n[:, 0])]
    state = np.c_[clock, diff(now[:, :, 5] - initial[:, :, 5]), summary(current), summary(route[:, -1])]
    loc = np.c_[state, pool(z + 2 * velocity)]

    def formation(p, vel):
        # Spacing, angular diversity viewed from the objective and support for advancing CTs.
        radial = p - obj
        radius = dist(radial)
        direction = radial / radius[:, :, None].clip(min=1)
        pair = dist(p[:, :, None] - p[:, None, :])
        toward = (radius - dist(radial + vel)).clip(-250, 250)
        ready = np.exp(-dist(radial + 2 * vel) / 850)
        support = live_support(p)

        def pair_both(v):
            return v[:, :, None] * v[:, None]

        spread = 1 - (direction @ direction.transpose(0, 2, 1))
        data = []
        for sl in (slice(5), slice(5, 10)):
            valid = pair_both(live)[:, sl, sl] & ~np.eye(5, dtype=bool)
            apart = np.exp(-pair[:, sl, sl] / 550) * valid
            power = pair_both(ready)[:, sl, sl] * valid
            data.extend([apart.max((1, 2)), (spread[:, sl, sl] * power).max((1, 2)), (apart * power).max((1, 2))])
        return np.c_[*data, sums(toward * support)]

    def cover_features(ok, yaw):
        # Approximate yaw toward marker; a wall ray alone does not mean a player is looking.
        radial = z - obj
        angle = np.arctan2(-radial[:, :, 1], -radial[:, :, 0])
        facing = np.exp(6 * (np.cos(angle - np.deg2rad(yaw)) - 1))
        weight = ok * live * np.exp(-current / 1200)
        unit = radial / current[:, :, None].clip(min=1)
        split = 1 - unit @ unit.transpose(0, 2, 1)
        pairs = weight[:, None] * weight[:, :, None] * split
        return np.c_[sums(weight), maxteam(weight * facing), pairs[:, :5, :5].max((1, 2)), pairs[:, 5:, 5:].max((1, 2))]

    def pace(path, k, t):
        # Continuous slack proxy. Assumes 200 units per second, no combat or waiting.
        slack = 40 - t[:, None] - (10 - 5 * k) - path / 200
        slack = slack.clip(-10, 10)
        return summary(slack)[:, 1::2]

    form = formation(z, velocity)
    watch = cover_features(wall & ~smoke, now[:, :, 3])
    budget = pace(route[:, -1], kit, age)
    forms = dict(
        frozen=frozen,
        clock=clock,
        state=state,
        move=loc,
        lag=np.c_[state, pool(z + 2 * prior)],
        reverse=np.c_[state, pool(z - 2 * velocity)],
        wrong=np.c_[state, pool(z + 2 * velocity[row, peer])],
        formation=np.c_[loc, form],
        old_formation=np.c_[loc, formation(init, np.zeros_like(velocity))],
        cover=np.c_[loc, watch],
        wrong_aim=np.c_[loc, cover_features(wall & ~smoke, now[row, peer, 3])],
        bare=np.c_[loc, cover_features(wall, now[:, :, 3])],
        slack=np.c_[loc, budget],
        wrong_kit=np.c_[loc, pace(route[:, -1], kit[row, peer], age)],
        planted_path=np.c_[loc, pace(first, kit0, age)],
        full=np.c_[loc, budget, form, watch],
    )
    assert all(np.isfinite(v).all() for v in forms.values())
    return forms


def forecast(d, n, r, t, y, forms, split):
    use = (r >= n) == (split == "extra")
    pred = {k: np.full(len(r), np.nan) for k in forms}
    for a, b in sets(d, n, r, split):
        assert not set(d.series.iloc[r[a]]) & set(d.series.iloc[r[b]])
        for key, z in forms.items():
            sc = StandardScaler().fit(z[a])
            fit = LogisticRegression(C=0.015, max_iter=300).fit(sc.transform(z[a]), y[a])
            assert fit.n_iter_[0] < 300 and np.isnan(pred[key][b]).all()
            pred[key][b] = fit.predict_proba(sc.transform(z[b]))[:, 1]
    for score in pred.values():
        np.testing.assert_array_equal(np.isfinite(score), use)
    out = {k: v[use] for k, v in pred.items()}
    # Held references are only evaluated, never model inputs.
    with np.load(OUT / f"fusejoin-{split}-local.npz") as z:
        j = np.searchsorted(z["r"], r[use])
        np.testing.assert_array_equal(z["r"][j], r[use])
        out["plant"] = z["win_mixed"][j]
    with np.load(OUT / f"fuseflow-{split}-local.npz") as z:
        j = pd.MultiIndex.from_arrays([z["r"], z["tick"]]).get_indexer(pd.MultiIndex.from_arrays([r[use], t[use]]))
        assert (j >= 0).all()
        out["flow"] = z["blend"][j]
    return use, out


def report(d, r, y, age, same, live, pred, rows, split):
    count = live.reshape(-1, 2, 5).sum(2)
    scopes = dict(
        hp=same,
        roster=r >= 0,
        hp_early=same & (age <= 5),
        hp_mid=same & (age >= 10) & (age <= 15),
        hp_late=same & (age >= 20),
        hp_level=same & (count[:, 0] == count[:, 1]),
        hp_team=same & (count[:, 1] >= 2),
    )
    losses = {k: (v - y) ** 2 for k, v in pred.items()}
    for scope, flag in scopes.items():
        if not flag.any():
            continue
        score = setup(d, r[flag])
        pairs = [
            ("clock", "frozen"),
            ("state", "clock"),
            ("move", "state"),
            ("move", "clock"),
            ("move", "plant"),
            ("move", "flow"),
            ("move", "lag"),
            ("move", "reverse"),
            ("move", "wrong"),
            ("formation", "move"),
            ("cover", "move"),
            ("slack", "move"),
            ("full", "move"),
            ("full", "plant"),
            ("full", "flow"),
        ]
        if scope in ("hp", "roster"):
            pairs.extend(
                [
                    ("formation", "old_formation"),
                    ("cover", "wrong_aim"),
                    ("cover", "bare"),
                    ("slack", "wrong_kit"),
                    ("slack", "planted_path"),
                ]
            )
        for k, ref in pairs:
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    model=k,
                    ref=ref,
                    n=flag.sum(),
                    rounds=np.unique(r[flag]).size,
                    series=d.series.iloc[r[flag]].nunique(),
                    rate=y[flag].mean(),
                    forecast=pred[k][flag].mean(),
                    brier=losses[k][flag].mean(),
                    baseline=losses[ref][flag].mean(),
                    **score((losses[ref] - losses[k])[flag]),
                )
            )


def alarms(r, t, age, x, live, bomb, route, initial, first):
    """All comparisons use the same present population. Label outcomes live elsewhere."""
    ct = live[:, 5:]
    peer = peer_index(live)[:, 5:] - 5

    def distance(p):
        return np.linalg.norm(p[:, 5:, :3] - bomb[:, None], axis=2)

    def minimum(v):
        return np.where(ct, v, np.inf).min(1)

    start = distance(initial)
    now = distance(x[:, -1])
    change = now - start
    drift = minimum(change)
    avg = (change * ct).sum(1) / ct.sum(1)
    voters = ((change > 200) & ct).sum(1)
    offset = initial[:, 5:, :3] - bomb[:, None]
    step = x[:, -1, 5:, :3] - initial[:, 5:, :3]
    rotated = step[:, :, [1, 0, 2]] * np.array([-1, 1, 1])

    def placebo(v):
        return minimum(np.linalg.norm(offset + v, axis=2) - start) > 200

    flags = dict(
        reversed_200=placebo(-step),
        lateral_200=placebo(rotated),
        other_lateral_200=placebo(rotated * np.array([-1, -1, 1])),
        all_200=drift > 200,
        all_100=drift > 100,
        all_300=drift > 300,
        all_positive=drift > 0,
        any_200=voters > 0,
        single_move=(voters == 1) & (ct.sum(1) > 1),
        mean_200=avg > 200,
        nearest_200=minimum(now) - minimum(start) > 200,
        team_200=(drift > 200) & (ct.sum(1) > 1),
        wrong_200=minimum(now - start[np.arange(len(r))[:, None], peer]) > 200,
        nav_200=minimum(route[:, -1, 5:] - first[:, 5:]) > 200,
        recent_200=minimum(now - distance(x[:, 0])) > 200,
        far=minimum(now) > 1400,
    )
    assert ((voters == ct.sum(1)) == flags["all_200"]).all()
    return flags, start, now


def first_call(r, t, mask):
    q = np.flatnonzero(mask)
    q = q[np.lexsort((t[q], r[q]))]
    return q[np.unique(r[q], return_index=True)[1]]


def audit(d, r, t, age, live, same, y, pred, flags, start, now, split, rows):
    # End times enter only retrospective lead reports.
    with np.load(OUT / "fuseclock-local.npz") as z:
        ix = np.searchsorted(z["r"], r)
        np.testing.assert_array_equal(z["r"][ix], r)
        lead = z["end"][ix] / 64 - age
    assert (lead > 0).all()
    for scope, eligible in dict(first_hp=same, first_roster=r >= 0).items():
        units = first_call(r, t, eligible)
        unique = r[units]
        diff = setup(d, unique)
        actual = first_call(r, t, eligible & flags["all_200"])
        for name, flag in flags.items():
            selected = eligible & flag
            q = first_call(r, t, selected)
            if not len(q):
                continue
            assert np.isin(r[q], unique).all()
            # Apply one fixed 50% discount at the alert tick. Unalerted rounds
            # contribute zero Brier change. No calibration is fit on held scores.
            for ref in ["plant", "flow", "clock"] if name == "all_200" else ["flow"]:
                p = pred[ref][q]
                change = np.zeros(len(units))
                change[np.searchsorted(unique, r[q])] = (y[q] - p) ** 2 - (y[q] - 0.5 * p) ** 2
                outside = ~np.isin(r[q], r[actual])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=selected.sum(),
                        rounds=len(q),
                        series=d.series.iloc[r[q]].nunique(),
                        rate=y[q].mean(),
                        forecast=p.mean(),
                        eligible=len(units),
                        ctwins=y[q].sum(),
                        ts_won=(y[q] == 0).sum(),
                        missed_t_wins=(y[units] == 0).sum() - (y[q] == 0).sum(),
                        added_rounds=outside.sum(),
                        added_ctwins=y[q][outside].sum(),
                        median_age=np.median(age[q]),
                        median_lead=np.median(lead[q]),
                        min_lead=lead[q].min(),
                        multi=(live[q, 5:].sum(1) > 1).sum(),
                        **diff(change),
                    )
                )
        if scope == "first_hp" and split != "maps":
            for mask in [(live[actual, 5:].sum(1) > 1), np.ones(len(actual), bool)]:
                q = actual[mask]
                i = q[np.argmax(pred["plant"][q])]
                meta = d.iloc[r[i]]
                slot = live[i, 5:]
                print(
                    split,
                    meta.demo,
                    int(meta["round"]),
                    t[i],
                    age[i],
                    lead[i],
                    np.where(slot)[0] + 5,
                    start[i, slot].round(),
                    now[i, slot].round(),
                    pred["plant"][i],
                    pred["flow"][i],
                    y[i],
                )
        # Match to a different live round at the same age and team sizes.
        # Match without replacement by frozen probability and current CT distance.
        count = live.reshape(-1, 2, 5).sum(2)
        near = np.where(live[:, 5:], now, np.inf).min(1)
        candidates = eligible & ~flags["all_200"]
        pairs = []
        for i in actual:
            gap = np.abs(pred["plant"] - pred["plant"][i])
            ok = candidates & (r != r[i]) & (age == age[i]) & (count == count[i]).all(1) & (gap <= 0.05)
            if not ok.any():
                continue
            j = np.where(ok, gap + np.abs(near - near[i]) / 10000, np.inf).argmin()
            pairs.append([i, j])
            candidates[r == r[j]] = False
        if pairs:
            a, b = np.array(pairs).T
            rows.append(
                dict(
                    split=split,
                    scope=scope + "_matched",
                    model="all_200",
                    ref="same_clock",
                    n=len(a),
                    rounds=len(a),
                    ctwins=y[a].sum(),
                    control_ctwins=y[b].sum(),
                    forecast=pred["plant"][a].mean(),
                    control_prob=pred["plant"][b].mean(),
                    near=near[a].mean(),
                    control_near=near[b].mean(),
                )
            )


def sensitivity(d, n, marked, rows):
    """Check whether the seven regular updates miss contrary outcomes between samples."""
    from fuseclock16 import rounds

    records = []
    clocks = [3, 5, 10, 15, 20, 25, 30]
    for r, tick, bomb, x, _ in rounds(d):
        time = np.arange(len(x) - 1)
        hp = x[:-1, :, 0]
        same = (hp == hp[0]).all(1)
        live = hp[0, 5:] > 0
        dist = np.linalg.norm(x[:-1, 5:, 2:5][:, live] - bomb, axis=2)
        gap = dist - dist[0]
        slowest = gap.min(1)
        grid = np.isin(time, np.array(clocks) * 64)
        middle = (time >= 192) & (time <= 1920)
        positive = same & (slowest > 200)
        # One second of preceding uninterrupted evidence. Missing ticks reset the streak.
        run = time - np.maximum.accumulate(np.where(positive, -1, time))
        for label, scope, criterion in [
            ("sampled", grid, positive),
            ("dense", middle, positive),
            ("dense_100", middle, same & (slowest > 100)),
            ("dense_300", middle, same & (slowest > 300)),
            ("sustained", middle, run >= 64),
            ("whole", time > 0, positive),
            ("whole_100", time > 0, same & (slowest > 100)),
            ("whole_300", time > 0, same & (slowest > 300)),
        ]:
            if not (scope & same).any():
                continue
            q = np.flatnonzero(scope & criterion)
            a = q[0] if len(q) else -1
            records.append((r, label, a, tick + a, len(time) - a, live.sum(), 1 - int(d.win.iloc[r])))
            if label == "sampled":
                assert marked.get(r, -1) == (tick + a if a >= 0 else -1)
            if label == "dense" and a >= 0 and not d.win.iloc[r]:
                m = d.iloc[r]
                print(
                    "counterexample",
                    m.demo,
                    m["round"],
                    tick + a,
                    a / 64,
                    (len(time) - a) / 64,
                    dist[0].round(),
                    dist[a].round(),
                )
    z = pd.DataFrame(records, columns=["r", "policy", "when", "tick", "lead", "ct", "win"])
    for pool, test in [("core", z.r < n), ("extra", z.r >= n)]:
        for name, all_rows in z[test].groupby("policy"):
            alert = all_rows[all_rows.when >= 0]
            missed = alert[~alert.r.isin(marked)]
            rows.append(
                dict(
                    split=pool,
                    scope="frame_audit",
                    model=name,
                    n=len(all_rows),
                    eligible=len(all_rows),
                    rounds=len(alert),
                    ctwins=alert.win.sum(),
                    multi=(alert.ct > 1).sum(),
                    series=d.series.iloc[alert.r].nunique(),
                    median_age=alert.when.median() / 64,
                    median_lead=alert.lead.median() / 64,
                    min_lead=alert.lead.min() / 64,
                    added_rounds=len(missed),
                    added_ctwins=missed.win.sum(),
                )
            )
    np.savez_compressed(
        OUT / "fuseform-dense-local.npz", **{k: z[k].to_numpy(dtype=str if k == "policy" else int) for k in z}
    )


def study():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, t, age, x, live, bomb, route, initial, first, wall, smoke, same = load(d)
    forms = design(age, x, live, bomb, route, initial, first, wall, smoke)
    flags, start, now = alarms(r, t, age, x, live, bomb, route, initial, first)
    marked = np.zeros(len(r), bool)
    marked[first_call(r, t, same & flags["all_200"])] = True
    np.savez_compressed(OUT / "fuseform-flags-local.npz", r=r, tick=t, age=age, same=same, marked=marked, **flags)
    y = 1 - d.win.to_numpy()[r]
    rows = []
    sensitivity(d, n, dict(zip(r[marked], t[marked], strict=True)), rows)
    for split in ("teams", "maps", "extra"):
        use, pred = forecast(d, n, r, t, y, forms, split)
        audit(
            d,
            r[use],
            t[use],
            age[use],
            live[use],
            same[use],
            y[use],
            pred,
            {k: v[use] for k, v in flags.items()},
            start[use],
            now[use],
            split,
            rows,
        )
        report(d, r[use], y[use], age[use], same[use], live[use], pred, rows, split)
        np.savez_compressed(
            OUT / f"fuseform-{split}-local.npz", r=r[use], tick=t[use], age=age[use], same=same[use], **pred
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseform.csv", index=False, float_format="%.9g")
    print(
        out.query("scope=='hp' and model=='clock'")[["split", "model", "ref", "brier", "gain", "low", "high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    study()
