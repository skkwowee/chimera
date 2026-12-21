"""Offline event study of attackers at the first observed live defuse flag.

One T per round, selected at onset by 3-D distance to the planted position.
Compare that T against their own preceding second and matched postplant
clocks from another round in the same series without a defuse yet or during
the following second. Use only cutoff pose, prior motion, counts and prior
sound/fire events for matching. Each control round can appear only once.
Keep deaths and early round ends. Freeze the last live pose for displacement
and yaw, and allow no late aim or shots after death. The post-onset period
is one second even if a CT aborts or dies. Player sounds are source events.
No evidence of what was heard or why a player moved. Development only.

Positive turn means the yaw got closer to the bearing measured at the
anchor, even if strafing changed the actual bearing later. The binary
alignment and ray outcomes use the moving observer instead. Main contrast
is net turn between +0.25 and +1 second. Initial +0.125 and +0.25 seconds
are timing checks. Percentile intervals resample series at fixed matches.
All estimates are descriptive with multiple correlated comparisons.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from history16 import OUT, development, load_forecasts
from scipy.optimize import linear_sum_assignment
from sight16 import TriangleMesh, clear, rtcore_scene


def yaw_error(x, bomb):
    v = bomb[:2] - x[..., 2:4]
    angle = np.degrees(np.arctan2(v[..., 1], v[..., 0]))
    return np.abs((angle - x[..., 5] + 180) % 360 - 180)


def prepare(d):
    archive = {}
    taps = []
    shams = []
    for r, begin, bomb, x, e in rounds(d):
        missing = (x == 0).all((1, 2))
        gaps = np.flatnonzero(missing)
        assert ((gaps > 0) & (gaps < len(x) - 1)).all() and (np.diff(gaps) > 1).all()
        x[gaps] = x[gaps - 1]
        x[gaps, :, 1] *= x[gaps + 1, :, 1]
        alive = x[:, :, 0] > 0
        flags = alive[:, 5:] & (x[:, 5:, 1] > 0)
        observed = np.flatnonzero(flags.any(1))
        first = observed[0] if len(observed) else len(x)
        exposed = first < len(x) and alive[first, :5].any()
        # Control pool at 125 ms intervals. No onset before or within
        # one second after the sham. Truncation at round end is allowed.
        grid = np.arange(128, first, 8)
        if len(observed):
            grid = grid[grid + 64 < first]
        dist = np.where(alive, np.linalg.norm(x[:, :, 2:5] - bomb, axis=2), np.inf)
        ts = dist[:, :5].argmin(1)
        cs = dist[:, 5:].argmin(1) + 5
        grid = grid[(dist[grid, cs[grid]] <= 250) & np.isfinite(dist[grid, ts[grid]]) & ~missing[grid]]
        if not exposed and not len(grid):
            continue
        archive[r] = (x, e, bomb, missing, begin)
        meta = d.iloc[r]
        for t in np.r_[grid, first] if exposed else grid:
            real = t == first
            i = ts[t]
            j = 5 + flags[t].argmax() if real else cs[t]
            assert t >= 128 and alive[t, i] and alive[t, j]
            step = e[t - 32 : t, j, 6].any()
            shoot = e[t - 32 : t, :, 4].any()
            a = x[t, i]
            old = x[t - 32, i]
            error = yaw_error(a, bomb)
            item = dict(
                r=r,
                series=meta.series,
                map=meta["map"],
                t=t,
                i=i,
                j=j,
                elapsed=t / 64,
                n_t=alive[t, :5].sum(),
                n_ct=alive[t, 5:].sum(),
                tt=dist[t, i],
                ct=dist[t, j],
                initial=error,
                prior_aim=yaw_error(old, bomb) - error,
                prior_close=dist[t - 32, i] - dist[t, i],
                speed=np.linalg.norm(a[2:4] - old[2:4]),
                ct_close=dist[t - 32, j] - dist[t, j],
                step=step,
                prior_guns=shoot,
                prior_self=e[t - 64 : t, i, 4].any(),
                quiet=not shoot,
            )
            (taps if real else shams).append(item)
    return archive, pd.DataFrame(taps), pd.DataFrame(shams)


def match(taps, controls):
    # Penalize differences in world units, degrees, elapsed seconds and
    # player counts. All matching covariates precede outcome measurement.
    widths = dict(
        elapsed=6,
        n_t=1,
        n_ct=1,
        tt=350,
        ct=105,
        initial=25,
        prior_aim=22,
        prior_close=55,
        speed=55,
        ct_close=70,
        step=0.75,
        prior_guns=0.75,
        prior_self=0.75,
    )
    scale = pd.Series(widths)
    selected = []
    for series, case in taps.groupby("series"):
        pool = controls[controls.series == series]
        if pool.empty:
            continue
        ids, grp = np.unique(pool.r, return_inverse=True)
        costs = np.full((len(case), len(ids) + len(case)), 1e4)
        choice = np.zeros((len(case), len(ids)), int)
        z = pool[scale.index].astype(float).to_numpy() / scale.to_numpy()
        for row, (_, f) in enumerate(case.iterrows()):
            loss = ((z - f[scale.index].to_numpy(float) / scale.to_numpy()) ** 2).sum(1)
            # Choose each candidate round's single best sham clock.
            keep = np.lexsort((loss, grp))
            keep = keep[np.r_[True, np.diff(grp[keep]) != 0]]
            costs[row, : len(ids)] = np.where(ids == f.r, 1e6, loss[keep])
            choice[row] = pool.index.to_numpy()[keep]
        left, right = linear_sum_assignment(costs)
        for a, b in zip(left, right, strict=True):
            if b < len(ids):
                assert costs[a, b] < 1e4
                selected.append((case.index[a], choice[a, b], np.sqrt(costs[a, b])))
    pair = pd.DataFrame(selected, columns=["case", "control", "cost"]).set_index("case")
    assert pair.index.is_unique and controls.loc[pair.control, "r"].is_unique
    return pair


def features(archive, events):
    result = {}
    for name, g in events.groupby("map"):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for key, f in g.iterrows():
            x, e, bomb, missing, begin = archive[f.r]
            i, t = int(f.i), int(f.t)
            # Window is (-1,0] and (0,+1]. Keep every onset, including
            # censored clocks with little opportunity for a response.
            idx = np.arange(t - 64, t + 65)
            stage = idx.clip(max=len(x) - 1)
            view = x[stage, i].copy()
            live = (idx < len(x)) & (view[:, 0] > 0)
            assert live[:65].all()
            # Once the actor dies no later pose can count as a response.
            live = np.logical_and.accumulate(live)
            last = np.flatnonzero(live)[-1]
            view[last + 1 :] = view[last]
            fired = e[stage, i, 4] & live
            distance = np.linalg.norm(view[:, 2:4] - bomb[:2], axis=1)
            angle = yaw_error(view, bomb)
            eye = view[:, 2:5].copy()
            eye[:, 2] += 64 - 18 * view[:, 7]
            # Static, smoke-blind geometry to a fixed torso-height proxy.
            line = clear(scene, eye, np.broadcast_to(bomb + [0, 0, 45], eye.shape)) & live
            line_aim = line & (angle <= 15)
            fire_aim = fired & (angle <= 15)
            prior = fired[1:65].any()
            future = fired[65:].any()
            initial = angle[64]
            # A fixed bearing isolates changes in yaw from strafing.
            direction = bomb[:2] - view[64, 2:4]
            yaw = np.degrees(np.arctan2(direction[1], direction[0]))
            drift = np.abs((yaw - view[:, 5] + 180) % 360 - 180)
            row = dict(
                tick=begin + t,
                alone=f.n_t == 1,
                duel=f.n_t == 1 and f.n_ct == 1,
                clear=line[64],
                prior_seen=line[:65].any(),
                gap=missing[stage].any(),
                follow=last == 128,
                initial=initial,
                prior_shot=prior,
                shot=future,
                pre_aimshot=fire_aim[1:65].any(),
                aimshot=fire_aim[65:].any(),
                pre_opened=line_aim[1:65].any(),
                opened=line_aim[65:].any(),
                pre_ray=line[1:65].any(),
                ray=line[65:].any(),
            )
            for step in (8, 16, 32, 48, 64):
                z = 64 + step
                b = 64 - step
                row[f"close{step}"] = distance[64] - distance[z]
                row[f"pre_close{step}"] = distance[b] - distance[64]
                row[f"turn{step}"] = drift[64] - drift[z]
                row[f"pre_turn{step}"] = drift[b] - drift[64]
            row["advance"] = row["close64"] >= 50
            row["pre_advance"] = row["pre_close64"] >= 50
            row["turnin"] = row["turn64"] >= 15
            row["pre_turnin"] = row["pre_turn64"] >= 15
            row["close_late"] = row["close64"] - row["close16"]
            row["pre_close_late"] = row["pre_close64"] - row["pre_close16"]
            row["turn_late"] = row["turn64"] - row["turn16"]
            row["pre_turn_late"] = row["pre_turn64"] - row["pre_turn16"]
            row["turn_away"] = row["turn64"] <= -15
            row["pre_turn_away"] = row["pre_turn64"] <= -15
            row["turn_clip"] = np.clip(row["turn_late"], -30, 30)
            row["pre_turn_clip"] = np.clip(row["pre_turn_late"], -30, 30)
            row["turn_actual"] = angle[64] - angle[128]
            row["pre_turn_actual"] = angle[0] - angle[64]
            row["pre_shot"] = prior
            result[key] = row
        del mesh, scene, tri
    return pd.DataFrame.from_dict(result, orient="index").loc[events.index]


def compare(rows, split, design, subset, treated, control=None):
    if len(treated) < 4 or treated.series.nunique() < 2:
        return
    group = pd.factorize(treated.series)[0]
    m = group.max() + 1
    draws = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    den = draws @ np.bincount(group)

    def interval(delta):
        sums = np.bincount(group, delta)
        lo, hi = np.quantile(draws @ sums / den, [0.025, 0.975])
        return dict(gain=delta.mean(), low=lo, high=hi, series_up=(sums > 0).sum())

    timing = [
        "turn8",
        "turn16",
        "turn32",
        "turn48",
        "turn64",
        "turn_late",
        "turn_clip",
        "turn_actual",
        "turnin",
        "turn_away",
        "close16",
        "close64",
        "close_late",
        "advance",
        "shot",
        "aimshot",
        "ray",
        "opened",
    ]
    balance = [
        "elapsed",
        "tt",
        "ct",
        "n_t",
        "n_ct",
        "initial",
        "prior_aim",
        "prior_close",
        "speed",
        "ct_close",
        "step",
        "prior_guns",
        "prior_self",
        "prior_seen",
        "clear",
        "gap",
        "follow",
    ]
    if subset != "all":
        timing = ["turn_late", "turn16", "turn64", "turn_clip", "close64", "shot", "opened"]
        balance = []
    if control is not None:
        np.testing.assert_array_equal(treated.series, control.series)
        assert (treated.r.to_numpy() != control.r.to_numpy()).all()
    for field in timing + balance:
        item = dict(split=split, comparison=design, subset=subset, metric=field, n=len(treated), series=m)
        obs = treated[field].to_numpy(float)
        item.update(onset=obs.mean())
        if field in timing:
            prev = treated["pre_" + field].to_numpy(float)
            item.update(before=prev.mean())
            if control is None:
                item.update(interval(obs - prev))
            else:
                sham = control[field].to_numpy(float)
                before = control["pre_" + field].to_numpy(float)
                item.update(sham=sham.mean(), sham_before=before.mean(), **interval(obs - sham))
                item.update({"did_" + k: v for k, v in interval(obs - prev - sham + before).items()})
        elif control is not None:
            sham = control[field].to_numpy(float)
            item.update(sham=sham.mean(), **interval(obs - sham))
        rows.append(item)


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    bank, taps, clocks = prepare(d)
    assert taps.r.is_unique
    print("First flag with a live T", len(taps), "control rounds", clocks.r.nunique(), flush=True)
    with np.load(OUT / "fuseclock-local.npz") as z:
        exposed = z["contact"]
        expected = pd.Series(z["wait"][exposed], index=z["r"][exposed])
        assert len(taps) == len(expected)
        np.testing.assert_array_equal(taps.t, expected.loc[taps.r])
    # One paired clock from a different round of the same series.
    # Restrict CT proximity in two sensitivity runs, refitting the
    # assignment each time. The narrowest range has few candidate rounds.
    pairs = {
        name: match(taps, clocks[clocks.ct <= radius])
        for name, radius in [("matched", 250), ("near", 125), ("within63", 63)]
    }
    chosen = np.unique(np.concatenate([g.control.to_numpy() for g in pairs.values()]))
    events = pd.concat([taps, clocks.loc[chosen]], ignore_index=True)
    measured = features(bank, events)
    np.testing.assert_allclose(events.initial, measured.initial, atol=1e-4)
    result = pd.concat([events.drop(columns="initial"), measured], axis=1)
    real = result.iloc[: len(taps)]
    pseudo = result.iloc[len(taps) :].set_axis(chosen)
    rows = []
    for split, keep in [("core", real.r < n), ("extra", real.r >= n), ("all", real.r >= 0)]:
        cohort = real.loc[keep]
        compare(rows, split, "previous", "all", cohort)
        compare(rows, split, "previous", "no_prior_guns", cohort.loc[cohort.quiet])
        compare(rows, split, "previous", "lone", cohort.loc[cohort.alone])
        for name, pair in pairs.items():
            matched = pair.loc[pair.index.isin(cohort.index)]
            a = cohort.loc[matched.index].reset_index(drop=True)
            b = pseudo.loc[matched.control].reset_index(drop=True)
            compare(rows, split, name, "all", a, b)
            if name == "matched":
                for label, ok in [
                    ("no_prior_guns", a.quiet & b.quiet),
                    ("prior_step", a.step & b.step),
                    ("both_blocked", ~a.prior_seen & ~b.prior_seen),
                    ("blocked_prior_step", ~a.prior_seen & ~b.prior_seen & a.step & b.step),
                    ("same_map", a["map"] == b["map"]),
                    ("similar_distance", (a.tt - b.tt).abs() <= 250),
                    ("similar_angle", (a.initial - b.initial).abs() <= 15),
                    ("no_missing", ~a.gap & ~b.gap),
                    ("survivors", a.follow & b.follow),
                ]:
                    compare(rows, split, name, label, a[ok], b[ok])
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "fuseturn.csv", index=False, float_format="%.7f")
    fields = [
        "split",
        "comparison",
        "subset",
        "metric",
        "n",
        "series",
        "onset",
        "before",
        "sham",
        "gain",
        "low",
        "high",
    ]
    focus = out.query("subset=='all' and metric in ['turn_late','close64','turn64','shot']")
    print(focus[fields].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
