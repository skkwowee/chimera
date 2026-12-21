"""Fresh flash exposure at observed preplant firearm injuries in development.

Use refugeflash's 10,981 same-tick survivor cases. The primary outcome is
a win for the injured side. Death means the victim dies through tick +64.
Adv means more deaths on the shooter's side than the victim's in ticks
1..128, including all causes. Reply means the victim hurts the shooter with
a gun within 32 ticks. The round ending is absorbing for these outcomes.

Join flash_duration changes at detonation tick for all ten players against
one tick earlier, retaining the most recent changed positive report within
384 ticks before injury. Require the same value at injury minus one, then
subtract elapsed time to estimate remaining seconds. Repeated values or
overlap can confound this proxy. Fresh means positive estimated remainder
and a change within 64 ticks. A simultaneous detonation or unknown thrower
leaves the source unresolved. Self and teammate throwers both count as
friendly. Exact refers to event timing only, never actual visual impairment.

Context includes the earlier weapon, motion, static ray, sight, smoke-age
and current binary flash controls plus both sides' roster strength. Changed
adds the earlier sampled flash-change flags. Team adds counts and remaining
exposure on both sides, withholding assignment. Exact further identifies
the pair's exposure. Rotate cycles both recipients among their live allies.
Lag shifts pair flags 31 ticks earlier. Both controls keep current team
exposure. Source adds self/team exposure and third-party opposing throws.
Helpers adds nearby allies' exposure on both sides. Two-column controls add
changes counted per side, rotated changes, fresh
flags at the measured event, or fresh exposures weighted by estimated time
remaining clipped at two seconds. Assist_two restricts to a third-party
enemy thrower. Cohort scopes overlap.
Cohort gain is raw win rate minus context predictions, with series intervals.

Refits exclude the test event, map and both teams. Positive score gain
means lower Brier. Bootstrap intervals hold predictions fixed. First scores
only the first eligible injury per round, ordered by tick then victim slot.
Repeat injuries remain in training. No causal or validation claims.
"""

import sys

import numpy as np
import pandas as pd
from gaplivecache16 import DemoParser, sources
from history16 import OUT, development, load_forecasts

ROOT = OUT / "rippleflash_local"


def extract(path, key, frame):
    parser = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    pops = parser.parse_event("flashbang_detonate")
    time = pops.tick.to_numpy(int)
    raw = parser.parse_ticks(
        ["team_num", "health", "flash_duration"], ticks=np.unique(np.r_[bounds[:, 0], time - 1, time]).tolist()
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert raw.index.is_unique
    bank = []
    for k, sub in frame.groupby("round"):
        start, end = bounds[k - 1]
        first = raw.loc[start]
        ids = [p for team in (2, 3) for p in sorted(first.index[(first.team_num == team) & (first.health > 0)])]
        assert len(ids) == 10
        events = pops[(time > start) & (time <= end)]
        if events.empty:
            continue
        ticks = events.tick.to_numpy(int)
        index = pd.MultiIndex.from_product([np.c_[ticks - 1, ticks].ravel(), ids])
        z = raw.reindex(index)[["health", "flash_duration"]].to_numpy(float).reshape(-1, 2, 10, 2)
        dup = events.tick.duplicated(keep=False).to_numpy()
        user = pd.Index(list(map(str, ids))).get_indexer(events.user_steamid.astype(str))
        user[dup] = -1
        for idx in np.unique(ticks, return_index=True)[1]:
            before, after = z[idx, :, :, 1]
            alive = (z[idx, :, :, 0] > 0).all(0)
            fresh = alive & (after > 0) & (after != before) & np.isfinite(before)
            bank.append(
                [sub.index.min(), ticks[idx], user[idx], *np.where(fresh, after, 0), *np.where(fresh, before, 0)]
            )
    return np.asarray(bank, float).reshape(-1, 23)


def collect(d, part=None):
    ROOT.mkdir(exist_ok=True)
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    lookup = {name: path for path, name in sources() if name in groups}
    assert len(lookup) == len(groups) == 83
    archive = []
    for k, (name, ix) in enumerate(groups.items()):
        if part is not None and k % 2 != part:
            continue
        key = name.replace("/", "_")
        file = ROOT / (key + ".npy")
        if not file.exists():
            block = extract(lookup[name], key, d.iloc[ix])
            tmp = file.with_suffix(".tmp.npy")
            np.save(tmp, block)
            tmp.replace(file)
            print(k, key, len(block), flush=True)
        archive.append(np.load(file))
    return np.vstack(archive)


def clock(z, archive, delay):
    # Reconstruct the last distinct change per recipient at a detonation.
    # Later exposure overwrites earlier exposure. Exclude the injury tick.
    idx = archive[:, 0].argsort(kind="stable")
    bank = archive[idx]
    n = len(z["r"])
    time = z["tick"] - 1 - delay
    duration = np.zeros((n, 10))
    age = np.full((n, 10), 9999)
    source = np.full((n, 10), -1)
    onset = np.zeros((n, 10), bool)
    for rnd, ix in pd.Series(z["r"]).groupby(z["r"]).indices.items():
        lo, hi = np.searchsorted(bank[:, 0], [rnd, rnd + 1])
        rows = bank[lo:hi]
        for row in rows[rows[:, 1].argsort(kind="stable")]:
            _, tick, thrower = row[:3]
            dt = time[ix] - tick
            active = ix[(dt >= 0) & (dt < 384)]
            rec = np.where(row[3:13] > 0)[0]
            if not len(active) or not len(rec):
                continue
            pair = np.ix_(active, rec)
            duration[pair] = row[3 + rec]
            age[pair] = (time[active] - tick)[:, None]
            source[pair] = thrower
            onset[pair] = row[13 + rec] == 0
    return duration, age, source, onset


def team_outcome(z):
    # All death messages in the next 128 ticks through round end.
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 5] == 1) & (ev[:, 3] >= 0)]
    diff = []
    for r, t, j in zip(z["r"], z["tick"], z["j"]):
        start, end = np.searchsorted(ev[:, 0], [r, r + 1])
        deaths = ev[start:end]
        lag = deaths[:, 1] - t
        victim = deaths[(lag > 0) & (lag <= 128), 3]
        diff.append(np.sum(np.where(victim // 5 == j // 5, -1, 1)))
    return np.array(diff)


def residual(frame, y, p, mask):
    """Unweighted conditional calibration residual with a series interval."""
    from startcover16 import bootstrap

    v = y[mask].astype(float) - p[mask]
    return bootstrap(frame.series.to_numpy()[mask])(v)


def design(z, w, base, flags, archive):
    frame = z["x"][:, w[-1]]
    now = z["x"][:, w[0]]
    r = np.arange(len(frame))
    i, j = z["i"], z["j"]
    ids = np.arange(10)
    live = now[:, :, 5] > 0
    side = j[:, None] // 5 == ids // 5
    them = ~side & live
    ours = side & live
    k = ids[None]
    surviving = ours & (k != j[:, None])
    supporting = them & (k != i[:, None])
    # Stronger team-level control at the injury clock, notably economy and
    # the distribution of living teammates around both duel participants.
    dist_j = np.linalg.norm(frame[:, :, :3] - frame[r, j, None, :3], axis=2)
    dist_i = np.linalg.norm(frame[:, :, :3] - frame[r, i, None, :3], axis=2)
    proximity = np.exp(-np.minimum(dist_i, dist_j) / 600)

    def total(v):
        return np.c_[(v * ours).sum(1), (v * them).sum(1)]

    context = np.c_[
        total(now[:, :, 5]),
        total(frame[:, :, 7]),
        total(frame[:, :, 6]),
        total((frame[:, :, 8] > 0) & (frame[:, :, 9] == 0)),
        total(proximity),
        total(frame[:, :, 7] > 3500),
    ]
    control = np.c_[base["smoke_age"], context]
    nochange = np.c_[base["fresh"], context]
    duration, age, source, onset = clock(z, archive, 0)
    valid = (duration > 0) & np.isclose(duration, frame[:, :, 14]) & live
    left = np.where(valid, (duration - age / 64).clip(0, 5), 0)
    dose = np.minimum(left, 2) / 2
    active = left > 0
    exposed = active & (age < 64)
    # Model every living player, separating team-wide opportunity from
    # assignment to the actual opposing shooter and recipient.
    team = np.c_[control, total(active), total(exposed), total(dose), total(frame[:, :, 14] > 0)]

    def roles(value, first=i, second=j):
        return np.c_[value[r, first], value[r, second]]

    def rotate(actor):
        alt = actor.copy()
        for delta in [4, 3, 2, 1]:
            test = actor // 5 * 5 + (actor + delta) % 5
            alt = np.where(live[r, test], test, alt)
        return alt

    def pair(on, recent, intensity, a, b):
        return np.c_[team, roles(on, a, b), roles(recent, a, b), roles(intensity, a, b)]

    actual = pair(active, exposed, dose, i, j)
    cyclic = pair(active, exposed, dose, rotate(i), rotate(j))
    old, ages, _, _ = clock(z, archive, 31)
    old_left = np.where((old > 0) & live & np.isclose(old, z["x"][:, w[-32], :, 14]), (old - ages / 64).clip(0, 5), 0)
    lag = pair(old_left > 0, (old_left > 0) & (ages < 64), np.minimum(old_left, 2) / 2, i, j)
    # Separate correct-team source from friendly/self exposure, and a
    # nearby assisting teammate from another survivor on the same side.
    enemy = (source >= 0) & (source // 5 != ids // 5)
    opponent = active & enemy
    known = active & (source >= 0)
    own = known & ~enemy
    third = (source != i[:, None]) & (source != j[:, None])

    def help_features(matrix):
        return np.c_[(matrix * proximity * supporting).sum(1), (matrix * proximity * surviving).sum(1)]

    # Two-column tests to separate role assignment from extra parameters.
    # Recalculate the old sampled rule identically on all other players.
    old_report = frame[:, :, 14]
    report_changed = np.zeros_like(live)
    for t in [-8, -16, -32, -64]:
        report_changed |= (old_report != z["x"][:, w[t], :, 14]) & (old_report > (-1 - t) / 64)
    report_changed &= live
    np.testing.assert_array_equal(roles(report_changed), np.c_[flags["fresh_shooter"], flags["fresh_victim"]])
    fresh_strength = exposed * dose
    features = dict(
        context=control,
        changed=nochange,
        team=team,
        team_changed=np.c_[team, flags["fresh_shooter"], flags["fresh_victim"]],
        exact=actual,
        rotate=cyclic,
        lag=lag,
        source=np.c_[actual, roles(own), roles(opponent & third)],
        helpers=np.c_[actual, help_features(dose), help_features(exposed)],
        exact_changed=np.c_[actual, flags["fresh_shooter"], flags["fresh_victim"]],
    )
    features.update(
        team_two=np.c_[control, total(report_changed)],
        rotate_two=np.c_[control, roles(report_changed, rotate(i), rotate(j))],
        event_two=np.c_[control, roles(exposed)],
        dose_two=np.c_[control, roles(fresh_strength)],
        assist_two=np.c_[control, roles(opponent & third & exposed)],
        team_plus_pair=np.c_[control, total(report_changed), roles(report_changed)],
    )

    # Descriptive case definitions do not select on subsequent replies.
    def selected(actor, other):
        fresh = exposed[r, actor]
        return dict(
            fresh=fresh,
            fresh_only=fresh & ~active[r, other],
            early=fresh & (age[r, actor] < 32),
            late=fresh & (age[r, actor] >= 32),
            lingering=active[r, actor] & ~fresh,
            expired=(frame[r, actor, 14] > 0) & ~active[r, actor],
            source_enemy=fresh & enemy[r, actor],
            source_friendly=fresh & own[r, actor],
            source_assist=fresh & enemy[r, actor] & third[r, actor],
            source_direct=fresh & (source[r, actor] == other),
            clean_onset=fresh & onset[r, actor],
            large=fresh & (left[r, actor] > 1),
            weak=fresh & (left[r, actor] <= 1),
        )

    cohorts = {
        name + "_" + key: mask
        for name, actor, other in [("victim", j, i), ("shooter", i, j)]
        for key, mask in selected(actor, other).items()
    }
    cohorts.update(
        no_pair=~active[r, i] & ~active[r, j],
        both=active[r, i] & active[r, j],
        victim_help=(surviving & exposed).any(1),
        shooter_help=(supporting & exposed).any(1),
        unknown_actor=((active & (source < 0)) & ((k == i[:, None]) | (k == j[:, None]))).any(1),
        victim_change=flags["fresh_victim"],
        shooter_change=flags["fresh_shooter"],
    )
    cohorts.update(
        victim_missed=exposed[r, j] & ~flags["fresh_victim"], shooter_missed=exposed[r, i] & ~flags["fresh_shooter"]
    )
    for actor, who in [(i, "shooter"), (j, "victim")]:
        print(
            who,
            "fresh",
            exposed[r, actor].sum(),
            "changed",
            flags["fresh_" + who].sum(),
            "same",
            (exposed[r, actor] & flags["fresh_" + who]).sum(),
            "active",
            active[r, actor].sum(),
            "reports",
            (frame[r, actor, 14] > 0).sum(),
        )
    return features, cohorts


def audit(d, frame, z, features, cohorts, y):
    from breachdrop16 import predict
    from exactbridge16 import partners
    from order16 import weights
    from pressmatch16 import compare

    outcomes = list(y)
    target = np.column_stack(list(y.values())).astype(float)
    n = len(load_forecasts()[0])
    r = z["r"]
    groups = list(partners(d, r, n, "both", True))
    # Each outcome has separate coefficients and training labels.
    from concurrent.futures import ThreadPoolExecutor

    def fit(key):
        print("fit", key, flush=True)
        return key, predict(features[key], target, groups)

    with ThreadPoolExecutor(max_workers=2) as pool:
        pred = dict(pool.map(fit, features))
    # Sensitivity to the link function and penalty using a standardized,
    # clipped linear probability model with a stronger ridge penalty.
    alt = {}
    for key in ["context", "changed", "team", "team_changed", "exact", "rotate", "dose_two", "team_two", "rotate_two"]:
        x = features[key]
        estimate = np.full_like(target, np.nan)
        for train, test in groups:
            a = x[train]
            y0 = target[train].mean(0)
            u = (x - a.mean(0)) / a.std(0).clip(min=1.0e-7)
            v = u[train]
            coef = np.linalg.solve(v.T @ v + 500 * np.eye(v.shape[1]), v.T @ (target[train] - y0))
            estimate[test] = np.clip(y0 + u[test] @ coef, 0, 1)
        assert np.isfinite(estimate).all()
        alt[key] = estimate
    rows = []
    metrics = [
        ("context", "changed"),
        ("context", "team"),
        ("context", "exact"),
        ("changed", "exact"),
        ("team", "exact"),
        ("rotate", "exact"),
        ("team", "team_changed"),
        ("lag", "exact"),
        ("exact", "source"),
        ("exact", "helpers"),
        ("exact", "exact_changed"),
    ]
    metrics.extend(
        [
            ("context", "dose_two"),
            ("context", "event_two"),
            ("context", "assist_two"),
            ("team_two", "changed"),
            ("rotate_two", "changed"),
            ("changed", "event_two"),
            ("changed", "dose_two"),
            ("team_two", "team_plus_pair"),
        ]
    )
    first = ~pd.Series(r).duplicated().to_numpy()
    assert np.all((np.diff(z["tick"]) >= 0) | (np.diff(r) != 0))
    for scope, subset in dict(all=r >= 0, core=r < n, extra=r >= n, first=first).items():
        f = frame[subset]
        w = weights(f)
        for fit, p in [("logit", pred), ("ridge", alt)]:
            for ref, key in metrics:
                if ref not in p or key not in p:
                    continue
                if fit == "ridge" and scope != "all":
                    continue
                if scope != "all" and (ref, key) not in [
                    ("context", "changed"),
                    ("context", "exact"),
                    ("team", "exact"),
                    ("rotate", "exact"),
                    ("context", "dose_two"),
                    ("rotate_two", "changed"),
                ]:
                    continue
                for j, endpoint in enumerate(outcomes):
                    result = compare(f, target[subset, j], p[ref][subset, j], p[key][subset, j], w)
                    if scope == "all" and fit == "logit" and endpoint == "win":
                        print(
                            ref,
                            key,
                            np.round(
                                [
                                    result["base"],
                                    result["brier"],
                                    result["gain"],
                                    result["series_low"],
                                    result["series_high"],
                                ],
                                6,
                            ),
                        )
                    rows.append(dict(test=fit, stage=scope, outcome=endpoint, control=ref, model=key, **result))
    for name, mask in cohorts.items():
        if not mask.any():
            continue
        row = dict(test="cohort", stage=name, n=mask.sum(), rounds=len(np.unique(r[mask])))
        for j, endpoint in enumerate(outcomes):
            row[endpoint] = int(target[mask, j].sum())
            row["expected_" + endpoint] = pred["context"][mask, j].sum()
        if frame.series[mask].nunique() >= 3:
            row.update(residual(frame, target[:, 0], pred["context"][:, 0], mask))
            for j, endpoint in enumerate(outcomes[1:], 1):
                stat = residual(frame, target[:, j], pred["context"][:, j], mask)
                row.update({endpoint + "_" + k: stat[k] for k in ["gain", "low", "high"]})
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    from refugeflash16 import build
    from refugegrid16 import read

    d = development()[0]
    archive = collect(d, int(sys.argv[2]) if len(sys.argv) > 1 and sys.argv[1] == "--part" else None)
    if len(sys.argv) > 1 and sys.argv[1] == "--part":
        return
    raw = read()
    frame, z, base, outcomes, flags, _ = build(d, raw)
    w = {int(t): k for k, t in enumerate(raw["off"])}
    features, cohorts = design(z, w, base, flags, archive)
    diff = team_outcome(z)
    y = dict(win=outcomes["win"], death=~outcomes["survive_end"], adv=diff > 0, reply=outcomes["return32"])
    result = audit(d, frame, z, features, cohorts, y)
    result.to_csv(OUT / "rippleflash.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
