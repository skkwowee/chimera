"""Can missing earlier footfalls explain exposure? Development only.

At every preplant pause keep all living slots. Parse all available
player_sound step messages over the previous two seconds, collapsing
duplicates per emitter tick. Check counts and latest pulse payloads
against demosound16. Radius and source position are used by the
audibility proxy only. For each listener and tick reduce all potentially
in-range steps other than self to one anonymous bit and one friendly
bit. No hidden opponent position, metadata, count, team attribution of
unknown sounds, or opponent trajectory enters a forecast. A step in
range does not establish hearing. Missing sound channels yield zero.
No demo-wide flags enter predictors. Coverage counts are emission
records, not listener pairs. Older messages from the same player
in a 32-tick bin were discarded by the earlier latest-only approach.

Use shoreview16 personal and friendly context and grouped ridge models.
Latest replicates its discount forecast, including its latest-only
step cues. Raw uses all messages in half-second bins. Full also matches
anonymous with potential friendly pulses in 125 ms bins. This flags
excess pulse activity, equivalent to more occupied anonymous than
friendly bins within a half second. Aligned replaces the interpolated
half-second listener trajectory with interpolated 8 Hz samples using
poseprior16. Quarter, finer and tight use 16, 4 and 1 tick matching.
Tight is a high precision telemetry bound. Rolling treats pulses as
matched if any friendly pulse is within four ticks on either side,
clipped to the end of each half-second interval. Rhythm adds timing of
excess activity in the two most recent half seconds. Repeat describes
two or more occupied excess bins in the last second. Lag pairs full anonymous
activity with older excess cues. Wrong uses a cyclic living teammate's
excess cues where possible. Counts uses the number of busy 125 ms bins.
React pairs excess cues at ages 32..63 ticks with subsequent movement
and turn. Before uses movement preceding that interval. Peer substitutes
a living teammate's movement. None tests a causal benefit.

Every refit omits both test teams, tournament and map. Targets measure
first positive opposing firearm damage and any death in ticks 1..128
through round end. Short rounds with no event remain negatives. Gain is
lower Brier for the named model. Intervals are pointwise over series
holding fitted scores fixed. Quiet means no firing, HP loss or potential
enemy sight sampled by observer in the last second. Added and removed
denote changes to the excess flag on quiet observations. First picks
one earliest quiet clock per player-round. Alerts pick the first clock
over threshold in each scope per player-round. Median is in seconds,
lead counts positives with at least a second of warning.

Paired rows describe quiet teammates at the same clock with anonymous
step activity. In each team-clock compare full excess activity versus
none and weight all eligible team-clocks equally. Missing requires
no excess in latest. Extra requires excess in latest. Same also matches
anonymous occupied-bin count, weighting each clock/count cell equally.
Delayed requires the first event in ticks 64..128, scoring earlier ones
as failures. Residual subtracts the forecast gap from the rate gap.
"""

import numpy as np
import pandas as pd
from crestview16 import targets
from fireclock16 import DemoParser, sources
from history16 import OUT, development
from prismcue16 import ridge
from rotateroute16 import bootstrap
from shoreview16 import assemble


def read_demo(path, name, d):
    key = name.replace("/", "_") + ".npz"
    out = OUT / "tideview_local" / key
    if out.exists():
        return np.load(out)["rows"]
    bounds = np.load(OUT / "smokecenters_local" / key)["rounds"]
    parser = DemoParser(str(path))
    steps = parser.parse_event("player_sound", player=["X", "Y", "Z"])
    lines = []
    if isinstance(steps, pd.DataFrame) and not steps.empty:
        steps = steps[steps.step == 1].drop_duplicates(["tick", "user_steamid"], keep="last")
        roster = parser.parse_ticks(["team_num", "health"], ticks=bounds[:, 0].tolist())
        roster = roster[(roster.health > 0) & roster.team_num.isin([2, 3])]
        for num, f in d.groupby("round"):
            start, end = bounds[num - 1]
            team = roster[roster.tick == start]
            ids = [str(i) for t in (2, 3) for i in sorted(team.loc[team.team_num == t, "steamid"])]
            assert len(set(ids)) == 10
            ev = steps[(steps.tick >= start) & (steps.tick <= end)]
            ages = start + f.seconds.to_numpy()[:, None] * 64 - ev.tick.to_numpy()[None, :]
            ix, hit = np.where((ages >= 0) & (ages < 128))
            if not len(ix):
                continue
            slot = pd.Index(ids).get_indexer(ev.user_steamid.astype(str))[hit]
            assert (slot >= 0).all()
            pos = ev[["radius", "user_X", "user_Y", "user_Z"]].to_numpy()[hit]
            lines.append(np.c_[f.index.to_numpy()[ix], slot, ages[ix, hit], pos])
    rows = np.vstack(lines).astype("f") if lines else np.empty((0, 7), "f")
    assert np.isfinite(rows).all()
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, rows=rows)
    tmp.replace(out)
    return rows


def collect(d):
    (OUT / "tideview_local").mkdir(exist_ok=True)
    names = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    done = set()
    rows = []
    for path, name in sources():
        if name not in names:
            continue
        assert name not in done
        rows.append(read_demo(path, name, d.iloc[names[name]]))
        done.add(name)
        if len(done) % 10 == 0:
            print(len(done), flush=True)
    assert done == set(names)
    return np.vstack(rows)


def check(rows, d, pre):
    foot = np.load(OUT / "demosound-local.npz")["events"][:, -4:, :, 1]
    r, slot, lag = rows[:, :3].T.astype(int)
    assert ((lag >= 0) & (lag < 128)).all()
    index = (r, 3 - lag // 32, slot)
    count = np.zeros(foot.shape[:3], int)
    np.add.at(count, index, 1)
    np.testing.assert_array_equal(count, foot[..., 0])
    minimum = np.full_like(count, 128)
    np.minimum.at(minimum, index, lag)
    latest = lag == minimum[index]
    np.testing.assert_array_equal(latest.sum(), (count > 0).sum())
    np.testing.assert_allclose(foot[index][latest, 1:], np.c_[lag[latest] % 32, rows[latest, 3:]], atol=0.01)
    assert (rows[:, 3] > 0).all()
    valid = np.isin(r, pre)
    metrics = []
    for band, m in (("all", np.ones(len(r), bool)), ("preplant", valid), ("recent", valid & (lag < 64))):
        keys = d.iloc[r[m]][["series", "demo"]].drop_duplicates()
        metrics.append(
            dict(
                score="coverage",
                scope=band,
                n=m.sum(),
                latest=(m & latest).sum(),
                skipped=(m & ~latest).sum(),
                radius_min=rows[m, 3].min(),
                radius_max=rows[m, 3].max(),
                demos=len(keys),
                series=keys.series.nunique(),
            )
        )
    return rows[valid], latest[valid], metrics


def render(h, pre, rows, last, high=False):
    # The acoustic front-end consumes coordinates to test range only.
    # Each listener gets only two bit arrays: aggregate and friendly.
    r, slot, age = rows[:, :3].T.astype(int)
    idx = np.searchsorted(pre, r)
    np.testing.assert_array_equal(pre[idx], r)
    live = h[pre, -1, :, 5] > 0
    poses = np.load(OUT / "poseprior-local.npy", mmap_mode="r") if high else h
    every = 8 if high else 32
    mask = np.zeros((3, len(pre), 10, 128), bool)
    side = np.arange(10) // 5
    for start in range(0, len(r), 20000):
        q = slice(start, start + 20000)
        a = age[q]
        g = -1 - a // every
        origin = poses[r[q], g, :, :3]
        previous = poses[r[q], g - 1, :, :3]
        delta = (a % every)[:, None, None].astype("f") / every
        pos = origin * (1 - delta) + previous * delta
        reach = np.linalg.norm(pos - rows[q, None, 4:], axis=2) <= rows[q, 3, None]
        reach &= (np.arange(10) != slot[q, None]) & live[idx[q]]
        j, i = np.where(reach)
        who = slot[q][j]
        index = idx[q][j], i, a[j]
        mask[0][index] = True
        good = who // 5 == side[i]
        mask[1][tuple(z[good] for z in index)] = True
        take = last[q][j]
        mask[2][tuple(z[take] for z in index)] = True
    return mask[:, live]


def pool(bits, width=8):
    return bits.reshape(len(bits), 4, 32 // width, width).any(3)


def covariates(d, h):
    from gapfresh16 import rotate

    pre = np.flatnonzero(~h[:, -1, :, 13].any(1))
    rows, last, summary = check(collect(d), d, pre)
    full, friend, retained = render(h, pre, rows, last)
    fast, ally, _ = render(h, pre, rows, last, True)
    t, x, source = assemble(d, h)
    r, i = t["r"], t["i"]
    live = h[pre, -1, :, 5] > 0
    s, slot = np.where(live)
    np.testing.assert_array_equal(pre[s], r)
    np.testing.assert_array_equal(i, slot)
    peer = rotate(live)[s, i]
    other = np.full(live.shape, -1)
    other[s, i] = np.arange(len(r))
    alt = other[s, peer]
    assert (alt >= 0).all()
    np.testing.assert_array_equal(t["step"], retained[:, :64].any(1))
    assert not (retained & ~full).any() and not (friend & ~full).any()
    # Only the two friendly bits at the end of team use the truncation.
    clean = x[:, source["team"][:-2]]
    np.testing.assert_array_equal(x[:, source["team"][-2:]].any(1), t["friendly"])
    legacy = x[:, source["discount"]]
    del x
    quiet = t["quiet"]
    elapsed = d.seconds.to_numpy()[r]
    phase = np.eye(4)[np.digitize(elapsed, [20, 40, 60]), :3]
    with np.load(OUT / "mapopen-local.npz") as z:
        visible = z["x"][~h[z["r"], -1, :, 13].any(1), 1] / 20
    self_step = np.load(OUT / "demosound-local.npz")["events"][r, -1, i, 1, 0] > 0

    def core(all_cues, known):
        sound = all_cues[:, :64].reshape(len(r), 2, 32).any(2)
        mates = known[:, :64].reshape(len(r), 2, 32).any(2)
        u, v = sound.T
        tech = np.c_[sound, u & v, u * t["weapon"], u * self_step]
        state = (phase[:, :, None] * tech[:, None, :] * quiet[:, None, None]).reshape(len(r), -1)
        return np.c_[
            mates,
            sound,
            u & v,
            u & ~v,
            u * t["fired"],
            u * t["hit"],
            u * t["slow"],
            u * t["seen"],
            u * t["blind"],
            u * visible,
            u * (i >= 5),
            state,
        ]

    def cue(z):
        u, v = z.T
        return np.c_[
            z,
            u & v,
            u * t["blind"],
            u * t["weapon"],
            u * t["open"],
            u * t["slow"],
            u * t["fired"],
            u * quiet,
            u * t["own_steps"],
            u * (elapsed < 20),
            v * quiet,
        ]

    def unresolved(a=full, b=friend, width=8):
        heard = pool(a, width)
        good = pool(b, width)
        return (heard & ~good).any(2)

    excess = unresolved()
    finer = unresolved(width=4)
    tight = unresolved(width=1)
    aligned = unresolved(fast, ally)
    busy = pool(full)[:, :2].sum(2)
    known = pool(friend)[:, :2].sum(2)
    np.testing.assert_array_equal(excess[:, :2], busy > known)

    def reaction(j, k):
        u = h[r, k, j]
        v = h[r, k - 1, j]
        w = h[r, k - 2, j]
        speed = np.linalg.norm(u[:, :2] - v[:, :2], axis=1) / 125
        brake = np.linalg.norm(v[:, :2] - w[:, :2], axis=1) / 125 - speed
        yaw = abs((u[:, 3] - v[:, 3] + 180) % 360 - 180) / 90
        return excess[:, 1, None] * np.c_[speed, brake, abs(brake), yaw, u[:, 11], speed < 0.2, yaw > 0.33]

    current = excess[:, :2]
    # Match across arbitrary bin edges, without using later activity.
    from scipy.ndimage import maximum_filter1d

    window = friend[:, :64].reshape(len(r), 2, 32)
    nearby = maximum_filter1d(window, size=9, axis=2, mode="constant")
    roll = (full[:, :64].reshape(len(r), 2, 32) & ~nearby).any(2)
    bins = pool(full)[:, :2] & ~pool(friend)[:, :2]
    flat = bins.reshape(len(r), 8)
    delay = np.where(flat.any(1), flat.argmax(1), 8)
    more = flat.sum(1) >= 2
    rhythm = np.c_[
        bins.sum(2), more, delay / 8, flat[:, 0], flat[:, 1], more * t["slow"], more * t["blind"], more * quiet
    ]
    t.update(repeat=more)
    t.update(
        full=current.any(1),
        fast=aligned[:, :2].any(1),
        anonymous=full[:, :64].any(1),
        ally=friend[:, :64].any(1),
        full_bins=busy.sum(1),
        ally_bins=known.sum(1),
        quarter=unresolved(width=16)[:, :2].any(1),
    )
    # Use only the legacy cue columns from shoreview. Check reproduction
    # against its saved forecasts to guard against a changed interface.
    blocks = dict(
        base=clean,
        legacy=legacy[:, np.r_[source["phase"].size : source["clock"].size, -14:0]],
        raw=core(full, friend),
        fine=cue(current),
        rolling=cue(roll),
        rhythm=rhythm,
        fast=core(fast, ally),
        aligned=cue(aligned[:, :2]),
        quarter=cue(unresolved(width=16)[:, :2]),
        tight=cue(tight[:, :2]),
        finer=cue(finer[:, :2]),
        wrong=cue(current[alt]),
        lag=cue(excess[:, 2:]),
        counts=np.c_[busy, known],
        react=reaction(i, -1),
        before=reaction(i, -3),
        peer=reaction(peer, -1),
    )
    ids = {}
    start = 0
    for name, val in blocks.items():
        ids[name] = np.arange(start, start + val.shape[1])
        start += val.shape[1]

    def cols(*keys):
        return np.concatenate([ids["base"]] + [ids[k] for k in keys])

    forms = dict(latest=cols("legacy"), raw=cols("raw"), full=cols("raw", "fine"), aligned=cols("fast", "aligned"))
    for key in ("rolling", "quarter", "tight", "finer", "wrong", "lag", "counts"):
        forms[key] = cols("raw", key)
    for key in ("rhythm", "react", "before", "peer"):
        forms[key] = cols("raw", "fine", key)
    return t, np.column_stack(list(blocks.values())), forms, summary


def paired(d, t, task, lag, pred):
    r, i = t["r"], t["i"]
    y = (lag > 0) & (lag <= 128)
    quiet = t["quiet"]
    focus = t["full"]
    voice = t["anonymous"]
    prior = t["fine_unexplained"]
    rows = []
    for scope, mask in dict(
        cue=quiet & voice,
        missing=quiet & voice & ~prior,
        extra=quiet & voice & prior,
        same=quiet & voice,
        stable=quiet & voice & ~t["own_steps"] & t["weapon"] & ~t["blind"],
    ).items():
        key = 2 * r + i // 5
        if scope == "same":
            key = key * 9 + t["full_bins"]
        a = mask & focus
        b = mask & ~focus
        size = key.max() + 1
        left = np.bincount(key[a], minlength=size)
        right = np.bincount(key[b], minlength=size)
        keep = np.flatnonzero((left > 0) & (right > 0))
        if len(keep) < 50:
            continue

        def avg(z, a=a, b=b, key=key, size=size, keep=keep, left=left, right=right):
            u = np.bincount(key[a], z[a], minlength=size)[keep] / left[keep]
            v = np.bincount(key[b], z[b], minlength=size)[keep] / right[keep]
            return u, v

        compare = bootstrap(d, keep // (18 if scope == "same" else 2))
        for label, event in (("paired", y), ("delayed", y & (lag >= 64))):
            a1, b1 = avg(event)
            rows.append(
                dict(
                    target=task,
                    score=label,
                    scope=scope,
                    n=len(keep),
                    rate=a1.mean(),
                    other=b1.mean(),
                    **compare(a1 - b1),
                )
            )
        for model in ("full", "latest", "raw", "counts"):
            u, v = avg(pred[model])
            a1, b1 = avg(y)
            rows.append(
                dict(
                    target=task,
                    score="residual",
                    scope=scope,
                    model=model,
                    n=len(keep),
                    rate=(a1 - b1).mean(),
                    estimate=(u - v).mean(),
                    **compare(a1 - b1 - u + v),
                )
            )
    return rows


def evaluate(d, t, task, lag, pred):
    r, i = t["r"], t["i"]
    y = (lag > 0) & (lag <= 128)
    quiet = t["quiet"]
    unit = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")

    def first(mask):
        a = order[mask[order]]
        j = a[np.unique(unit[a], return_index=True)[1]]
        return np.isin(np.arange(len(r)), j)

    prior = t["fine_unexplained"]
    full = t["full"]
    scopes = dict(
        all=r >= 0,
        quiet=quiet,
        first=first(quiet),
        T=quiet & (i < 5),
        CT=quiet & (i >= 5),
        repeat=quiet & t["repeat"],
        single=quiet & full & ~t["repeat"],
        retained=quiet & prior & full,
        added=quiet & full & ~prior,
        removed=quiet & prior & ~full,
        neither=quiet & ~prior & ~full,
        paired=quiet & full & t["ally"],
        loud=quiet & t["anonymous"],
        flash=quiet & t["blind"],
        peer=quiet & t["other"],
    )
    tests = [("full", key) for key in ("latest", "raw", "quarter", "tight", "finer", "wrong", "lag", "counts")]
    tests += [
        ("rhythm", "full"),
        ("rhythm", "latest"),
        ("rolling", "full"),
        ("rolling", "latest"),
        ("aligned", "full"),
        ("aligned", "latest"),
        ("react", "full"),
        ("react", "peer"),
        ("react", "before"),
    ]
    rows = []
    for label, mask in scopes.items():
        if mask.sum() < 20:
            continue
        compare = bootstrap(d, r[mask])
        for name, ref in tests:
            if label not in ("all", "quiet", "first", "loud") and (name, ref) != ("full", "latest"):
                continue
            p = pred[name][mask]
            q = pred[ref][mask]
            u = (p - y[mask]) ** 2
            v = (q - y[mask]) ** 2
            rows.append(
                dict(
                    target=task,
                    score="brier",
                    scope=label,
                    model=name,
                    ref=ref,
                    n=mask.sum(),
                    events=y[mask].sum(),
                    rate=y[mask].mean(),
                    estimate=p.mean(),
                    other=q.mean(),
                    brier=u.mean(),
                    base=v.mean(),
                    **compare(v - u),
                )
            )
    for label in ("all", "quiet"):
        mask = scopes[label]
        for name in ("latest", "full", "aligned", "react", "tight", "rhythm"):
            for threshold in (0.1, 0.2, 0.4) if label == "all" else (0.05, 0.1, 0.2):
                calls = first(mask & (pred[name] >= threshold))
                if not calls.any():
                    continue
                hits = calls & y
                rows.append(
                    dict(
                        target=task,
                        score="alert",
                        scope=label,
                        model=name,
                        threshold=threshold,
                        n=calls.sum(),
                        rate=y[calls].mean(),
                        estimate=pred[name][calls].mean(),
                        events=hits.sum(),
                        false=calls.sum() - hits.sum(),
                        series=d.series.iloc[r[calls]].nunique(),
                        lead=(hits & (lag >= 64)).sum(),
                        median=np.median(lag[hits]) / 64 if hits.any() else np.nan,
                    )
                )
    return rows + paired(d, t, task, lag, pred)


def main():
    d, h = development()[:2]
    t, x, forms, rows = covariates(d, h)
    scores = {}
    for task, lag in targets(t).items():
        y = (lag > 0) & (lag <= 128)
        pred = ridge(d, t["r"], x, y, forms)
        path = OUT / "shoreview-local.npz"
        if path.exists():
            with np.load(path) as old:
                np.testing.assert_array_equal(old["r"], t["r"])
                np.testing.assert_array_equal(old["i"], t["i"])
                np.testing.assert_allclose(old[task + "_discount"], pred["latest"], atol=1e-8)
        rows.extend(evaluate(d, t, task, lag, pred))
        print(task, len(y), y.sum(), flush=True)
        scores.update(
            {
                task + "_" + k: p
                for k, p in pred.items()
                if k in ("latest", "raw", "full", "tight", "aligned", "react", "rhythm")
            }
        )
    np.savez_compressed(OUT / "tideview-local.npz", **scores, **t)
    pd.DataFrame(rows).to_csv(OUT / "tideview.csv", index=False, float_format="%.9g")


if __name__ == "__main__":
    main()
