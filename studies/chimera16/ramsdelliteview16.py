"""Ramsdellite. Which gunfire reports matter after a teammate dies?

Development only, extending Hausmannite. A quiet responder lacks an
estimated enemy screen at impact and 16 ticks earlier. A nearby recent
friendly shooter had one estimated rival on screen at impact and is
gun-killed by that rival within 32 ticks. Keep one reading per death
and responder, using the earliest qualifying impact. Set zero at the
first four-tick pose checkpoint at or after death. Re-evaluate every
eight ticks to +32, requiring an open round, living responder and
killer and no sampled line to that rival through the reading. This
selection uses spectator labels. It is unsuitable as a live trigger.

Line denotes first estimated same-rival screen in the next second.
Ordered also requires the first post-reading gunshot strictly after
that screen and no more than 32 ticks later, still by one second.
Safe requires survival through death +96 or earlier round end. Trade
requires a return gun kill on the rival by that deadline. All labels
use Hausmannite conventions. The estimated screen includes static
walls, smoke, flash and camera checks. No perception, targeting,
communication or causal effect can be verified. Win is per responder,
so several rows can share the same underlying outcome.

Primary at +16 ticks compares Sector to Pulse, testing estimated bearing
beyond activity, movement and friendly masking. The same development
sample suggested a Gun signal here, so this remains exploratory.
Full and Gun replicate Hausmannite features and solver. Full combines
public counts, friendly status, movement and projected point visibility
along the last sampled aim of the fallen ally. Gun appends the estimated
number of occupied bins in each quarter second, then three angular
alignments. Each angle uses the maximum exp(6*(cosine - 1)) across
active sectors against the responder's current and prior yaw, and the
ally's last sampled yaw. Prior responder yaw is at least 12 ticks old.
Counts keeps only bin occupancy, Raw_direction only alignments. Step
uses analogous estimated footstep sectors from Hausmannite.

Render anonymous gunfire from the preceding 32 ticks in four 8-tick
bins within 2,000 game units. Suppress a bin if any other nearby ally
fires during that bin. Use the circular resultant azimuth of the rest,
rounded to 30 degrees relative to current facing. Use interpolation
only between poses ending by the recording instant. Only anonymous
angular summaries and activity enter, never opponent states. The
mask itself is informative about friendly firing cadence and geometry.
Mask adds these suppression flags and count summaries to Full.
Motion also controls for trajectory, facing, turns and alignment to
the last ally position and gaze. Pulse adds occurrence counts to Motion,
Sector adds Gun's three angle features to Pulse.

Wrong substitutes the nearest other living teammate's report where
available. Rotate and Reverse shift the same sectors by 90 or 180
degrees. Ally replaces their bearing by that of the fallen teammate.
World rounds to global 30-degree bins. Rewind uses the prior 8-tick
reading, Opening the first death checkpoint, both evaluated with the
current movement and orientation controls. Just_aim and Just_ally restrict
the alignment comparison. Before, Death, After and Without limit emitted
shots to before, at, after or excluding the actual death tick, keeping
all friendly suppression. Fresh and Old use only the most recent or
earlier 16 ticks. At +16, Fresh covers strictly after the opening
checkpoint. Track adds estimated alignment to movement, aiming changes
and apparent sector drift using the most recent reported sector in
each half. Reordered reverses the bins for those extra features only.
The same source need not emit consecutive reports.

As an exploratory follow-up at +16, forecast responder yaw over the
next 16 ticks. Compare two binary Briers averaged for positive and
negative turns over five degrees. Death, early round end or missing
pose counts as neither. Path adds signed recent turns and directions
to Pulse. Own adds the most recent active bin presence and relative
cosine and sine. Magnitude drops sine. Neighbour and Stale replace
that report with another listener's or the opening checkpoint's.
Turn_counts compares turns in and against the sector's direction,
excluding front and rear sectors. This raw contrast is confounded by
trajectory. Disagreement requires opposing sine signs and product
below -0.1. Folds and training standardization match Line.

Use separate fits for each reading, with the same cohort per comparison.
Different ages select different survivors and horizons. Strict excludes
both teams, event and map. Teams allows map. Maps excludes only map.
Series percentile intervals use 5,000 resamples holding predictions
fixed. Positive Brier gain favors Model over Ref. No multiple comparison
adjustment. First retains the first eligible death per round. Calls
take the first crossing per round, highest probability in a tie. Lead
is median seconds on hits, onset and delay are ticks. Examples choose
a large increase versus Pulse on previously unfired responders. Impact
tick is absolute, all subsequent times relative to impact at 64 Hz.
Team slots are one-based.

"""

from itertools import pairwise

import numpy as np
import pandas as pd
from apatiteview16 import wrap
from epidotecue16 import angle
from hausmanniteview16 import (
    OUT,
    bootstrap,
    design,
    events,
    features,
    first,
    folds,
    history,
    load,
    logits,
    norm,
    pose,
    read,
    subset,
    window,
)
from scipy.special import expit

FILE = OUT / "ramsdelliteview.csv"
AGES = (0, 8, 16, 24, 32)


def data():
    ds = load()
    d = ds[0]
    z = read()
    base = design(ds, z)
    initial = history(base, z)
    pieces = []
    for age in AGES:
        at = base["clock"] + age
        pos = initial["x"][np.arange(len(at)), initial["off"].searchsorted(at)]
        measured = (pos[np.arange(len(at)), base["i"], 5] > 0) & (pos[np.arange(len(at)), base["opponent"], 5] > 0)
        valid = (
            (base["loss"] > at) & (base["foe_loss"] > at) & (base["remaining"] > at) & (base["line"] > at) & measured
        )
        pieces.append(subset(dict(base, when=at, delay=at - base["clock"]), valid))
    del initial
    t = {k: np.concatenate([part[k] for part in pieces]) for k in pieces[0]}
    bank = history(t, z)
    y = events(ds, t)
    x = features(ds, t, z, bank)
    raw = ds[3]
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    print("ages", [(a, int((t["delay"] == a).sum())) for a in AGES], flush=True)
    forms = sectors(bank, guns, t, x)
    return d, t, y, forms


def render(bank, guns, t, at, listener, when):
    """Reported sector only. Active-bin friendly suppression is kept in all event controls."""
    row, e = window(guns, t["r"], t["tick"] + at - 32, 32)
    src = e[:, 2]
    lag = t["tick"][row] + at[row] - e[:, 1]
    off = at[row] - lag
    right = bank["off"].searchsorted(off)
    left = right - 1
    assert (left >= 0).all() and (bank["off"][right] <= at[row]).all()
    amount = (off - bank["off"][left]) / (bank["off"][right] - bank["off"][left])

    def loc(player):
        lo = bank["x"][row, left, player, :3]
        hi = bank["x"][row, right, player, :3]
        return lo * (1 - amount[:, None]) + hi * amount[:, None]

    ear = listener[row]
    delta = loc(src) - loc(ear)
    keep = (ear != src) & (norm(delta) <= 2000)
    ally = src // 5 == ear // 5
    band = lag // 8
    friend = np.zeros((len(at), 4), bool)
    friendly = keep & ally
    friend[row[friendly], band[friendly]] = True
    nudge = delta[:, :2] / norm(delta[:, :2]).clip(0.01)[:, None]
    loss = e[:, 1] - (t["tick"][row] + t["death"][row])
    mask = {"all": keep}
    if when:
        mask.update(
            before=keep & (loss < 0), death=keep & (loss == 0), after=keep & (loss > 0), without=keep & (loss != 0)
        )
    head = pose(bank, t, at, listener)[:, 3, None]
    reports = {}
    for key, m in mask.items():
        vector = np.zeros((len(at), 4, 2))
        np.add.at(vector, (row[m], band[m]), nudge[m])
        active = (norm(vector) > 1e-5) & ~friend
        yaw = head + 30 * np.rint(wrap(angle(vector) - head) / 30)
        reports[key] = active, np.where(active, yaw, 0)
        if key == "all":
            reports["world"] = active, np.where(active, 30 * np.rint(angle(vector) / 30), 0)
    return friend, reports


def affinity(v):
    return np.exp(6 * (np.cos(np.deg2rad(v)) - 1))


def sectors(bank, guns, t, x):
    n = len(t["r"])
    at = t["when"]
    who = t["i"]
    row = np.arange(n)
    now = pose(bank, t, at, who)
    past = pose(bank, t, np.where(at >= 12, at - 12, -16), who)
    prev = pose(bank, t, np.where(at >= 16, at - 16, -16), who)
    prior = pose(bank, t, t["clock"], who)
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    # A nearby living teammate is a more stringent wrong-listener control than a remote one.
    group = np.arange(10)[None, :] // 5 == t["side"][:, None]
    live = bank["x"][row, bank["off"].searchsorted(at)]
    distance = norm(live[:, :, :3] - now[:, None, :3])
    distance[~group | (live[:, :, 5] <= 0)] = np.inf
    distance[row, who] = np.inf
    switch = distance.min(1) < np.inf
    other = np.where(switch, distance.argmin(1), who)
    assert (other // 5 == who // 5).all()
    friend, reports = render(bank, guns, t, at, who, True)
    _, borrow = render(bank, guns, t, at, other, False)
    _, opening = render(bank, guns, t, t["clock"], who, False)
    _, rewind = render(bank, guns, t, np.maximum(t["clock"], at - 8), who, False)
    active, yaw = reports["all"]
    assert (active.any(1) == t["gun"]).all()
    last_yaw = ally[:, 3]

    def occupancy(on):
        return np.c_[on[:, :2].sum(1), on[:, 2:].sum(1)]

    def align(on, az):
        return np.column_stack([(on * affinity(az - y[:, None])).max(1) for y in (now[:, 3], past[:, 3], last_yaw)])

    def simple(report):
        on, az = report
        return np.c_[occupancy(on), align(on, az)]

    basic = simple(reports["all"])
    np.testing.assert_allclose(basic, x["gun"][:, -5:], atol=1e-6)
    print("reproduced sectors", n, active.sum(), friend.sum(), flush=True)
    shift = now[:, :2] - prev[:, :2]
    motion = angle(shift)
    travelled = norm(shift) > 1.0
    lead = angle(ally[:, :2] - now[:, :2])

    def change(heading):
        return affinity(heading - now[:, 3]) - affinity(heading - prev[:, 3])

    controls = np.c_[
        norm(shift),
        abs(wrap(now[:, 3] - prev[:, 3])),
        abs(wrap(now[:, 3] - prior[:, 3])),
        travelled * affinity(motion - last_yaw),
        travelled * affinity(motion - now[:, 3]),
        affinity(lead - now[:, 3]),
        affinity(lead - last_yaw),
        affinity(last_yaw - now[:, 3]),
        change(last_yaw),
        change(lead),
        travelled * change(motion),
        friend,
        occupancy(friend),
    ]
    trajectory = np.c_[x["full"], controls]
    coarse = occupancy(active)

    def directed(az):
        return np.c_[coarse, align(active, az)]

    forms = dict(
        full=x["full"],
        gun=x["gun"],
        step=x["step"],
        counts=np.c_[x["full"], coarse],
        motion=trajectory,
        mask=np.c_[x["full"], friend, occupancy(friend)],
        pulse=np.c_[trajectory, coarse],
        sector=np.c_[trajectory, basic],
        wrong=np.c_[trajectory, simple(borrow["all"])],
        opening=np.c_[trajectory, simple(opening["all"])],
        rewind=np.c_[trajectory, simple(rewind["all"])],
        world=np.c_[trajectory, simple(reports["world"])],
        ally=np.c_[trajectory, directed(lead[:, None])],
        just_aim=np.c_[trajectory, coarse, basic[:, 2]],
        just_ally=np.c_[trajectory, coarse, basic[:, 4]],
        raw_direction=np.c_[x["full"], basic[:, 2:]],
        rotate=np.c_[trajectory, directed(yaw + 90)],
        reverse=np.c_[trajectory, directed(yaw + 180)],
    )
    for name in ("before", "death", "after", "without"):
        forms[name] = np.c_[trajectory, simple(reports[name])]
    t.update(
        friend=friend.any(1),
        changed=switch,
        blocked_new=friend[:, :2].any(1),
        blocked_old=friend[:, 2:].any(1),
        opening_diff=(active != opening["all"][0]).any(1),
        discrim=switch & (np.abs(align(active, yaw)[:, 0] - simple(borrow["all"])[:, 2]) > 0.05),
        before=reports["before"][0].any(1),
        exact=reports["death"][0].any(1),
        after=reports["after"][0].any(1),
        no_death=reports["without"][0].any(1),
        wrong_diff=(active != borrow["all"][0]).any(1),
        prior=opening["all"][0].any(1),
    )

    # Expose alignment changes only relative to anonymous sectors already available.
    def track(on, az):
        recent = on[:, :2].any(1)
        old = on[:, 2:].any(1)
        both = recent & old
        newest = az[row, on[:, :2].argmax(1)]
        earlier = az[row, 2 + on[:, 2:].argmax(1)]
        delta = wrap(newest - earlier)
        drift = wrap(now[:, 3] - prev[:, 3])

        def near(v):
            return affinity(newest - v) * recent

        def was(v):
            return affinity(earlier - v) * old

        return np.c_[
            recent,
            old,
            both,
            near(now[:, 3]),
            near(last_yaw),
            was(now[:, 3]),
            was(last_yaw),
            near(now[:, 3]) - near(prev[:, 3]),
            was(now[:, 3]) - was(prev[:, 3]),
            travelled * near(motion),
            travelled * was(motion),
            both * affinity(delta),
            both * affinity(delta - drift),
        ]

    forms["track"] = np.c_[trajectory, basic, track(active, yaw)]
    forms["reordered"] = np.c_[trajectory, basic, track(active[:, ::-1], yaw[:, ::-1])]

    def half(sl):
        on = active[:, sl]
        return np.c_[trajectory, on.sum(1), align(on, yaw[:, sl])]

    forms["fresh"] = half(slice(None, 2))
    forms["old"] = half(slice(2, None))
    changed = align(active, yaw)[:, 0] - align(active, yaw)[:, 1]
    t.update(
        toward=active.any(1) & (changed > 0.05),
        away=active.any(1) & (changed < -0.05),
        turn=changed,
        recent=active[:, :2].any(1),
        older=active[:, 2:].any(1),
    )

    def signed(report):
        on, az = report
        present = on.any(1)
        azimuth = az[row, on.argmax(1)]
        diff = np.deg2rad(azimuth - now[:, 3])
        return np.c_[present, present * np.cos(diff), present * np.sin(diff)]

    def relative(theta):
        return np.sin(np.deg2rad(theta - now[:, 3]))

    signed_path = np.c_[
        wrap(now[:, 3] - past[:, 3]),
        wrap(now[:, 3] - prev[:, 3]),
        relative(lead),
        relative(last_yaw),
        travelled * relative(motion),
    ]
    future = pose(bank, t, at + 16, who)
    observed = (t["loss"] > at + 16) & (t["remaining"] >= at + 16) & (future[:, 5] > 0)
    t.update(
        path=signed_path,
        own=signed(reports["all"]),
        neighbour=signed(borrow["all"]),
        stale=signed(opening["all"]),
        future_yaw=np.where(observed, wrap(future[:, 3] - now[:, 3]), 0),
    )
    assert all(np.isfinite(a).all() for a in forms.values())
    return forms


KEYS = ("line", "ordered", "trade", "fire", "safe", "win", "stable", "hit")
CORE = ("full", "gun", "motion", "pulse", "sector", "track")
EXTRA = ("fresh", "opening", "wrong", "rotate", "after", "world")


def estimate(d, t, x, y, delay):
    group, splits = folds(d, t["r"])
    p = {s: {} for s in splits}
    full = np.column_stack([y[k] for k in KEYS]).astype(float)
    for mode, data in x.items():
        if delay != 16 and mode not in (*CORE, "opening", "wrong", "after", "step", "counts"):
            continue
        main = mode in CORE or (delay == 16 and mode in EXTRA)
        for split, parts in splits.items():
            if split != "strict" and not main:
                continue
            res = {k: np.full(len(group), np.nan) for k in KEYS}
            for a, b in parts:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), 2 * ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), 2 * ((data[te] - mu) / sd).clip(-5, 5)]
                beta = logits(v, full[tr], steps=22)
                for k, q in zip(KEYS, expit(w @ beta).T, strict=True):
                    res[k][te] = q
            assert all(np.isfinite(q).all() for q in res.values())
            p[split][mode] = res
    return p


def comparisons(more):
    refs = [
        ("gun", "full"),
        ("counts", "full"),
        ("gun", "counts"),
        ("step", "full"),
        ("motion", "full"),
        ("pulse", "motion"),
        ("sector", "pulse"),
        ("sector", "motion"),
        ("track", "sector"),
        ("sector", "wrong"),
        ("sector", "opening"),
        ("after", "motion"),
    ]
    if more:
        refs += [
            ("sector", k)
            for k in (
                "rotate",
                "reverse",
                "world",
                "ally",
                "rewind",
                "fresh",
                "old",
                "after",
                "without",
                "just_aim",
                "just_ally",
            )
        ]
        refs += [
            (k, "motion")
            for k in ("before", "death", "without", "fresh", "old", "world", "wrong", "rotate", "opening", "rewind")
        ]
        refs += [("fresh", "old"), ("track", "reordered"), ("mask", "full"), ("raw_direction", "full")]
    return refs


def summaries(d, t, y, p, age, rows):
    r = t["r"]
    mark = t["tick"] + t["when"]
    first_idx = first(r, mark, np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[first_idx] + t["j"][first_idx])
    scopes = dict(
        all=r >= 0,
        first=fst,
        alive_other=t["changed"],
        unfired=~t["volley"],
        no_friendly_recent=~t["blocked_new"],
        new=t["recent"] & ~t["older"],
        persistent=t["recent"] & t["older"],
        none=~t["gun"],
        turned=t["toward"],
        away=t["away"],
        masked=t["blocked_old"],
        disagrees=t["discrim"],
        t=t["side"] == 0,
        ct=t["side"] == 1,
    )
    for name, m in scopes.items():
        if not m.any():
            continue
        sight = t["line"] - t["when"]
        lag = t["answer"] - t["line"]
        rows.append(
            dict(
                kind="counts",
                age=age,
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                deaths=len(np.unique(10 * r[m] + t["j"][m])),
                **{k: int(a[m].sum()) for k, a in y.items()},
                **{
                    k: int(t[k][m].sum())
                    for k in (
                        "gun",
                        "prior",
                        "older",
                        "recent",
                        "friend",
                        "before",
                        "exact",
                        "after",
                        "wrong_diff",
                        "toward",
                        "blocked_old",
                        "blocked_new",
                    )
                },
                onset=np.median(sight[m & y["line"]]) if (m & y["line"]).any() else np.nan,
                delay=np.median(lag[m & y["ordered"]]) if (m & y["ordered"]).any() else np.nan,
            )
        )
        if name not in ("all", "first") and (age != 16 or m.sum() < 80):
            continue
        ci = bootstrap(d, r[m])
        for s, models in p.items():
            if s != "strict" and (name != "all" and not (name == "first" and age == 16)):
                continue
            refs = comparisons(age == 16)
            if name not in ("all", "first"):
                refs = [("gun", "full"), ("sector", "pulse"), ("sector", "wrong"), ("sector", "opening")]
            elif name == "first" and age != 16:
                refs = [("gun", "full"), ("sector", "pulse"), ("sector", "motion")]
            for tag, ref in refs:
                if tag not in models or ref not in models:
                    continue
                for key in KEYS:
                    if key not in ("line", "ordered", "trade") and not (
                        name == "all"
                        and s == "strict"
                        and (tag, ref)
                        in (("gun", "full"), ("sector", "pulse"), ("sector", "motion"), ("track", "sector"))
                    ):
                        continue
                    if key == "trade" and (tag, ref) not in (
                        ("gun", "full"),
                        ("sector", "pulse"),
                        ("sector", "motion"),
                        ("track", "sector"),
                    ):
                        continue
                    q = models[tag][key][m]
                    label = y[key][m]
                    one = (q - label) ** 2
                    other = (models[ref][key][m] - label) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            target=key,
                            scope=name,
                            age=age,
                            split=s,
                            model=tag,
                            ref=ref,
                            n=m.sum(),
                            score=one.mean(),
                            base=other.mean(),
                            hits=label.sum(),
                            pred=q.mean(),
                            observed=label.mean(),
                            **ci(other - one),
                        )
                    )


def calls(d, t, y, p, age, rows):
    r = t["r"]
    mark = t["tick"] + t["when"]
    for key, cuts, timing in (("line", (0.2, 0.3, 0.4, 0.5), "line"), ("ordered", (0.15, 0.25, 0.35), "answer")):
        for model in ("full", "gun", "pulse", "sector"):
            if age != 16 and model not in ("gun", "full"):
                continue
            q = p[model][key]
            if age == 16:
                for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.70, 1.01)):
                    m = (q >= lo) & (q < hi)
                    if m.any():
                        rows.append(
                            dict(
                                kind="calibration",
                                scope="all",
                                age=age,
                                split="strict",
                                model=model,
                                target=key,
                                cut=lo,
                                n=m.sum(),
                                hits=y[key][m].sum(),
                                pred=q[m].mean(),
                                observed=y[key][m].mean(),
                            )
                        )
            for cut in cuts:
                idx = first(r, mark, q, q >= cut)
                if not len(idx):
                    continue
                hit = idx[y[key][idx]]
                lead = (t[timing][hit] - t["when"][hit]) / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        age=age,
                        split="strict",
                        model=model,
                        target=key,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hit),
                        miss=len(idx) - len(hit),
                        observed=len(hit) / len(idx),
                        pred=q[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        support=y["safe"][hit].sum(),
                        trade_hits=y["trade"][hit].sum(),
                    )
                )
                if not (age == 16 and key == "line" and model == "sector" and cut == 0.3):
                    continue
                for side in (0, 1):
                    ids = idx[(t["side"][idx] == side) & t["gun"][idx] & ~t["volley"][idx]]
                    for name, good in dict(
                        trade=y["trade"] & y["ordered"], reply=y["ordered"] & ~y["trade"], miss=~y["line"]
                    ).items():
                        sub = ids[good[ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(q[sub] - p["pulse"][key][sub])]
                        desc = d.iloc[r[a]]
                        print(
                            "example",
                            name,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            {
                                k: round(float(p[k][key][a]), 4)
                                for k in ("full", "gun", "pulse", "sector", "wrong", "opening")
                            },
                            {
                                k: int(t[k][a])
                                for k in (
                                    "death",
                                    "when",
                                    "line",
                                    "answer",
                                    "foe_loss",
                                    "loss",
                                    "before",
                                    "exact",
                                    "after",
                                    "blocked_new",
                                    "toward",
                                    "away",
                                    "aligned",
                                    "projects",
                                )
                            },
                            "trade",
                            y["trade"][a],
                            "safe",
                            y["safe"][a],
                            "win",
                            y["win"][a],
                            flush=True,
                        )


def turns(d, t, x, rows):
    """Future turning rather than contemporaneous alignment. Every row stays in the risk set."""
    r = t["r"]
    group, panels = folds(d, r)
    change = t["future_yaw"]
    truth = np.c_[change > 5, change < -5].astype(float)
    core = np.c_[x["pulse"], t["path"]]
    variants = dict(
        path=core,
        own=np.c_[core, t["own"]],
        neighbour=np.c_[core, t["neighbour"]],
        stale=np.c_[core, t["stale"]],
        magnitude=np.c_[core, t["own"][:, :2]],
    )
    first_idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    for split, parts in panels.items():
        predictions = {}
        for name, data in variants.items():
            p = np.full(truth.shape, np.nan)
            for a, b in parts:
                tr, te = a[group], b[group]
                mean = data[tr].mean(0)
                sd = data[tr].std(0).clip(0.05)
                v = np.c_[np.ones(tr.sum()), 2 * ((data[tr] - mean) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), 2 * ((data[te] - mean) / sd).clip(-5, 5)]
                beta = logits(v, truth[tr], steps=22)
                p[te] = expit(w @ beta)
            assert np.isfinite(p).all()
            predictions[name] = ((p - truth) ** 2).mean(1)
        for scope, m in dict(
            all=r >= 0,
            first=np.isin(10 * r + t["j"], 10 * r[first_idx] + t["j"][first_idx]),
            emitted=t["gun"],
            unfired=~t["volley"],
        ).items():
            ci = bootstrap(d, r[m])
            for ref in ("path", "neighbour", "stale", "magnitude"):
                delta = predictions[ref][m] - predictions["own"][m]
                rows.append(
                    dict(
                        kind="turn",
                        scope=scope,
                        age=16,
                        target="future_yaw",
                        split=split,
                        model="own",
                        ref=ref,
                        n=m.sum(),
                        score=predictions["own"][m].mean(),
                        base=predictions[ref][m].mean(),
                        hits=truth[m].sum(),
                        **ci(delta),
                    )
                )
    side = t["own"][:, 2]
    for scope, keep in dict(
        all=r >= 0, unfired=~t["volley"], recent=t["recent"], disagreement=side * t["neighbour"][:, 2] < -0.1
    ).items():
        use = (abs(side) > 0.1) & keep
        if not use.any():
            continue
        plus = (abs(change) > 5) & (side * change > 0)
        minus = (abs(change) > 5) & (side * change < 0)
        ci = bootstrap(d, r[use])
        rows.append(
            dict(
                kind="turn_counts",
                scope=scope,
                age=16,
                target="future_yaw",
                model="own",
                n=use.sum(),
                hits=plus[use].sum(),
                miss=minus[use].sum(),
                **ci(plus[use].astype(float) - minus[use]),
            )
        )


def main():
    rows = []
    d, t, y, x = data()
    for age in AGES:
        m = t["delay"] == age
        q, w, v = [subset(obj, m) for obj in (t, x, y)]
        if age == 16:
            turns(d, q, w, rows)
        p = estimate(d, q, w, v, age)
        scores = {k: round(float(((arm["line"] - v["line"]) ** 2).mean()), 6) for k, arm in p["strict"].items()}
        if age == 16:
            assert abs(scores["full"] - 0.107095) <= 1e-6 and abs(scores["gun"] - 0.105323) <= 1e-6
        print("strict line", age, scores, flush=True)
        summaries(d, q, v, p, age, rows)
        calls(d, q, v, p["strict"], age, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "age", "scope", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and split=='strict' and scope=='all' and target=='line' and age==16")[
            ["age", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
