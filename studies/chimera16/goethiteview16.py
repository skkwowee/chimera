"""Goethite. How often is a teammate's sight already late at a gun trade?

Offline development. Braunite's quiet responder, recent friendly shooter
with exactly one estimated rival on screen, wound impact only. Require
impact in Yarrowbay, which checks a live wound source, a surviving
teammate of its recipient and death-log agreement at impact. Skip poses
without both living players present. The responder has no estimated
rival on screen now or 16 ticks earlier.
This is a spectator-selected cohort, never a live prompt. Freeze all
forecasts at impact. Denser future poses are strictly for outcome labels.

Guard requires a first estimated screen of the same rival before the
shooter dies and by one second. Four-tick (62.5 ms) sampling from
Yarrowbay compared to nested 8, 16 and 32 tick strides on the same
cohort. Standard uses the Braunite eye OR chest wall test, smoke to
chest, framed chest with a scope adjustment and no flash. Strong
requires both rays clear of geometry and smoke. Stable requires two
consecutive strong samples by deadline. Weak keeps any geometrically
clear framed ray despite smoke and flash. All require living responder
and target. Before also precedes any casualty. In counts, Early uses
32 ticks. In chronology, Early counts Guard under the respective rule
by tick 64. Weak screens could already be present at impact. Their
first positive after impact does not establish a new transition.
"Enriched" adds irregular samples from other cached wounds in the same
round. Their availability may depend on the outcome, so use only as a
timing sensitivity analysis (called Dense in chronology). No pose
interpolation or demo extraction. No_frame means no sample strictly
between impact and shooter death within the observation window.
Last_frame means sampling the tick immediately before shooter death.
Chronology gains compare before_loss rates to standard four-tick
sampling in each scope. Times there and in response bins are ticks.
First_trades counts trades restricted to first qualifying readings,
including rounds where no subsequent clock is eligible. Repeated
readings may describe the same eventual trade.

Trade_same means the rival gun-kills the shooter and the responder
gun-kills that rival within a further 96 ticks, both by 128 ticks.
Order checks also follow sight through tick 128. Before_loss requires
a positive sample before shooter death. Ambiguous means the death is
in the last-negative to first-positive interval (open left, closed
right), after_loss has a negative sample at or after death before
the first positive. Absent means no positive, including early endings.
A transient between samples can always be missed. The interval concerns
the observed transition only. No claim of true acquisition or awareness.
Delay from first standard sampled sight to first responder shot need
not involve the same rival. Strict_reply requires Guard and a first
shot strictly later within 32 ticks of sight by one second. Survival
requires living to two seconds or earlier round end. In response rows
prior and same place the first shot before or at first observed sight.
Quick, middle, slow, latest denote 1-8, 9-16, 17-32, over 32 ticks after
first sight. Silent means sampled sight without a shot. Straddle counts
shots in the last-negative to first-positive interval.

Friendly forecasts use Pyrolusite controls and projections. Base has
current friendly state, static coverage and public counts. Rays adds
half-second projected shared geometry on the shooter's gaze. Forward
and controls add only one flag for new shared coverage. Sound adds
anonymous step and gun sectors for both players to Rays. Solo adds
responder sound alone. No rival poses enter features. Same grouped
refits and logistic solver as Braunite. Stage estimates Line by one
second then Guard given Line. Stride models use the same inputs and
predict coarser labels, scored on Guard. Report binary Brier gains
(reference minus model) with fixed predictions resampled by series.
Strict holds out both teams, event and map. Teams allows the map.
Maps excludes just map. Raw intervals use 5,000 series draws. Adjusted
refits use 2,000 draws for at least 140 mixed groups. Intervals are
pointwise. Treat secondary comparisons and cutoffs as exploratory.
Paired contrasts use Pyrolusite's mixed shooter-clock groups, including
its movement and equipment regression and series refits. First uses
earliest qualifying clock in a round. Calls take first crossing, highest
score on that clock. Lead in seconds on hits. Examples use 1-based
slots and 64 Hz ticks. No human perception, comms or causality assumed.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from aragonitebank16 import window
from brauniteview16 import anchor
from irokocue16 import logistic
from perception16 import frame
from pyrolusiteview16 import (
    OUT,
    TriangleMesh,
    bootstrap,
    clear,
    clouds,
    eye,
    first,
    folds,
    load,
    logits,
    obscured,
    pairs,
    prepare,
    read,
    regression,
    rtcore_scene,
    select,
)
from scipy.special import expit

FILE = OUT / "goethiteview.csv"


def snapshots(t, z, b, fall, foe):
    """Union exact development poses in the same round. No outcome-based filtering of clocks."""
    r, u, i = t["r"], t["u"], t["i"]
    ix = z["ix"][u]
    np.testing.assert_array_equal(b["tick"][ix], t["tick"])
    with np.load(OUT / "yarrowbaygrid-local.npz") as f:
        g = dict(f)
    np.testing.assert_array_equal(g["off"], np.arange(0, 129, 4))
    np.testing.assert_array_equal(g["r"], b["r"][g["e"]])
    assert np.isin(ix, g["e"]).all()
    # Look up each tick first on the four-tick grid, then in the sparse archive.
    samples = np.arange(1, 129)
    delta = fall[r, foe] - t["tick"]
    assert (delta > 0).all()
    last = np.minimum.reduce([b["remaining"][ix], delta - 1, t["loss"] - 1])
    row, h = np.where(samples <= last[:, None])
    lag = samples[h]
    key = (r[row].astype(np.int64) << 32) + t["tick"][row] + lag
    hit = np.zeros(len(key), bool)
    data = []
    for source, at in ((g, g["e"]), (b, np.arange(len(b["r"])))):
        k0 = (b["r"][at].astype(np.int64) << 32) + b["tick"][at]
        keys = (k0[:, None] + source["off"]).ravel()
        order = np.argsort(keys, kind="stable")
        candidate = np.flatnonzero(~hit)
        which = order[np.searchsorted(keys[order], key[candidate]).clip(max=len(order) - 1)]
        match = keys[which] == key[candidate]
        obs = candidate[match]
        hit[obs] = True
        a, j = np.divmod(which[match], len(source["off"]))
        data.append((obs, source["x"][a, j]))
    assert hit[lag % 4 == 0].all()
    slot = np.concatenate([p for p, _ in data])
    pos = np.concatenate([p for _, p in data])
    row = row[slot]
    lag = lag[slot]
    viewer = i[row]
    target = foe[row]
    index = np.arange(len(row))
    alive = (pos[index, viewer, 5] > 0) & (pos[index, target, 5] > 0)
    print("poses", len(row), "regular", (lag % 4 == 0).sum(), "missing live", int((~alive).sum()), flush=True)
    if not alive.all():
        print("excluded missing live", lag[~alive], flush=True)
        return row[alive], lag[alive], pos[alive]
    return row, lag, pos


def sight(d, t, z, ds, foe):
    _, _, b, _, fall = ds
    row, lag, pos = snapshots(t, z, b, fall, foe)
    r, u = t["r"], t["u"]
    viewer = t["i"][row]
    target = foe[row]
    framed = np.empty(len(row), bool)
    for start in range(0, len(row), 4000):
        ix = slice(start, start + 4000)
        q = pos[ix]
        framed[ix] = frame(q, q[:, :, 10] > 0)[1][np.arange(len(q)), viewer[ix], target[ix]]
    idx = np.flatnonzero(framed)
    p = pos[idx, viewer[idx]]
    q = pos[idx, target[idx]]
    f = d.iloc[r[row[idx]]].reset_index(drop=True)
    f["seconds"] = z["sec"][u[row[idx]]] + lag[idx] / 64
    cloud = clouds(f)
    flags = np.zeros((3, len(row)), bool)
    for name, ids in f.groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        start = eye(p[ids])
        head = eye(q[ids])
        chest = q[ids, :3].copy()
        chest[:, 2] += 45 - 14 * q[ids, 11]
        a = clear(scene, start, head)
        b = clear(scene, start, chest)
        ok = ~obscured(cloud, ids, start, chest) & (p[ids, 14] <= 0)
        flags[0, idx[ids]] = (a | b) & ok
        flags[1, idx[ids]] = a & b & ok & ~obscured(cloud, ids, start, head)
        flags[2, idx[ids]] = a | b
        del mesh, scene, tri
    masks = np.zeros((4, len(r), 129), bool)
    masks[:3, row, lag] = flags
    masks[3, row, lag] = True
    return masks


def outcomes(d, t, y, z, ds, foe):
    seen, strong, weak, avail = sight(d, t, z, ds, foe)
    _, _, _, raw, fall = ds
    r, tick, i, j = t["r"], t["tick"], t["i"], t["j"]
    n = len(r)
    remaining = fall[r] - tick[:, None]
    death = np.where(remaining > 0, remaining, 10**7).min(1)
    loss = t["peer_loss"]
    action = t["action"]
    ticks = np.arange(129)
    cutoff = np.minimum(65, loss)

    def first_lag(v, stride=4):
        return np.where(v & (ticks % stride == 0), ticks, 999).min(1)

    contact = first_lag(seen)
    guard = contact < cutoff
    new = contact <= 64
    stable = strong & np.roll(strong, 4, axis=1)
    stable[:, :4] = False
    augmented = first_lag(seen, 1)
    k, e = window(raw, r, tick - 16, 144)
    _, event, src, dst, gun, kind, hp = e.T
    elapsed = event - tick[k]
    hit = (gun == 1) & (kind == 0) & (hp > 0)

    def mark(ok):
        return np.bincount(k[ok], minlength=n) > 0

    source = ((src == j[k]) & (dst == foe[k])) | ((src == foe[k]) & (dst == j[k]))
    t["confirmed"] = mark(source & hit & (elapsed <= 0))
    killed = mark((kind == 1) & (gun == 1) & (src == foe[k]) & (dst == j[k]) & (elapsed > 0))
    paid = mark((kind == 1) & (gun == 1) & (src == i[k]) & (dst == foe[k]) & (elapsed > 0))
    damage = mark(hit & (src == i[k]) & (dst == foe[k]) & (elapsed > 0))
    trade = y["trade"] & killed
    assert not (trade & ~paid).any()
    np.testing.assert_array_equal(t["revenge"][trade], remaining[np.arange(n), foe][trade])
    reply = guard & (action > contact) & (action <= contact + 32) & y["fire"]
    t.update(
        line=contact,
        opponent=foe,
        first_death=death,
        augmented=augmented,
        strong=first_lag(strong),
        foe_loss=remaining[np.arange(n), foe],
        gap=action - contact,
    )
    y.update(
        line=new,
        guard=guard,
        before=guard & (contact < death),
        early=guard & (contact <= 32),
        strong=t["strong"] < cutoff,
        stable=first_lag(stable) < cutoff,
        weak=first_lag(weak) < cutoff,
        enriched=augmented < cutoff,
        damage_same=damage,
        trade_same=trade,
        strict_reply=reply,
        return_safe=reply & y["survive"],
        win=d.win.to_numpy()[r] != t["side"],
        trade_alive=trade & y["survive"],
        target_kill=killed,
    )
    for stride in (8, 16, 32):
        y["stride" + str(stride)] = first_lag(seen, stride) < cutoff
    assert not (
        (y["stable"] & ~y["strong"]) | (y["strong"] & ~guard) | (guard & ~y["weak"]) | (guard & ~y["enriched"])
    ).any()
    clocks = {}
    for name, v, stride in (
        ("standard", seen, 4),
        ("dense", seen, 1),
        ("stride8", seen, 8),
        ("stride16", seen, 16),
        ("stride32", seen, 32),
        ("strong", strong, 4),
        ("stable", stable, 4),
        ("weak", weak, 4),
    ):
        at = first_lag(v, stride)
        mask = avail & (ticks % stride == 0)
        prior = np.where(mask & (ticks < at[:, None]), ticks, 0).max(1)
        observed = at <= 128
        assert not ((at >= t["foe_loss"]) & observed).any()
        clocks[name] = dict(
            at=at,
            prior=prior,
            observed=observed,
            no_frame=~(mask & (ticks < loss[:, None])).any(1),
            last_frame=(mask & (ticks == loss[:, None] - 1)).any(1),
            before_loss=observed & (at < loss),
            ambiguous=observed & (prior < loss) & (at >= loss),
            after_loss=observed & (prior >= loss),
            absent=~observed,
            early=(at < cutoff),
        )
    print("outcomes", n, len(np.unique(r)), {k: int(a.sum()) for k, a in y.items()}, flush=True)
    return clocks


def dataset():
    d, t, y, x, c, v = prepare()
    z = read()
    valid, foe = anchor(t, z)
    keep = valid & (t["age"] == 0)
    with np.load(OUT / "yarrowbaygrid-local.npz") as cache:
        covered = np.isin(z["ix"][t["u"]], cache["e"])
    print("eligible", keep.sum(), "outside Yarrowbay", (keep & ~covered).sum(), flush=True)
    keep &= covered
    foe = foe[keep[valid]]
    t, y, x, v = ({k: a[keep] for k, a in obj.items()} for obj in (t, y, x, v))
    c = c[keep]
    clocks = outcomes(d, t, y, z, load(), foe)
    audio = x.pop("audio")[:, -24:]
    assert not audio[:, :2].any() and (audio[:, 12] > 0).all()
    mine, peer = audio[:, 2:12], audio[:, 14:]
    x["sound"] = np.c_[x["rays"], mine, peer]
    x["solo"] = np.c_[x["rays"], mine]
    return d, t, y, x, c, v, clocks


KEYS = ("guard", "line", "strong", "stable", "strict_reply", "trade_same", "damage_same", "return_safe", "win")
STRIDES = ("stride8", "stride16", "stride32")


def estimate(d, t, y, x):
    group, splits = folds(d, t["r"])
    p = {s: {} for s in splits}
    for mode, data in x.items():
        primary = mode in ("base", "rays", "sound")
        keys = KEYS if primary else ("guard", "line", "strong", "stable", "strict_reply")
        if mode == "rays":
            keys = keys + STRIDES
        full = np.column_stack([y[k] for k in keys]).astype(float)
        for split, parts in splits.items():
            if split != "strict" and not primary:
                continue
            res = {k: np.full(len(group), np.nan) for k in keys}
            if mode == "rays":
                res["stage"] = np.full(len(group), np.nan)
            for a, b in parts:
                tr = a[group]
                te = b[group]
                assert not (tr & te).any()
                lhs = data[tr]
                mu = lhs.mean(0)
                sd = lhs.std(0).clip(0.05)
                v = np.c_[np.ones(len(lhs)), ((lhs - mu) / sd).clip(-5, 5)]
                w = np.c_[np.ones(te.sum()), ((data[te] - mu) / sd).clip(-5, 5)]
                beta = logits(v, full[tr], steps=22)
                for k, q in zip(keys, expit(w @ beta).T, strict=True):
                    res[k][te] = q
                if mode == "rays":
                    keep = y["line"][tr]
                    coef = logistic(v[keep], y["guard"][tr][keep], penalty=150)
                    res["stage"][te] = res["line"][te] * expit(w @ coef)
            assert all(np.isfinite(q).all() for q in res.values())
            p[split][mode] = res
            print(mode, split, round(float(((res["guard"] - y["guard"]) ** 2).mean()), 7), flush=True)
    return p


def paired(d, t, y, controls, v, rows):
    cand = pairs(t)
    keys = (
        "guard",
        "stride8",
        "stride16",
        "stride32",
        "strong",
        "stable",
        "weak",
        "enriched",
        "strict_reply",
        "return_safe",
        "trade_same",
        "damage_same",
    )
    truth = np.column_stack([y[k] for k in keys]).astype(float)
    for key, flag in v.items():
        scopes = ("all", "first", "moving", "ct", "t") if key == "forward" else ("all",)
        for name in scopes:
            a, b, avg, r = select(t, cand, flag, name)
            high = avg(truth[a])
            low = avg(truth[b])
            n = len(r)
            ci = bootstrap(d, r)
            diff = high - low
            meta = dict(scope=name, n=n, pairs=len(a), exposure=key)
            for q, k in enumerate(keys):
                rows.append(
                    dict(
                        kind="paired",
                        target=k,
                        model="raw",
                        score=high[:, q].mean(),
                        base=low[:, q].mean(),
                        **meta,
                        **ci(diff[:, q]),
                    )
                )
            if n >= 140:
                gain, lo, hi = regression(d, r, avg(controls[a] - controls[b]), diff)
                for q, k in enumerate(keys):
                    rows.append(
                        dict(
                            kind="paired",
                            target=k,
                            model="adjusted",
                            gain=gain[q],
                            low=lo[q],
                            high=hi[q],
                            **meta,
                            series=d.series.iloc[r].nunique(),
                        )
                    )


def summaries(d, t, y, pred, rows):
    r = t["r"]
    index = first(r, t["tick"], np.zeros(len(r)), r >= 0)
    first_clock = np.isin(t["u"], t["u"][index])
    groups = dict(
        all=r >= 0,
        first=first_clock,
        confirmed=t["confirmed"],
        step=t["step"],
        gun=t["gun"],
        quiet=~(t["step"] | t["gun"]),
        ct=t["side"] == 1,
        t=t["side"] == 0,
        enter=t["enter"],
    )
    for name, m in groups.items():
        rows.append(
            dict(
                kind="counts",
                scope=name,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                **{k: v[m].sum() for k, v in y.items()},
            )
        )
        ci = bootstrap(d, r[m])
        for s, p in pred.items():
            if s != "strict" and name not in ("all", "first"):
                continue
            for key in KEYS:
                if name not in ("all", "first") and key not in ("guard", "strict_reply"):
                    continue
                label = y[key][m]
                models = {k: q[key] for k, q in p.items() if key in q}
                refs = [("rays", "base"), ("sound", "rays")]
                if key == "guard":
                    for k in ("stage", *STRIDES):
                        models[k] = p["rays"][k]
                        refs.append((k, "rays"))
                if s == "strict" and key in ("guard", "strong", "stable", "strict_reply"):
                    refs += [("forward", k) for k in ("base", "back", "earlier", "borrow_move", "prior", "borrow")]
                    refs += [("rays", "forward"), ("sound", "solo")]
                for tag, ref in refs:
                    f = models[tag][m]
                    one = (f - label) ** 2
                    other = (models[ref][m] - label) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            target=key,
                            scope=name,
                            split=s,
                            model=tag,
                            ref=ref,
                            n=len(label),
                            score=one.mean(),
                            base=other.mean(),
                            hits=label.sum(),
                            pred=f.mean(),
                            observed=label.mean(),
                            **ci(other - one),
                        )
                    )
    return first_clock


def chronology(d, t, y, clocks, first_clock, rows):
    r = t["r"]
    trade = y["trade_same"]
    baseline = clocks["standard"]
    order = ("before_loss", "ambiguous", "after_loss", "absent")
    measures = (*order, "no_frame", "last_frame", "early")
    for scope, m in dict(
        trades=trade,
        first_trades=trade & first_clock,
        survived=y["trade_alive"],
        killer=y["target_kill"],
        all=r >= 0,
        first=first_clock,
    ).items():
        ci = bootstrap(d, r[m])
        for name, stats in clocks.items():
            assert (sum(stats[k].astype(int) for k in order) == 1).all()
            diff = stats["before_loss"].astype(int) - baseline["before_loss"]
            seen = m & stats["observed"]
            lag = stats["at"][seen] - t["peer_loss"][seen]
            meta = dict(
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                kind="chronology",
                scope=scope,
                model=name,
                **{k: stats[k][m].sum() for k in measures},
                first_seen=np.median(stats["at"][seen]),
                bracket=np.median(stats["at"][seen] - stats["prior"][seen]),
                **ci(diff[m]),
            )
            if scope in ("trades", "first_trades", "survived", "killer"):
                gap = t["action"][seen] - stats["at"][seen]
                meta.update(
                    relative=np.median(lag),
                    after_shot=(gap < 0).sum(),
                    tie_shot=(gap == 0).sum(),
                    before_shot=((gap > 0) & (t["action"][seen] <= 128)).sum(),
                    near_loss=(abs(lag) <= 4).sum(),
                    median_gap=np.median(gap[t["action"][seen] <= 128]),
                )
            rows.append(meta)
    masks = dict(
        guard=y["guard"],
        trade=trade,
        missed_trade=trade & ~y["guard"],
        line=y["line"],
        stable=y["stable"],
        enter=y["guard"] & t["enter"],
        absent=trade & baseline["absent"],
        before=trade & baseline["before_loss"],
        ambiguous=trade & baseline["ambiguous"],
        after=trade & baseline["after_loss"],
    )
    for scope, m in masks.items():
        if not m.any():
            continue
        seen = m & baseline["observed"]
        gap = t["gap"]
        both = seen & (t["action"] <= 128)
        crossed = both & (t["action"] > baseline["prior"]) & (gap <= 0)
        bins = dict(
            prior=both & (gap < 0),
            same=both & (gap == 0),
            quick=both & (gap >= 1) & (gap <= 8),
            middle=both & (gap >= 9) & (gap <= 16),
            slow=both & (gap >= 17) & (gap <= 32),
            latest=both & (gap > 32),
            silent=seen & (t["action"] > 128),
            absent=m & ~seen,
        )
        assert sum(a.sum() for a in bins.values()) == m.sum()
        rows.append(
            dict(
                kind="response",
                scope=scope,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                **{k: a.sum() for k, a in bins.items()},
                straddle=crossed.sum(),
                median_gap=np.median(gap[both]) if both.any() else np.nan,
                **{
                    k: y[k][m].sum()
                    for k in ("trade_same", "damage_same", "win", "return_safe", "survive", "strict_reply")
                },
            )
        )


def alerts(d, t, y, p, clocks, rows):
    r = t["r"]
    for key, cutoffs in (
        ("guard", (0.10, 0.15, 0.2, 0.3)),
        ("strict_reply", (0.05, 0.1, 0.15)),
        ("trade_same", (0.05, 0.1)),
    ):
        for name in ("rays", "sound"):
            pred = p[name][key]
            for lo, hi in pairwise((0, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, 1.01)):
                m = (pred >= lo) & (pred < hi)
                if m.any():
                    rows.append(
                        dict(
                            kind="calibration",
                            scope="all",
                            split="strict",
                            model=name,
                            target=key,
                            cut=lo,
                            n=m.sum(),
                            hits=y[key][m].sum(),
                            pred=pred[m].mean(),
                            observed=y[key][m].mean(),
                        )
                    )
            for cut in cutoffs:
                idx = first(r, t["tick"], pred, pred >= cut)
                if not len(idx):
                    continue
                hits = idx[y[key][idx]]
                what = dict(guard="line", strict_reply="action", trade_same="revenge")[key]
                lead = t[what][hits] / 64
                rows.append(
                    dict(
                        kind="call",
                        scope="all",
                        split="strict",
                        model=name,
                        target=key,
                        cut=cut,
                        n=len(idx),
                        rounds=len(np.unique(r)),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        observed=len(hits) / len(idx),
                        pred=pred[idx].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        half=(lead >= 0.5).sum(),
                        steady=y["stable"][hits].sum(),
                        support=y["return_safe"][hits].sum(),
                        hit_same=y["damage_same"][hits].sum(),
                        trade_hits=y["trade_same"][hits].sum(),
                        too_late=(y["line"][idx] & ~y["guard"][idx]).sum(),
                    )
                )
                if (key, name, cut) != ("guard", "rays", 0.15):
                    continue
                for side in (0, 1):
                    ids = idx[t["side"][idx] == side]
                    for label, good in dict(
                        trade=y["trade_same"] & y["guard"],
                        help=y["return_safe"] & y["damage_same"],
                        late=clocks["standard"]["after_loss"],
                        miss=~y["line"],
                        flip=y["guard"] & ~y["stride8"],
                    ).items():
                        sub = ids[good[ids] & t["enter"][ids]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(pred[sub])]
                        desc = d.iloc[t["r"][a]]
                        print(
                            "example",
                            label,
                            desc.pair,
                            desc["map"],
                            desc["round"],
                            t["tick"][a],
                            "CT" if side else "T",
                            "ally,responder",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "spectator target",
                            t["opponent"][a] % 5 + 1,
                            "p",
                            round(float(pred[a]), 4),
                            {
                                k: int(t[k][a])
                                for k in (
                                    "recent",
                                    "line",
                                    "augmented",
                                    "strong",
                                    "peer_loss",
                                    "action",
                                    "foe_loss",
                                    "loss",
                                    "step",
                                    "gun",
                                    "confirmed",
                                )
                            },
                            "trade",
                            y["trade_same"][a],
                            "safe",
                            y["return_safe"][a],
                            flush=True,
                        )


def main():
    d, t, y, x, c, v, clocks = dataset()
    rows = []
    paired(d, t, y, c, v, rows)
    p = estimate(d, t, y, x)
    first_clock = summaries(d, t, y, p, rows)
    chronology(d, t, y, clocks, first_clock, rows)
    alerts(d, t, y, p["strict"], clocks, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "exposure", "model", "target", "split", "ref", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='brier' and split=='strict' and scope=='all' and target=='guard'")[
            ["target", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        f.query("kind=='chronology' and scope=='trades'")[
            ["model", "n", "early", "before_loss", "ambiguous", "after_loss", "absent", "no_frame", "median_gap"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
