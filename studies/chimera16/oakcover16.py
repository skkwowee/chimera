"""Forecast whether a distant CT gets back before the front defender dies.

Use northcover16's development injury cohort, both teams alive and
preplant at the +64 tick forecast. The focus is the nearer site by route
from the impact-time C4 carrier. Anchor is the live CT nearest to that
site at forecast within 950 route units. Helpers are live distant CTs
originally >=900 world units from both players involved in the injury,
outside 650 route units at forecast, excluding the anchor. No requirement
of a future fight. Assign the nearest-to-site candidate without labels.

Check entry within 650 at injury +128,192,256,320 ticks. A same-sample
anchor death takes priority. No after-end pose counts. Thus arrive
requires sampled entry before anchor death or round end. Loss means the
anchor died before sampled relief. Ties and deaths between replay samples
can hide earlier entry. A trade requires an opposing gun death of the
anchor after the forecast and a live candidate killing that attacker
strictly later within 128 ticks and by +320. Hold requires arrival plus
anchor survival through +320 or round end. Neither metric implies rescue.
Short rounds without an event remain negatives. Outcomes may overlap.
Named requires the selected helper to be among first arrivals. Join
requires the named helper within 650 of site, anchor within 950, both
alive and within 500 straight-line units of each other at a sample.
Stay requires helper inside and both alive on the +320 sample. Transient
counts named arrivals before anchor death without that helper inside
at +320, including deaths and early endings. Assist is gun damage by the
named player before anchor death and common means damaging an enemy who
deals or takes gun damage against that anchor during ticks +65..320.
These are episode summaries, not game-engine assists. Late means first
sampled entry +192 or later. Alert columns are counts on all calls.

State includes poses, proximity, pressure, facing, health, C4, recent
attack and step events. Anchor and alone add motion of the front and
the rotating player respectively. Separate uses both. Joint adds their
relative motion, timing of stopping and pursuit, and coordination with
fire. Lag substitutes prior movement of helper and pair, retaining
updated anchor motion. Swap replaces helper movement with that of a
cyclic eligible ally. Wrong_anchor swaps the anchor motion. Cue links
the opposing injury participant's -31..0 shooting and footstep messages
to closing movements at range <=1800 behind static geometry or smoke.
Oldcue changes only shooting timing to -63..-32. All visibility and
audibility proxies are estimates. Player perception is unknown.

Use development only, exclude both teams, tournament and map. Equal
series then rounds then episodes, paired bootstrap of fixed predictions.
First per round and first threshold crossings break ties in archive order.
Overlapping injuries can observe one fight. Spectator proxies only.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from gapfresh16 import rotate
from grovegrid16 import routes
from havenbomb16 import logistic
from history16 import OUT, development
from leanwarn16 import first
from northcover16 import load, setup
from order16 import weights
from refugegrid16 import read as raw

CACHE = OUT / "oakcover-local.npz"
OFF = np.array([128, 192, 256, 320])


def sample(d, z, w, g, use):
    r = z["r"]
    u = np.arange(len(r))
    x = w["x"]
    route = g["dist"][:, 4]
    live = x[:, 4, :, 5] > 0
    ct = live & (np.arange(10) >= 5)
    anchor = np.where(ct, route, np.inf).argmin(1)
    helpmask = g["remote"] & ct & (np.arange(10) != anchor[:, None])
    keep = use & (route[u, anchor] <= 950) & helpmask.any(1)
    nearest = np.where(helpmask, route, np.inf).argmin(1)
    if CACHE.exists():
        with np.load(CACHE) as f:
            for k in ("r", "tick", "i", "j"):
                np.testing.assert_array_equal(f[k], z[k])
            np.testing.assert_array_equal(f["focus"], g["focus"])
            nextpos = f["nextpos"]
    else:
        ref = raw()

        def idx(v):
            return pd.MultiIndex.from_arrays([v[k] for k in ("r", "tick", "i", "j")])

        ids = idx(ref).get_indexer(idx(z))
        assert (ids >= 0).all()
        col = np.searchsorted(ref["off"], OFF)
        np.testing.assert_array_equal(ref["off"][col], OFF)
        pose = ref["x"][ids[:, None], col[None, :]]
        np.testing.assert_array_equal(pose[:, -1], x[:, 5])
        path = routes(d, r, pose)[u, :, :, g["focus"]]
        nextpos = np.where((pose[:, :, :, 5] > 0) & (OFF[None, :, None] <= z["remaining"][:, None, None]), path, np.inf)
        np.savez_compressed(CACHE, **{k: z[k] for k in ("r", "tick", "i", "j")}, focus=g["focus"], nextpos=nextpos)
    times = np.where((nextpos <= 650) & helpmask[:, None], OFF[None, :, None], 999).min(1)
    entry = times.min(1)
    death = z["died"][u, anchor]
    assert np.all(death[keep] > 64)
    killer = z["killer"][u, anchor]
    taker = z["killer"][u, killer]
    reply = z["died"][u, killer]
    trade = (
        (death <= 320)
        & (killer >= 0)
        & (taker >= 0)
        & helpmask[u, taker]
        & (reply > death)
        & (reply <= death + 128)
        & (reply <= 320)
        & (z["died"][u, taker] > reply)
    )
    arrive = entry < death
    loss = (death <= 320) & (death <= entry)
    hold = arrive & (death > 320)
    late = arrive & (entry >= 192)
    named = arrive & (times[u, nearest] == entry)
    y = dict(
        arrive=arrive,
        loss=loss,
        hold=hold,
        death=death <= 320,
        trade=trade,
        late=late,
        named=named,
        T_win=d.win.to_numpy(float)[r],
    )
    return keep, y, dict(anchor=anchor, helper=helpmask, nearest=nearest, entry=entry, times=times, death=death)


def proximity(z, w, g, h):
    """Check physical convergence on the four samples, plus damage labels."""
    ref = raw()

    def idx(v):
        return pd.MultiIndex.from_arrays([v[k] for k in ("r", "tick", "i", "j")])

    ids = idx(ref).get_indexer(idx(z))
    assert (ids >= 0).all()
    offsets = np.searchsorted(ref["off"], OFF)
    pose = ref["x"][ids[:, None], offsets[None, :]]
    u = np.arange(len(ids))
    a = h["anchor"]
    b = h["nearest"]
    with np.load(CACHE) as f:
        path = f["nextpos"]
    # Require both to be alive in a sampled frame and close to target on the map.
    distance = np.linalg.norm(pose[u, :, a, :3] - pose[u, :, b, :3], axis=2)
    local = h["helper"][u, b, None] & (path[u, :, a] <= 950) & (path[u, :, b] <= 650) & (distance <= 500)
    onset = np.where(local, OFF, 999).min(1)
    assert np.all(onset >= h["entry"])
    # Ever versus last sample. Persist requires the same named helper.
    named_path = path[u, :, b]
    stay = (named_path[:, -1] <= 650) & (h["death"] > 320) & (h["entry"] < 999)
    passby = (h["times"][u, b] < h["death"]) & (named_path[:, -1] > 650)
    # On-time contact participation includes any positive gun damage by
    # the named helper, not necessarily against the anchoring CT's attacker.
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    lead = np.full(len(a), 999)
    mutual = np.zeros(len(a), bool)
    for m, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, stamp, i, j, gun, kind, dmg = log[lo:hi].T
        delay = stamp - t
        hit = (
            (delay > 64)
            & (delay <= 320)
            & (dmg > 0)
            & (kind == 0)
            & (gun == 1)
            & (i >= 0)
            & (j >= 0)
            & (i // 5 != j // 5)
        )
        take = hit & (i == b[m])
        if take.any():
            lead[m] = delay[take].min()
            contest = np.unique(np.r_[j[hit & (i == a[m])], i[hit & (j == a[m])]])
            mutual[m] = np.isin(j[take], contest).any()
    return (
        dict(join=onset < 999, stay=stay, transient=passby, assist=(lead < 999) & (lead < h["death"]), common=mutual),
        onset,
        named_path,
    )


def geometry(z, w, g, h, keep):
    n = len(keep)
    u = np.arange(n)
    pos = w["x"]
    live = pos[:, 4, :, 5] > 0
    here = pos[:, 4]
    anchor = h["anchor"]
    nearest = h["nearest"]
    helpers = h["helper"]
    other = rotate(helpers)[u, nearest]
    swap = rotate(live & (np.arange(10) >= 5))[u, anchor]
    risk = g["dist"]
    alt = w["dist"][u, :, :, 1 - g["focus"]]
    carry = w["inv"][:, :, 0]
    arg = carry.argmax(1)
    prox = live * np.exp(-risk[:, 4] / 700)
    visible = degrees(here)
    with np.load(OUT / "grovegrid-local.npz") as f:
        activity = f["times"] <= 64
    with np.load(OUT / "grovebomb-local.npz") as f:
        center = f["center"][u, g["focus"]]
    foe = np.where(z["i"] < 5, z["i"], z["j"])

    def norm(y):
        return np.linalg.norm(y, axis=-1)

    def gap(a, b, t):
        return norm(pos[u, t, a, :3] - pos[u, t, b, :3])

    def turn(i, t, tgt):
        q = tgt[:, :2] - pos[u, t, i, :2]
        return np.cos(np.arctan2(q[:, 1], q[:, 0]) - np.deg2rad(pos[u, t, i, 3]))

    time = (z["tick"] - z["start"] + 64) / 64
    static = [
        time,
        np.exp((time.clip(max=115) - 115) / 15),
        helpers.sum(1),
        z["dmg"] / 100,
        z["i"] < 5,
        live[u, z["j"]],
        live[u, z["i"]],
        carry.any(1),
        w["inv"][:, :, 1].any(1),
        (carry * prox).sum(1),
        (carry * w["inv"][:, :, 2]).any(1),
        gap(anchor, nearest, 4) / 1000,
        gap(anchor, arg, 4) * carry.any(1) / 1000,
    ]
    for sl in (slice(0, 5), slice(5, 10)):
        m = live[:, sl]
        static.extend(
            [
                m.sum(1),
                (m * here[:, sl, 5]).sum(1) / 100,
                (m * here[:, sl, 7]).sum(1) / 5000,
                prox[:, sl].sum(1),
                prox[:, sl].max(1),
                activity[:, sl, 1].sum(1),
                activity[:, sl, 2].sum(1),
            ]
        )
    for i in (anchor, nearest):
        dist = risk[u, 4, i]
        tmp = norm(here[:, :, :3] - here[u, i, None, :3])
        enemy = np.exp(-tmp[:, :5] / 650) * live[:, :5]
        peer = np.exp(-tmp[:, 5:] / 650) * live[:, 5:] * (np.arange(5, 10) != i[:, None])
        facing = turn(i, 4, center)
        static.extend(
            [
                dist / 1800,
                np.exp(-dist / 700),
                np.exp(-dist / 300),
                facing,
                facing * np.exp(-dist / 700),
                alt[u, 4, i] / 1800,
                here[u, i, 5] / 100,
                here[u, i, 7] / 5000,
                here[u, i, 8].clip(0, 30) / 30,
                here[u, i, 9],
                peer.max(1),
                enemy.max(1),
                enemy.sum(1),
                (np.exp(-visible[u, i, :5] / 15) * enemy).max(1),
                (np.exp(-visible[u, :5, i] / 15) * enemy).max(1),
                activity[u, i, 0],
                activity[u, i, 1],
                activity[u, i, 2],
                activity[u, i, 3],
            ]
        )
    base = np.column_stack(static)
    fixed = pos[u, 2, anchor, :3]

    def action(i, s):
        e = s + 2
        advance = (risk[u, s, i] - risk[u, e, i]).clip(-250, 250) / 250
        recent = (risk[u, s + 1, i] - risk[u, e, i]).clip(-125, 125) / 125
        moving = norm(pos[u, e, i, :2] - pos[u, s, i, :2]).clip(0, 250) / 250
        speed = norm(pos[u, e, i, :2] - pos[u, s + 1, i, :2]).clip(0, 125) / 125
        before = norm(pos[u, s + 1, i, :2] - pos[u, s, i, :2]).clip(0, 125) / 125
        facing = turn(i, e, center) - turn(i, s, center)
        toward = (norm(pos[u, s, i, :3] - fixed) - norm(pos[u, e, i, :3] - fixed)).clip(-250, 250) / 250
        return np.column_stack([advance, recent, moving, speed, before - speed, facing, toward]), speed

    def pair(i, j, s):
        A, sa = action(i, s)
        B, sb = action(j, s)
        weight = np.exp(-(risk[u, 4, nearest] - 650).clip(0) / 500)
        own = np.c_[A, A[:, 2] * base[:, 0] / 100]
        relay = np.c_[B, B[:, 0] * weight, B[:, 1] * weight, (risk[u, 4, nearest] / 500 - 1.6 - B[:, 1]).clip(-1, 2)]
        closure = (gap(i, j, s) - gap(i, j, s + 2)).clip(-420, 420) / 420
        toward = turn(j, s + 2, pos[u, s, i, :3]) - turn(j, s, pos[u, s, i, :3])
        together = np.c_[
            closure,
            closure * weight,
            toward,
            sa * sb,
            (1 - sa) * sb,
            A[:, 0] * B[:, 0],
            B[:, 1] * A[:, 4],
            B[:, 6] * (1 - sa),
            (A[:, 2] - B[:, 2]) ** 2,
            B[:, 0] * activity[u, anchor, 2],
        ]
        return own, relay, together

    a, b, rel = pair(anchor, nearest, 2)
    _, oldb, oldrel = pair(anchor, nearest, 0)
    _, wrongb, wrongrel = pair(anchor, other, 2)
    falsea, _, falserel = pair(swap, nearest, 2)
    prefix = np.c_[base, a]
    comp = np.c_[prefix, b]
    joint = np.c_[comp, rel]
    # Sound proxies use only events at/before impact and a fixed range.
    blocked = ~(z["wall"][u, 1, nearest, foe] & ~z["screen"][u, 1, nearest, foe])
    close = gap(nearest, foe, 2) <= 1800
    fire = z["emit"][u, 1, foe, 0] > 0
    step = z["emit"][u, 1, foe, 1] > 0
    oldfire = z["emit"][u, 0, foe, 0] > 0
    available = np.load(OUT / "demosound-local.npz")["available"][z["r"]]
    heard = available & blocked & close

    def cues(key):
        return np.column_stack(
            [
                v
                for m in (key & heard, step & heard & ~key)
                for v in (m, m * (b[:, 0] - oldb[:, 0]), m * (b[:, 1] - oldb[:, 1]), m * a[:, 4])
            ]
        )

    X = dict(
        state=base,
        anchor=prefix,
        alone=np.c_[base, b],
        separate=comp,
        joint=joint,
        lag=np.c_[prefix, oldb, oldrel],
        swap=np.c_[prefix, wrongb, wrongrel],
        wrong_anchor=np.c_[base, falsea, b, falserel],
        cue=np.c_[joint, cues(fire)],
        oldcue=np.c_[joint, cues(oldfire)],
    )
    groups = dict(
        multiple=nearest != other,
        blocked_fire=heard & fire,
        blocked_step=heard & step & ~fire,
        blocked_quiet=heard & ~fire & ~step,
        stopped=(a[:, 4] > 0.35) & (a[:, 3] < 0.30),
        static=oldb[:, 2] < 0.20,
        closer=b[:, 0] > 0.45,
        no_return=~activity[u, nearest, 2],
    )
    return X, groups


def fit(d, z, X, y, use):
    targets = np.column_stack(list(y.values())).astype(float)
    p = {k: np.full_like(targets, np.nan) for k in X}
    with np.load(OUT / "estuarybank-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        folds = f["strict_train"], f["strict_test"]
    frame = d.iloc[z["r"]]
    teams = frame.pair.str.split("|", regex=False)
    for n, (tr, te) in enumerate(zip(*folds, strict=True)):
        tr = tr & use
        te = te & use
        if not te.any():
            continue
        for field in ("map", "event"):
            assert set(frame[field][tr]).isdisjoint(frame[field][te])
        assert set(teams[tr].explode()).isdisjoint(teams[te].explode())
        for k, x in X.items():
            p[k][te] = logistic(x[tr], targets[tr], x[te])
        if n % 20 == 0:
            print("fold", n, flush=True)
    assert all(np.isfinite(v[use]).all() for v in p.values())
    return {k: dict(zip(y, a.T, strict=True)) for k, a in p.items()}


def report(d, z, g, h, keep, y, p, groups):
    rows = []
    r, t = z["r"], z["tick"]
    subsets = {
        "all": np.flatnonzero(keep),
        "first": first(keep, r, t),
        **{k: np.flatnonzero(keep & v) for k, v in groups.items()},
    }
    for name, ids in subsets.items():
        if len(ids) < 100:
            continue
        f = d.iloc[r[ids]].reset_index(drop=True)
        w = weights(f)
        for label, truth in y.items():
            if name not in ("all", "first") and label not in ("arrive", "death", "T_win"):
                continue
            pairs = [("anchor", "joint"), ("lag", "joint"), ("swap", "joint")]
            if name in ("all", "first"):
                pairs.extend(
                    [
                        ("state", "joint"),
                        ("wrong_anchor", "joint"),
                        ("alone", "joint"),
                        ("separate", "joint"),
                        ("joint", "cue"),
                        ("oldcue", "cue"),
                    ]
                )
            for ref, k in pairs:
                if name not in ("first", "all", "multiple") and label != "arrive":
                    continue
                obs = truth[ids]
                prob = p[k][label][ids]
                a = (p[ref][label][ids] - obs) ** 2
                b = (prob - obs) ** 2
                ci = compare(f, a - b, w)
                rows.append(
                    dict(
                        label=label,
                        group=name,
                        base=ref,
                        model=k,
                        n=len(ids),
                        positive=obs.sum(),
                        mean=w @ prob,
                        rate=w @ obs,
                        start=w @ a,
                        brier=w @ b,
                        gain=w @ (a - b),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
    for k in ("anchor", "joint", "lag", "swap", "separate"):
        for label in ("arrive", "loss", "join"):
            score = p[k][label]
            for cut in (0.2, 0.4, 0.6):
                ids = first(keep & (score >= cut), r, t)
                if not len(ids):
                    continue
                hits = y[label][ids]
                lag = (h["entry"] if label == "arrive" else h["onset"] if label == "join" else h["death"])[ids] - 64
                rows.append(
                    dict(
                        label=label,
                        group="alert",
                        model=k,
                        n=len(ids),
                        positive=hits.sum(),
                        mean=score[ids].mean(),
                        rate=hits.mean(),
                        threshold=cut,
                        lead2=((lag >= 128) & hits).sum(),
                        named=y["named"][ids].sum(),
                        hold=y["hold"][ids].sum(),
                        join=y["join"][ids].sum(),
                        stay=y["stay"][ids].sum(),
                        transient=y["transient"][ids].sum(),
                        common=y["common"][ids].sum(),
                        assist=y["assist"][ids].sum(),
                        after_loss=((h["entry"][ids] < 999) & y["loss"][ids]).sum(),
                        trade=y["trade"][ids].sum(),
                        shared_arrival=(y["common"][ids] & y["arrive"][ids]).sum(),
                        miss_no_entry=(h["entry"][ids] == 999).sum(),
                    )
                )
                if k == "joint" and label in ("arrive", "join") and cut == 0.4:
                    for flag in (True, False):
                        candidates = ids[hits == flag]
                        if flag:
                            candidates = candidates[y["named"][candidates]]
                        if not len(candidates):
                            continue
                        i = candidates[(score[candidates] - p["lag"][label][candidates]).argmax()]
                        a, b = h["anchor"][i], h["nearest"][i]
                        print(
                            label,
                            h["path"][i].round(),
                            h["onset"][i],
                            flag,
                            d.iloc[r[i]][["series", "demo", "round"]].to_dict(),
                            t[i],
                            z["i"][i],
                            z["j"][i],
                            a,
                            b,
                            g["dist"][i, [0, 2, 4, 5], a],
                            g["dist"][i, [0, 2, 4, 5], b],
                            h["entry"][i],
                            h["death"][i],
                            score[i],
                            p["lag"][label][i],
                            y["T_win"][i],
                            flush=True,
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "oakcover.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.group == "all") & out.base.isin(["anchor", "lag", "swap", "separate"]),
            ["label", "base", "n", "positive", "start", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z = read()
    w = load(d, z)
    _, _, use, g = setup(d, z, w)
    keep, y, h = sample(d, z, w, g, use)
    more, onset, path = proximity(z, w, g, h)
    y.update(more)
    print("trade overlaps", np.sum(keep & y["trade"] & y["arrive"]), np.sum(keep & y["trade"] & y["loss"]), flush=True)
    h.update(onset=onset, path=path)
    assert (y["join"][keep] <= y["arrive"][keep]).all()
    X, groups = geometry(z, w, g, h, keep)
    print("observed", keep.sum(), {k: v[keep].sum() for k, v in y.items()}, flush=True)
    p = fit(d, z, X, y, keep)
    report(d, z, g, h, keep, y, p, groups)


if __name__ == "__main__":
    main()
