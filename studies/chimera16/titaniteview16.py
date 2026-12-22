"""Titanite. Which of the two assigned defenders or objectives breaks first?

At each regular preplant pause require at least one CT assigned to each
site by current shortest route, with the closest such defender no farther
than 1200 route units. Call that CT the anchor. Primary warning is the first
of either anchor dying anywhere (any cause, even if they leave) or the C4
being planted, in 1-15s. Attribute death to the dead CT's original site
and the plant to the nearest public footprint in XYZ. Tied ticks, earlier
events, no event, short rounds all yield no warning target. This is neither
a test of attack intent nor a claim the site was captured on anchor death.
Clean also requires a second without either anchor firing or taking gun
damage after the pause. No outcome filters in alert selection.

Use only public numbers, time, map geometry, shared CT motion, status and
anonymous potential cues. Possible sight uses sampled view estimates.
Step pulses use demo player_sound radii and interpolated listener positions,
gun pulses a 2000-unit estimate at last 8Hz pose. Both suppress bins with
friendly overlap (self steps excluded by the renderer). Missing audio acts as silence. No enemy
identities, movement or positions in the features. Assumed accurate sharing
of all friendly reports is optimistic and actual perception unknown.

Primary test: strict held Brier gain adding current step location over
pooled step bins, older reports, recent located gun estimates, view, fire,
damage, motion and clock. Wrong cyclically permutes only living listeners.
Anchor uses just the anchor's step channel beyond baseline. Others uses
the remaining CTs, no anchor on either site. Old uses only their combined
previous-second locations for steps. Shared motion interactions test
whether the reserve moves to help a site that has potential step activity.
Teamclean requires no CT gunfire, opposing gun HP to a CT or CT death
before +64 ticks, in addition to a correct first warning. Lost requires
a correct warning and a CT round loss. Objective is planting there in
1-15s irrespective of anchor deaths. Rotate means the opposite anchor
advanced at least 300u toward this site by +5s, 350u more than toward
home and >=300u from start (Danburite definition). Late requires the
first 75u displacement sampled at >=1s. Combined requires a rotation and
a correct warning with event strictly after +5s. The move need not be
intentional or effective. Short rounds and missing poses cannot count
as rotations. Which rows score localization among actual events, ties
half, with Brier of clipped summed scores for any event at all clocks.
Same_pause contrasts within quiet clocks with step pulses on one side
only, reporting raw rates and residual differences. Fresh_anchor requires
no gun pulse for two seconds, no step pulse in the prior second, and
current step pulse(s) only on one anchor, no other living CT. Once keeps
the earliest such pause per round. Prior picks a sole anchor cue one
second earlier instead with no step now, no gun in either period.
Still separately
requires both anchors traveled <60u over the previous second.
Cal rows recalibrate on the same first quiet 40% calls, four grouped
series inner refits on training only. Other_pred is unadjusted there.
Unilateral requires steps only near the warned site. Added is below
threshold under the baseline at this same pause. Not necessarily an
additional round. The four independent label forecasts need not nest.
Matched quiet calls omit recent firearm discharges, sampled sight and HP
loss across CTs at cutoff, including losses of CTs. Intervals bootstrap
series at fixed cross-fitted predictions. Strict training omits both teams,
event and arena; teams allows same arena; maps omits the arena alone.
First alerts resolve ties by forecast then site. Thresholds exploratory.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from danburiteview16 import outcomes
from foxgloveview16 import matrix
from history16 import OUT, development
from rotateroute16 import bootstrap
from sinhaliteview16 import events, sound


def build():
    d, h = development()[:2]
    with np.load(OUT / "pressgrid-local.npz") as z:
        dist, nav = z["dist"], z["nav"]
    active = h[:, -1, :, 5] > 0
    alive = active[:, 5:]
    home = dist[:, :, -1, 5:, 0].argmin(1)
    path = np.where(
        alive[:, None, :] & (np.arange(2)[None, :, None] == home[:, None, :]), dist[:, :, -1, 5:, 0], np.inf
    )
    eligible = (~h[:, -1, :, 13].any(1)) & (path.min(2).max(1) <= 1200)
    pauses = np.flatnonzero(eligible)
    r = np.repeat(pauses, 2)
    a = np.arange(len(r))
    opp = a ^ 1
    site = a % 2
    j = path.argmin(2)[r, site]
    assert (j != j[opp]).all()
    valid = alive[r]
    n = valid.sum(1)
    team = valid & (home[r] == site[:, None])
    reserve = team & (j[:, None] != np.arange(5))
    key, tick, log = events(d)
    gun = sound(d, key, tick, log)[r] * valid[:, :, None]
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        index = np.full((len(d), 10), -1)
        index[z["r"], z["j"]] = np.arange(len(z["r"]))
        loc = index[r, 5:]
        assert (loc[valid] >= 0).all()
        bits = z["bits"][loc].reshape(len(r), 5, 2, 8) * valid[:, :, None, None]
    step = bits.sum(3)
    with np.load(OUT / "pastview-local.npz") as z:
        seen = z["possible"][r, -4:, 5:, :5].any(3)
        flash = z["flash"][r, -1, 5:] > 0
    fired = np.load(OUT / "fireclock-local.npz")["counts"][r, :, 5:]
    pose = h[r, -5:, 5:]
    hp = pose[:, :, :, 5]
    loss = hp[:, 0] - hp[:, -1]
    recent = hp[:, 2] - hp[:, -1]
    quiet = ~(((seen[:, -2:] | (fired[:, -2:] > 0)).any(1)) | (recent > 0)).any(1)
    now = pose[:, -1]
    route = dist[r, site, :, 5:, 0]
    gap = norm(now[:, :, :3] - now[a, j, None, :3])
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, 5:].transpose(2, 0, 1)
    speed = norm(np.diff(pose[:, :, :, :3], axis=1))
    delta = (np.diff(route, axis=1) / -250).clip(-1.3, 1.3)
    moving = delta[:, 1]
    approach = (moving > 0.25) & valid
    w = np.exp(-route[:, -1] / 800) * valid

    def both(x):
        return np.c_[x, x[opp]]

    def locs(*vs):
        return both(np.column_stack([np.c_[v[a, j], (v * reserve).sum(1), (v * w).sum(1)] for v in vs]))

    clock = d.seconds.to_numpy()[r] / 100
    nt = active[r, :5].sum(1)
    state = np.c_[
        np.ones(len(r)),
        clock,
        clock**2,
        clock > 0.6,
        clock > 0.8,
        clock > 1,
        nt,
        n,
        n - nt,
        n > nt,
        site,
        both(
            np.c_[
                team.sum(1),
                route[a, -1, j] / 1000,
                w.sum(1),
                np.where(valid & (gap > 0), gap, 5000).min(1) / 1000,
                (reserve * approach).sum(1),
            ]
        ),
        locs(now[:, :, 5] / 100, now[:, :, 7] / 5000, flash, (item >= 4) & (ammo > 0) & (reload == 0)),
    ]
    move = locs(
        speed[:, -2:].sum(1) / 250,
        speed[:, :2].sum(1) / 250,
        moving,
        delta[:, 0],
        np.cos(np.deg2rad(now[:, :, 3] - pose[:, 2, :, 3])),
    )
    combat = np.c_[
        locs(
            recent / 100, loss / 100, seen[:, -2:].any(1), seen[:, :2].any(1), fired[:, -2:].any(1), fired[:, :2].any(1)
        ),
        (hp[:, 2] > 0).sum(1) - n,
        quiet,
    ]

    def counts(v):
        return np.c_[v.sum(1), (v > 0).sum(1), v.max(1)]

    def assigned(v):
        return locs(np.log1p(v), v > 0)

    order = valid.cumsum(1) - 1
    peer = np.sort(np.where(valid, np.arange(5), 99), axis=1)[a[:, None], (order + 1) % n[:, None]]
    assert (peer[valid] != np.where(valid)[1]).all()
    s = step[:, :, 0]
    past = step[:, :, 1]
    tempo = np.c_[
        locs(bits[:, :, 0, :4].sum(-1), bits[:, :, 0, 4:].sum(-1)),
        both(
            np.c_[
                moving[a, j] * (s[a, j] > 0),
                (approach * reserve).sum(1) * (s[a, j] > 0),
                (w * approach * (s > 0)).sum(1),
                (w * approach).sum(1) * (s[a, j] > 0),
            ]
        ),
    ]
    blocks = dict(
        state=state,
        move=move,
        combat=combat,
        pooled=np.c_[counts(s), counts(past), counts(gun[:, :, 0]), counts(gun[:, :, 1])],
        previous=np.c_[assigned(past), assigned(gun[:, :, 1])],
        gun=assigned(gun[:, :, 0]),
        step=assigned(s),
        wrong=assigned(s[a[:, None], peer] * valid),
        anchor=both(np.c_[np.log1p(s[a, j]), s[a, j] > 0]),
        others=both(np.c_[(s * reserve).sum(1), ((s > 0) & reserve).sum(1)]),
        tempo=tempo,
    )
    basic = "state move combat"
    old = basic + " pooled previous"
    base = old + " gun"
    full = base + " step"
    x, forms = matrix(
        blocks,
        dict(
            basic=basic,
            old=old,
            base=base,
            step=old + " step",
            full=full,
            wrong=base + " wrong",
            anchor=base + " anchor",
            others=base + " others",
            tempo=full + " tempo",
        ),
    )
    y, delay, _, crossing, _ = outcomes(d, h, r, j, 1 - site, dist, nav)

    def first_lag(mask, col):
        logq = log[mask]
        ts = np.sort((logq[:, 0] * 10 + logq[:, col]) * 1000000 + logq[:, 1])
        q = (key[r] * 10 + j + 5) * 1000000 + tick[r]
        return np.minimum((np.r_[ts, 10**15][np.searchsorted(ts, q + 1)] - q) / 64, 999)

    death = first_lag(log[:, 5] == 1, 3)
    shot = first_lag((log[:, 5] == 2) & (log[:, 4] == 1), 2)
    hit = first_lag((log[:, 5] == 0) & (log[:, 4] == 1) & (log[:, 6] > 0) & (log[:, 2] >= 0) & (log[:, 2] < 5), 3)
    plant = np.where((delay > 0) & (delay <= 15), delay, np.inf)
    a1 = (death < death[opp]) & (death < plant) & (death >= 1) & (death <= 15)
    a2 = y["home"] & (plant < death) & (plant < death[opp])
    crack = a1 | a2
    assert not (crack & crack[opp]).any()
    danger = np.minimum(shot, hit)
    lead = np.minimum(death, plant)
    clean = (danger >= 1) & (danger[opp] >= 1)

    def any_lag(check):
        ev = log[check]
        ts = np.sort(ev[:, 0] * 1000000 + ev[:, 1])
        z = key[r] * 1000000 + tick[r]
        return (np.r_[ts, 10**15][np.searchsorted(ts, z + 1)] - z) / 64

    teamlag = any_lag(
        ((log[:, 5] == 2) & (log[:, 2] >= 5) & (log[:, 4] == 1))
        | (
            (log[:, 5] == 0)
            & (log[:, 3] >= 5)
            & (log[:, 2] >= 0)
            & (log[:, 2] < 5)
            & (log[:, 4] == 1)
            & (log[:, 6] > 0)
        )
        | ((log[:, 5] == 1) & (log[:, 3] >= 5))
    )
    assert np.all((teamlag <= danger) | (teamlag > 15))
    assert np.all((death >= 0) & (shot >= 0) & (hit >= 0))
    turn = y["rotate"][opp]
    labels = dict(
        rotate=turn,
        late=y["delayed"][opp],
        combined=turn & crack & (lead > 5),
        teamclean=crack & (teamlag >= 1),
        objective=y["home"],
        first=crack,
        death=a1,
        plant=a2,
        clean=crack & clean,
        lost=crack & ~y["win"],
    )
    slow = speed[a, -2:, j].sum(1) < 60
    prior = (past[a, j] > 0) & (past.sum(1) == past[a, j]) & ~gun.any((1, 2)) & ~s.any(1)
    data = dict(
        prior=prior,
        fresh=~past.any(1) & ~gun.any((1, 2)),
        still=slow & slow[opp],
        cross=crossing[opp],
        teamlag=teamlag,
        r=r,
        j=j,
        site=site,
        slot=key[r],
        clock=clock * 100,
        quiet=quiet,
        steps=s[a, j],
        team=(s * team).sum(1),
        gun=gun[a, j, 0],
        win=y["win"],
        death=death,
        delay=delay,
        lead=lead,
        alone=team.sum(1) == 1,
        fire=shot,
        hit=hit,
    )
    print(
        "pairs rounds series",
        len(pauses),
        len(np.unique(key[r])),
        d.iloc[pauses].series.nunique(),
        {k: v.sum() for k, v in labels.items()},
    )
    return d, data, x, forms, labels


def recalibrate(d, t, x, forms, y, p, split, rows):
    # For the same issued 40% first quiet warnings only, fit one regularized
    # logit offset per outcome inside each training fold. No retuning cutoffs.
    from exactbridge16 import partners
    from scipy.special import expit, logit
    from zunyiteview16 import fit_offset

    r = t["r"]
    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(group, return_index=True, return_inverse=True)
    series = d.series.to_numpy()[r[ix]]
    arena = d["map"].to_numpy()[r[ix]]
    inner = pd.factorize(series)[0] % 4
    fields = ["first", "clean", "teamclean", "lost"]
    target = np.column_stack([y[k] for k in fields]).astype(float)
    actual = np.column_stack([p["full"][k] for k in fields])
    adjust = np.zeros_like(actual)
    m = x[:, forms["full"]]
    blocks = [np.flatnonzero(g == i) for i in range(len(ix))]
    gg = np.stack([m[k].T @ m[k] for k in blocks])
    dst = np.stack([m[k].T @ target[k] for k in blocks])
    penalty = np.eye(m.shape[1]) * 25
    penalty[0, 0] = 0
    if split == "maps":
        folds = [(arena != k, arena == k) for k in np.unique(arena)]
    else:
        folds = partners(d, r[ix], 0, "both", split == "strict")

    def choose(q, mask):
        return first(t["slot"], t["clock"], q, mask & t["quiet"] & (q >= 0.4))

    calls = choose(actual[:, 0], r >= 0)
    for tr, te in folds:
        inner_pred = np.zeros_like(actual)
        for k in range(4):
            sub = tr & (inner != k)
            valid = tr & (inner == k)
            if valid.any():
                assert sub.any()
                w = np.linalg.solve(gg[sub].sum(0) + penalty, dst[sub].sum(0))
                inner_pred[valid[g]] = (m[valid[g]] @ w).clip(0, 1)
        a = choose(inner_pred[:, 0], tr[g])
        ids = np.flatnonzero(te[g])
        for j in range(len(fields)):
            shift = fit_offset(target[a, j], inner_pred[a, j])
            adjust[ids, j] = expit(logit(actual[ids, j].clip(0.001, 0.999)) + shift)
    assert (adjust > 0).all()
    for subset, focus in dict(
        all=calls,
        unilateral=calls[(t["team"][calls] > 0) & (t["team"][calls ^ 1] == 0)],
        added=calls[p["base"]["first"][calls] < 0.4],
    ).items():
        if len(focus) < 25:
            continue
        ci = bootstrap(d, r[focus])
        for j, label in enumerate(fields):
            v = target[focus, j]
            q = adjust[focus, j]
            raw = actual[focus, j]
            ok = focus[v == 1]
            rows.append(
                dict(
                    part="cal_" + subset,
                    split=split,
                    model="offset",
                    label=label,
                    n=len(v),
                    rate=v.mean(),
                    pred=q.mean(),
                    other_pred=raw.mean(),
                    hits=v.sum(),
                    miss=len(v) - v.sum(),
                    brier=((v - q) ** 2).mean(),
                    lead=np.median(t["lead"][ok]) if len(ok) else np.nan,
                    **ci((v - raw) ** 2 - (v - q) ** 2),
                )
            )
    if split == "strict":
        for where in [y["teamclean"][calls], ~y["first"][calls]]:
            a = calls[where & (t["steps"][calls] > 0) & (t["team"][calls ^ 1] == 0)]
            if not len(a):
                continue
            i = a[(actual[a, 0] - p["base"]["first"][a]).argmax()]
            m = d.iloc[r[i]]
            print(
                "First quiet .4",
                m.demo,
                m["round"],
                m.seconds,
                "CT",
                t["j"][i] + 1,
                "other",
                t["j"][i ^ 1] + 1,
                "base",
                p["base"]["first"][i],
                "raw",
                actual[i],
                "cal",
                adjust[i],
                "entry",
                {
                    k: t[k][i].item()
                    for k in [
                        "hit",
                        "fire",
                        "cross",
                        "teamlag",
                        "death",
                        "delay",
                        "steps",
                        "team",
                        "gun",
                        "site",
                        "win",
                    ]
                },
                "opposite death",
                t["death"][i ^ 1],
            )


def evaluate(d, t, y, p, split, rows):
    r = t["r"]
    off = np.arange(len(r)) ^ 1
    quiet = t["quiet"]
    both = (t["team"] > 0) & (t["team"][off] == 0)
    tests = dict(all=r >= 0, quiet=quiet, single=quiet & (both | both[off]))
    for scope, mask in tests.items():
        ci = bootstrap(d, r[mask])
        for label, v in y.items():
            if scope != "all" and label not in ["first", "clean", "objective", "rotate", "combined"]:
                continue
            for model, ref in dict(
                full="base",
                wrong="base",
                basic="base",
                base="old",
                step="old",
                anchor="base",
                others="base",
                tempo="full",
                all_assign="old",
                versus_peer="wrong",
                increment="anchor",
            ).items():
                if (label != "first" or split != "strict" or scope != "all") and model not in [
                    "full",
                    "wrong",
                    "base",
                    "increment",
                ]:
                    continue
                q = p[model if model in p else "full"][label]
                q0 = p[ref][label]
                l = (q[mask] - v[mask]) ** 2
                diff = (q0[mask] - v[mask]) ** 2 - l
                rows.append(
                    dict(
                        part=scope,
                        split=split,
                        label=label,
                        model=model,
                        ref=ref,
                        n=mask.sum(),
                        rate=v[mask].mean(),
                        pred=q[mask].mean(),
                        brier=l.mean(),
                        **ci(diff),
                    )
                )
        # Mutually exclusive first event. Direction evaluated among realized
        # first events only to separate timing from identity, not for selection.
        for name in ("first", "objective"):
            winner = y[name] & mask
            firstsite = mask & (t["site"] == 0)
            truth = (y[name] | y[name][off])[firstsite]
            if winner.sum() < 15:
                continue
            ci = bootstrap(d, r[winner])
            for model in ["base", "full", "wrong", "anchor", "tempo"]:
                if model in ("tempo", "anchor") and split != "strict":
                    continue

                def correct(m, name=name, winner=winner):
                    v = p[m][name]
                    return (v[winner] > v[off[winner]]).astype(float) + 0.5 * (v[winner] == v[off[winner]])

                acc = correct(model)
                q = p[model][name]
                clock = (q[firstsite] + q[off[firstsite]]).clip(0, 1)
                rows.append(
                    dict(
                        part="which_" + scope,
                        split=split,
                        label=name,
                        model=model,
                        ref="base",
                        n=winner.sum(),
                        rate=acc.mean(),
                        brier=((clock - truth) ** 2).mean(),
                        **ci(acc - correct("base")),
                    )
                )
    for scope, mask in dict(all=r >= 0, quiet=quiet).items():
        for model in ["full", "base", "tempo"]:
            if split != "strict" and model != "full":
                continue
            for name in ("first", "clean", "objective"):
                if name != "first" and model != "full":
                    continue
                v = y[name]
                q = p[model][name]
                for cut in [0.05, 0.1, 0.2] if name == "objective" else [0.20, 0.30, 0.40]:
                    selected = first(t["slot"], t["clock"], q, mask & (q >= cut))
                    if len(selected) < 20:
                        continue
                    k = selected
                    u = k[v[k]]
                    lead = t["delay"] if name == "objective" else t["lead"]
                    ci = bootstrap(d, r[k])(v[k].astype(float))
                    rows.append(
                        dict(
                            part="alert_" + scope,
                            split=split,
                            label=name,
                            model=model,
                            n=len(k),
                            rounds=len(np.unique(t["slot"][mask])),
                            cut=cut,
                            hits=len(u),
                            rate=v[k].mean(),
                            pred=q[k].mean(),
                            low=ci["low"],
                            high=ci["high"],
                            lead=np.median(lead[u]) if len(u) else np.nan,
                            miss=len(k) - len(u),
                            other=v[off[k]].sum(),
                            earlier=(
                                (t["death"][k] < 1)
                                | (t["death"][off[k]] < 1)
                                | ((t["delay"][k] > 0) & (t["delay"][k] < 1))
                            ).sum(),
                            rotated=y["rotate"][k].sum(),
                            combined=y["combined"][k].sum(),
                            late=y["late"][k].sum(),
                            died=y["death"][k].sum(),
                            planted=y["plant"][k].sum(),
                            clean=y["clean"][k].sum(),
                            loss=(~t["win"][k]).sum(),
                            won_on_hit=t["win"][u].sum(),
                        )
                    )
                    if split == "strict" and name == "first" and model == "full" and cut == 0.2 and scope == "quiet":
                        for subset in [y["combined"][k], v[off[k]], ~(v[k] | v[off[k]])]:
                            b = k[subset & both[k]]
                            if not len(b):
                                continue
                            i = b[(q[b] - p["base"][name][b]).argmax()]
                            meta = d.iloc[r[i]]
                            print(
                                "example",
                                meta.demo,
                                meta["round"],
                                meta.seconds,
                                "CT",
                                1 + t["j"][i],
                                1 + t["j"][off[i]],
                                "site",
                                t["site"][i],
                                "step",
                                t["steps"][i],
                                t["team"][i],
                                "gun",
                                t["gun"][i],
                                "alone",
                                t["alone"][i],
                                "other crosses",
                                t["cross"][i],
                                "base/full",
                                p["base"][name][i],
                                q[i],
                                "hit fire death",
                                t["hit"][i],
                                t["fire"][i],
                                t["death"][i],
                                "other dies",
                                t["death"][off[i]],
                                "plant",
                                t["delay"][i],
                                "win",
                                t["win"][i],
                            )
    fresh = quiet & both & t["fresh"] & (t["steps"] == t["team"])
    earliest = first(t["slot"], t["clock"], np.zeros(len(r)), fresh)
    once = np.zeros(len(r), bool)
    once[earliest] = True
    if split == "strict":
        for observed in [y["combined"], ~(y["first"] | y["first"][off]) & y["rotate"]]:
            u = np.flatnonzero(once & observed)
            if len(u):
                i = u[(p["full"]["first"][u] - p["base"]["first"][u]).argmax()]
                meta = d.iloc[r[i]]
                print(
                    "isolated",
                    meta.demo,
                    meta["round"],
                    meta.seconds,
                    "CT",
                    t["j"][i] + 1,
                    t["j"][off[i]] + 1,
                    "first",
                    p["full"]["first"][i],
                    p["base"]["first"][i],
                    "times",
                    {
                        k: t[k][i].item()
                        for k in [
                            "hit",
                            "fire",
                            "cross",
                            "teamlag",
                            "death",
                            "delay",
                            "steps",
                            "team",
                            "gun",
                            "site",
                            "win",
                        ]
                    },
                    "other dies",
                    t["death"][off[i]],
                )
    for name in ["first", "objective", "clean", "teamclean", "rotate", "late", "combined"]:
        for which, f in [
            ("same_pause", quiet & both),
            ("still", quiet & both & t["still"]),
            ("fresh_anchor", fresh),
            ("once", once),
            ("prior", quiet & t["prior"]),
        ]:
            if which in ["fresh_anchor", "once", "prior"] and split != "strict":
                continue
            k = np.flatnonzero(f)
            v = y[name]
            contrast = v[k].astype(float) - v[off[k]].astype(float)
            for model in ["observed", "base", "full"]:
                qt = np.zeros(len(r)) if model == "observed" else p[model][name]
                delta = contrast - (qt[k] - qt[off[k]])
                u = k[v[k]]
                lags = t["delay"] if name == "objective" else t["cross"] if name in ["late", "rotate"] else t["lead"]
                rows.append(
                    dict(
                        part=which,
                        lead=np.median(lags[u]) if len(u) else np.nan,
                        hits=len(u),
                        miss=len(k) - len(u),
                        rotated=y["rotate"][k].sum(),
                        won_on_hit=t["win"][u].sum(),
                        model=model,
                        label=name,
                        split=split,
                        n=len(k),
                        rate=v[k].mean(),
                        other_rate=v[off[k]].mean(),
                        pred=qt[k].mean(),
                        other_pred=qt[off[k]].mean(),
                        **bootstrap(d, r[k])(delta),
                    )
                )


def main():
    d, t, x, forms, y = build()
    rows = []
    for split, p in forecast(d, t, x, forms, y):
        evaluate(d, t, y, p, split, rows)
        recalibrate(d, t, x, forms, y, p, split, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "titaniteview.csv", index=False, float_format="%.8f")
    print(
        df.query("part=='all' and model=='full'")
        .loc[:, ["label", "split", "gain", "low", "high"]]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
