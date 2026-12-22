"""Kornerupine. Who follows utility toward the objective?

Start at Sugilite development pauses with the carrier outside the zone
and >650 to <1800 route units from the nearer radar site, another T
and a live opponent. Freeze that site. Ten-second control means a plant
there within ten seconds, or a live carrier and another live attacker
there within 650 route units at +10s while still preplant. Other plants,
ended rounds without plants, and absent checkpoints are misses.
Ten seconds is a scoring horizon, not necessarily lead to first entry.
Conversion requires Sugilite supported access at +5s AND a same-site
plant by 20s (including already planted there by +5s). Denominators
always include failed approaches. Plant ignores access. No future
labels or terminal times enter forecast eligibility or features.

Primary comparison of Post with Counts tests whether movement toward
recent smokes adds to utility counts, pressure and route motion for
predicting ten-second control.
Refit on training only. Strict excludes the event, both teams and map.
Also refit on overlapping map, team and extra development panels.
Profile the carrier, closest escort and other live players relative
to smokes 1.5 to <6s old. Measure displacement towards the fixed
detonation and change in yaw alignment in the first sampled second
after it. Contrast the last full sampled second before, and the same
motions aimed at the site itself. Separate the forward role from a
different live attacker. Clock and grenade position are proxies.
The other escort control falls back to self when alone. All analyses
use spectator observations. No inference of player perception, tactical
intent or cause is justified.

Secondary analyses were expanded after viewing control and conversion
scores. Counts includes active and fresh smoke totals, plus distinct
recent flash recipients by throwing side. Regional adds the sum by
throwing side of exp(-distance/800) from each active smoke detonation
to the frozen site centroid. Away substitutes the other site and Carry
the carrier's current position. Position adds a <6s split. Urgency
tests clock and route margins. Expiry approximates a 20..21s fade
ramp at a 210 unit/s approach, Fast shifts it eight seconds earlier.
No later expiry is used. Pressure and route controls include sampled
visibility, flash estimates, projected CT lines and current aim/motion.

Each conversion Chain multiplies the chance of supported access by the
chance of the plant conditional on access. Fit the latter on training
successes only, always use predicted access as the held weight. Plant
sums this joint probability with the corresponding no-access branch.
At_access and At_plant add Regional to just that stage of Chain_counts.
Solo factors the same conversion endpoint through carrier arrival with
or without help. Bound clips the direct Regional joint estimate to the
two directly predicted marginal ceilings. Independent takes their
product. Exact refits the joint target with Regional to convergence.

Alerts report median_hit_delay for true hits that also plant there by
20s. Delay includes all such plants on those alerts. Either compares
both models at the first clock reaching 50% under Counts or Chain_regional.
Added, lost and both refer to eligibility at that single pause.

Use Sugilite outer folds and ridge logistic forecasts with one Newton
step per extension after optimizing each shared base model except Exact.
Positive gains lower Brier. Paired series bootstrap intervals condition
on forecasts and omit refitting or exploratory selection uncertainty.
Each threshold separately takes the first qualifying pause in a round.
"""

import numpy as np
import pandas as pd
from ebonycue16 import events
from history16 import OUT, development
from islegrid16 import SPLITS
from stagesmoke16 import regions
from sugilitecue16 import first, forecast, inputs
from tidetail16 import intervals


def targets(d, frame, m, old, press):
    r = m["r"]
    site = m["nearer"]
    with np.load(OUT / "breachgrid-local.npz") as f:
        k = np.searchsorted(f["r"], r)
        np.testing.assert_array_equal(f["r"][k], r)
        planted = f["site"][k]
        delay = f["delay"][k]
    np.testing.assert_array_equal(delay, m["delay"])
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"][k], r)
        cont = f["y10"][k] == 0
    same = (site == planted) & np.isfinite(delay)
    plant = (delay <= 20) & same
    f = np.minimum(r + 2, len(d) - 1)
    good = (
        cont
        & (d.seconds.to_numpy()[f] == frame.seconds.to_numpy() + 10)
        & (d.demo.to_numpy()[f] == frame.demo.to_numpy())
        & (d["round"].to_numpy()[f] == frame["round"].to_numpy())
    )
    close = (press["dist"][f, site, -1, :5, 0] <= 650) & press["live"][f, :5] & good[:, None]
    held = (close & press["carrier"][f, :5]).any(1)
    control = ((delay <= 10) & same) | (held & (close.sum(1) >= 2))
    assert not ((~good) & cont).any()
    solo = np.isin(m["site"], [2, 3, 4])
    assert not np.any(old["access"] & ~solo)
    m.update(missing=cont & ~good, solo=solo)
    return dict(control=control, convert=old["access"] & plant, plant=plant, access=old["access"], win=old["win"])


def heading(pose, target):
    v = target[:, None] - pose[..., :3]
    yaw = np.deg2rad(pose[..., 3])
    err = np.arctan2(v[..., 1], v[..., 0]) - yaw
    return np.linalg.norm(v, axis=-1), np.cos(err)


def profiles(frame, m, x, live, peer):
    n = len(frame)
    pos = np.zeros((n, 2, 3))
    areas = regions(frame)
    for name, ids in frame.groupby("map").indices.items():
        pos[ids] = np.stack([tree.data.mean(0) for tree in areas[name]])
    site = pos[np.arange(n), m["nearer"]]
    area = pos[np.arange(n), 1 - m["nearer"]]
    e = events(frame)
    e = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    j = e[:, 0].astype(int)
    owner = e[:, 2] == 2
    loc = e[:, 3:6]
    sec = e[:, 1]

    def aggregate(j, a):
        return np.column_stack([np.bincount(j, v, minlength=n) for v in a.T])

    def placement(target):
        near = np.exp(-np.linalg.norm(loc - target[j], axis=1) / 800)
        fresh = near * (sec < 6)
        return aggregate(j, np.c_[owner * near, ~owner * near, owner * fresh, ~owner * fresh])

    here = placement(site)
    there = placement(area)
    # Exploratory smoke geometry. Is a forward smoke covering a site-facing
    # approach or hitting the opposite flank behind the site centroid?
    rel = loc - site[j]
    radius = np.linalg.norm(rel, axis=1)
    strength = np.exp(-radius / 800)
    toward = x[j, -1, m["holder"][j], :3] - site[j]
    bearing = (rel * toward).sum(1) / ((radius * np.linalg.norm(toward, axis=1)).clip(min=1))

    def split(w):
        return aggregate(j, np.c_[owner * w, ~owner * w])

    def spatial(delta):
        eta = (m["dist"][j] - 650) / 210.0
        while_live = np.clip(21 - sec - eta - delta, 0, 1)
        return split(strength * while_live)

    origin = x[j, -1, m["holder"][j], :3]
    close = split(np.exp(-np.linalg.norm(loc - origin, axis=1) / 800))
    flank = split(strength * bearing)
    dead = spatial(8)
    alive = spatial(0)
    fresh = split(strength * (sec < 5))
    joint = split(strength)
    spread = aggregate(j, np.c_[strength, np.abs(strength * bearing), strength * (radius < 500)])
    rawplace = dict(
        away=there[:, :2],
        timing=fresh,
        regional=joint,
        ownerT=joint[:, :1],
        ownerCT=joint[:, 1:],
        blind=spread,
        expiry=alive,
        fast=dead,
        depth=np.c_[joint, flank],
        carry=close,
    )

    valid = (sec >= 1.5) & (sec < 6)
    j, loc, sec, owner = j[valid], loc[valid], sec[valid], owner[valid]
    first_after = 16 - np.floor(2 * sec).astype(int)
    last_before = 15 - np.floor(2 * sec).astype(int)
    assert last_before.min() >= 2 and first_after.max() + 2 < 17
    assert (first_after - 16 + 2 * sec >= 0).all() and (last_before - 16 + 2 * sec < 0).all()

    a = m["holder"]
    b = m["escort"]
    active = live[j]

    def pose_metrics(idx, tgt):
        d0, angle0 = heading(x[j, idx], tgt)
        d1, angle1 = heading(x[j, idx + 2], tgt)
        return ((d0 - d1) / 230).clip(-1, 1), angle1 - angle0, d0

    move, turn, rad = pose_metrics(first_after, loc)
    before, prior, _ = pose_metrics(last_before - 2, loc)

    def response(motion, facing, who):
        lead = who[j]
        nd = np.arange(len(j))
        w = np.exp(-rad / 1100) * active

        def team(t):
            return (t * w).reshape(-1, 2, 5).sum(2)

        return aggregate(
            j,
            np.c_[
                team(motion),
                team(facing),
                motion[nd, a[j]],
                motion[nd, lead],
                facing[nd, a[j]],
                facing[nd, lead],
                team(motion > 0.45)[:, 0] >= 0.65,
            ],
        )

    reaction = response(move, turn, b)
    old = response(before, prior, b)
    elsewhere = response(*pose_metrics(first_after, site[j])[:2], b)
    wrong = response(move, turn, peer[np.arange(n), b])
    delta = response(move - before, turn - prior, b)
    mass = aggregate(j, np.c_[owner, ~owner])

    def team(t):
        return (t * live).reshape(n, 2, 5).sum(2)

    def pair(t):
        return np.c_[t[np.arange(n), a], t[np.arange(n), b]]

    now, aim = heading(x[:, -1], site)
    prev, face = heading(x[:, -5], site)
    older, _ = heading(x[:, -13], site)
    directional = ((prev - now) / 500).clip(-1, 1)
    earlier = ((older - prev) / 1000).clip(-1, 1)
    w = np.exp(-now / 1100)

    def trend(move, look):
        return np.c_[team(move * w), pair(move), team(look * w), pair(look), team((move > 0.4) * w)]

    current = trend(directional, aim)
    prior = trend(earlier, face)
    activity = np.c_[here, mass]
    m.update(onset=mass.sum(1) > 0, smoke_move=reaction[:, 2], smoke_old=old[:, 2])
    return dict(
        position=here,
        alternate=there,
        active=activity,
        post=np.c_[activity, reaction],
        before=np.c_[activity, old],
        ghost=np.c_[activity, elsewhere],
        other=np.c_[activity, wrong],
        change=np.c_[activity, delta],
        recent=current,
        prior=prior,
        trajectory=np.c_[activity, current],
        combined=np.c_[activity, current, reaction],
        **rawplace,
    )


def build():
    frame, base, forms, old, cv, meta = inputs()
    use = meta["dist"] > 650
    x = base[use]
    m = {q: v[use] for q, v in meta.items()}
    frame = frame.iloc[use].reset_index(drop=True)
    old = {q: v[use] for q, v in old.items()}
    cv = {q: [a[:, use] for a in v] for q, v in cv.items()}
    d, h = development()[:2]
    r = m["r"]
    with np.load(OUT / "pressgrid-local.npz") as f:
        y = targets(d, frame, m, old, f)
        live = f["live"][r]
        carrier = f["carrier"][r]
    candidates = live & ~carrier
    peer = np.broadcast_to(np.arange(10), live.shape).copy()
    for off in range(4, 0, -1):
        other = (np.arange(10) + off) % 5
        peer = np.where(candidates[:, other], other, peer)
    context = profiles(frame, m, h[r], live, peer)
    counts = forms["counts"][use]
    z = {"counts": counts}
    z.update({q: np.c_[counts, v] for q, v in context.items()})
    # Harder direct context. Keep all timing and geometry cutoff-only.
    idx = np.arange(len(r))
    with np.load(OUT / "pressgrid-local.npz") as f:
        near = f["dist"][r, m["nearer"], -1, :, 0]
    aware = live * np.exp(-near / 900)
    friendly = np.where(live[:, :5], near[:, :5], 9999)
    opposing = np.where(live[:, 5:], near[:, 5:], 9999)
    cost = (m["dist"] - 650) / 210
    cutoff = 115 - frame.seconds.to_numpy()
    room = (cutoff - cost - 3.2).clip(-10, 20)
    strength = aware[:, :5].sum(1) - aware[:, 5:].sum(1)
    before = np.exp(-cutoff / 15)
    escort = near[idx, m["escort"]]
    closest = opposing.min(1)
    window = np.c_[
        before,
        room / 10,
        cutoff <= 10,
        cutoff <= 20,
        m["dist"] / 1000,
        (m["dist"] - closest).clip(-2000, 2000) / 1000,
        (escort - closest).clip(-2000, 2000) / 1000,
        (strength * before),
        (friendly < 650).sum(1),
        (opposing < 650).sum(1),
        np.minimum(escort, 2200) / 1000,
    ]
    z.update(urgency=np.c_[counts, window], planted=np.c_[counts, window, context["regional"]])
    return frame, x, z, y, cv, m


def path(x, z, y, cv, test, p, m):
    # No access observations on the held clocks enter the branch weights.
    choose = ["counts", "regional", "planted", "away", "ownerT", "ownerCT", "carry"]
    bank = {}
    tr, te = cv
    for arrived in (False, True):
        mask, b = forecast(
            x, {q: z[q] for q in choose}, {"plant": y["plant"]}, (tr & (y["access"] == arrived)[None], te)
        )
        np.testing.assert_array_equal(test, mask)
        bank[arrived] = b["plant"]
    for q in ["raw", *choose]:
        access = p["access"][q]
        conversion = access * bank[True][q]
        p["convert"]["chain_" + q] = conversion
        p["plant"]["chain_" + q] = conversion + (1 - access) * bank[False][q]

    p["convert"]["at_access"] = p["access"]["regional"] * bank[True]["counts"]
    p["convert"]["at_plant"] = p["access"]["counts"] * bank[True]["regional"]
    # Alternative valid factorization through carrier alone. Every conversion
    # requires this broader landmark. No realized landmark filters test rows.
    for subset, key, truth in ((tr, "reach", m["solo"]), (tr & m["solo"][None], "finish", y["convert"])):
        mask, b = forecast(x, {"regional": z["regional"]}, {key: truth}, (subset, te))
        np.testing.assert_array_equal(test, mask)
        if key == "reach":
            reach = b[key]["regional"]
        else:
            p["convert"]["solo"] = reach * b[key]["regional"]
    mask, b = forecast(np.c_[x, z["regional"]], {}, {"convert": y["convert"]}, cv)
    np.testing.assert_array_equal(test, mask)
    p["convert"]["exact"] = b["convert"]["raw"]
    a = p["access"]["regional"]
    w = p["plant"]["regional"]
    p["convert"]["bound"] = np.minimum(np.minimum(a, w), p["convert"]["regional"])
    p["convert"]["independent"] = a * w
    assert np.all(p["convert"]["chain_regional"][test] <= p["plant"]["chain_regional"][test] + 1e-9)


def assess(split, frame, test, pred, labels, m, rows):
    group = m["group"]
    for target, p in pred.items():
        y = labels[target].astype(float)
        refs = (
            [("raw", "counts")]
            + [("counts", q) for q in p if q not in ("raw", "counts")]
            + [
                ("active", "post"),
                ("before", "post"),
                ("ghost", "post"),
                ("other", "post"),
                ("post", "combined"),
                ("trajectory", "combined"),
                ("alternate", "position"),
                ("prior", "recent"),
                ("timing", "regional"),
                ("carry", "regional"),
                ("fast", "expiry"),
                ("ownerT", "regional"),
                ("ownerCT", "regional"),
                ("urgency", "planted"),
                ("raw", "regional"),
            ]
        )
        if target in ("plant", "convert"):
            refs += [(q, "chain_" + q) for q in ("raw", "regional", "planted")] + [
                ("chain_counts", "chain_regional"),
                ("chain_away", "chain_regional"),
                ("chain_ownerT", "chain_regional"),
                ("chain_ownerCT", "chain_regional"),
                ("chain_carry", "chain_regional"),
            ]
        if target == "convert":
            refs += [
                ("solo", "chain_regional"),
                ("chain_counts", "at_plant"),
                ("chain_counts", "at_access"),
                ("chain_raw", "chain_regional"),
                ("bound", "chain_regional"),
                ("independent", "chain_regional"),
                ("exact", "chain_regional"),
            ]
        for subset, mask in dict(
            all=test, smoke=test & m["onset"], first=first(test, group), far=test & (m["dist"] >= 1100)
        ).items():
            pairs = (
                refs
                if subset == "all"
                else [
                    ("raw", "counts"),
                    ("counts", "post"),
                    ("before", "post"),
                    ("active", "post"),
                    ("counts", "recent"),
                    ("counts", "combined"),
                    ("counts", "regional"),
                    ("raw", "regional"),
                ]
            )
            if subset != "all" and target == "convert":
                pairs += [
                    ("counts", "chain_regional"),
                    ("chain_counts", "chain_regional"),
                    ("regional", "chain_regional"),
                    ("solo", "chain_regional"),
                ]
            diffs = np.column_stack([(y[mask] - p[a][mask]) ** 2 - (y[mask] - p[b][mask]) ** 2 for a, b in pairs])
            ci = intervals(frame.iloc[mask], np.ones(mask.sum()) / mask.sum(), diffs)
            for j, (ref, b) in enumerate(pairs):
                v = p[b][mask]
                u = y[mask]
                rows.append(
                    dict(
                        split=split,
                        task=target,
                        scope=subset,
                        base=ref,
                        model=b,
                        n=len(u),
                        rate=u.mean(),
                        mean=v.mean(),
                        ref=np.mean((u - p[ref][mask]) ** 2),
                        brier=np.mean((u - v) ** 2),
                        gain=diffs[:, j].mean(),
                        **{
                            q: w[j]
                            for q, w in ci.items()
                            if q in ("series_n", "series_up", "series_low", "series_high")
                        },
                    )
                )
        if target in ("win", "access"):
            continue
        for method in ["counts", "post", "regional"] + (
            ["chain_counts", "chain_regional"] if target in ("plant", "convert") else []
        ):
            for cut in (0.4, 0.5, 0.65):
                sel = first(test & (p[method] >= cut), group)
                if not sel.any():
                    continue
                delay = m["delay"][sel]
                good = labels["plant"][sel]
                rows.append(
                    dict(
                        split=split,
                        task=target,
                        scope=f"first_{cut}",
                        model=method,
                        n=sel.sum(),
                        hits=y[sel].sum(),
                        rate=y[sel].mean(),
                        mean=p[method][sel].mean(),
                        delay=np.median(delay[good]) if good.any() else np.nan,
                        early=np.sum(good & (delay <= 5)),
                        plant=good.sum(),
                        T_won=labels["win"][sel].sum(),
                        support=labels["access"][sel].sum(),
                        median_hit_delay=np.median(delay[y[sel].astype(bool) & good])
                        if (y[sel].astype(bool) & good).any()
                        else np.nan,
                    )
                )
        if target == "convert":
            # First crossing by either model gives exactly matched clocks.
            direct = p["counts"]
            chain = p["chain_regional"]
            alerted = first(test & (np.maximum(direct, chain) >= 0.5), group)
            for key, scope in dict(
                either=test, added=direct < 0.5, lost=chain < 0.5, both=np.minimum(direct, chain) >= 0.5
            ).items():
                z = alerted & scope
                if not z.any():
                    continue
                v = frame.iloc[z]
                gain = (y[z] - direct[z]) ** 2 - (y[z] - chain[z]) ** 2
                ci = intervals(v, np.ones(len(v)) / len(v), gain[:, None]) if v.series.nunique() > 1 else {}
                rows.append(
                    dict(
                        split=split,
                        task=target,
                        scope=key,
                        base="counts",
                        model="chain_regional",
                        n=z.sum(),
                        hits=y[z].sum(),
                        gain=gain.mean(),
                        rate=y[z].mean(),
                        mean=chain[z].mean(),
                        ref_mean=direct[z].mean(),
                        **{k: v[0] for k, v in ci.items() if k in ("series_n", "series_low", "series_high")},
                    )
                )
        if split == "strict" and target == "convert":
            trigger = first(test & (p["chain_regional"] >= 0.5), group) & m["onset"]
            for success in (1, 0):
                cases = np.flatnonzero(trigger & (y == success))
                for b in cases[np.argsort((p["counts"] - p["chain_regional"])[cases])[:5]]:
                    f = frame.iloc[b]
                    print(
                        "case",
                        m["r"][b],
                        f.demo,
                        f["round"],
                        f.seconds,
                        "T",
                        m["holder"][b] + 1,
                        "&",
                        m["escort"][b] + 1,
                        "post/pre",
                        np.round([m["smoke_move"][b], m["smoke_old"][b]], 2),
                        "y",
                        int(y[b]),
                        "plant",
                        m["delay"][b],
                        "access",
                        labels["access"][b],
                        "win",
                        int(f.win),
                        "p",
                        np.round([p[z][b] for z in ("raw", "counts", "regional", "chain_counts", "chain_regional")], 3),
                    )


def main():
    frame, x, z, y, cv, m = build()
    print("rows", len(frame), "unobserved", m["missing"].sum(), flush=True)
    rows = []
    for split in SPLITS:
        mask, p = forecast(x, z, y, cv[split])
        path(x, z, y, cv[split], mask, p, m)
        assess(split, frame, mask, p, y, m, rows)
        print(split, mask.sum(), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "kornerupinecue.csv", index=False, float_format="%.9f")
    assert not out.duplicated(["split", "task", "scope", "base", "model"]).any()
    print(
        out.query(
            "scope=='all' and ((task=='convert' and model=='chain_regional' and "
            "(split=='strict' or base=='counts')) or "
            "(task=='control' and model=='post' and base=='counts'))"
        )[["split", "base", "model", "ref", "brier", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
