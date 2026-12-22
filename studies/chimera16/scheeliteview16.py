"""Scheelite. Who actually opens the defense after step activity?

At every preplant pause use a quiet focal CT j with a positive recent
step proxy and the nearest living CT i within 1200u, also quiet. Quiet
excludes firearm discharge, lost HP and sampled possible enemy sight in
the previous second. A teammate can be nearest to multiple focal CTs.

Primary: does i's coarse acoustic direction improve strict Brier over
both players' activity, step timing, j direction, both players' geometry
and projected opportunities for i initiating a clean fight? Initiate
requires i's first firearm discharge 1..5s ahead, strictly before j
shoots and before either takes gun HP or dies (same-tick impact fails).
Earlier shots/contacts and no event remain negatives. Tag requires that
opening and i dealing gun HP to ANY recent anonymous step source of j
before j takes gun HP, within five seconds of pause. Safe adds both CTs
surviving through five seconds. No claim of intent, denial or causality.

No source identities or unseen opponent positions as predictor inputs.
Use the Petalite opportunity features, shared team telemetry, public
counts, assumed sharing of anonymous cue histories. For possible steps
without a friendly overlap in each 125ms bin, emulate a coarse heard
sector from interpolated listener positions and yaw at emission. This
is a sensitivity bound, not a recording of hearing. Per bin OR together
directional flags, even for overlapping sources. Only labels use the
emitting slots. Prior uses an earlier second. Shifted rotates helper
timing by half a second within the last second.
Ref has the listener's sectors and both volumes. React interacts the helper's older half of reports with
subsequent turns and movement. Placebo uses overlapping reports instead.
Compact uses only clock, live counts, gap, coarse readiness, speed, reports
and direction (stronger shrinkage). Occupancy keeps all those except
direction, previous substitutes the prior second. Only focal and only helper keep a single
role's sectors. The interceptor label requires a tag with
neither CT dying nor j taking gun HP by five seconds. This endpoint
does not mean the shot prevented an otherwise certain injury. Missing step channels cannot furnish positive cues.

Rewind and current are timing sensitivity tests recomputing helper
sectors for the same emissions with yaw half a second earlier or at
the pause. Their inputs remain coarse, though this assumes an accurate
memory for the absolute bearing. Paired rows orient reciprocal nearest
CTs with only one front sector (within 45 degrees) in the last second.
Compare the front helper against the other as helper at the same clock.
Same source and single use retrospective emitter identity for audits,
never for eligibility of forecast or advice. Same bins matches counts. Farther and closer use
privileged source distances only as a post-hoc check for one source shared by
both, alive at the pause. These exclusions are never used in advice.
Caught means i first takes gun damage at +1..5s before j takes any and
before either fires. Helper death counts any i death by five seconds.
Adverse instead means j takes gun damage at +1..5 before i shoots.
Clean death requires a helper death by +5 with neither CT's firearm
discharge, incoming gun damage nor death before +1. Every horizon is
capped by the end of the round. Emitter death adds that a source of
the helper's own recent step proxy gets the kill (any weapon). Unpaid
adds that j records no gun HP on the killer in the following 1..128 ticks.
Friendly supply of this information is not assumed. These are labels. Quiet time before an event concerns
this pair only. Survivor labels are based on no recorded death.

All emitter-specific outcomes are retrospective scoring labels.
For a helper with no potential report the emitter death label must be
zero. Matched checks require both CTs to have reports. The after rows
compare the actual CT win rate in realized subsets against a held
pre-pause friendly state and motion estimate. Miss means no qualifying
early damage and late means no qualifying tag despite opening fire.
The matched once comparison uses the earliest sample where both CTs
are reciprocal nearest neighbors, ranking by smallest gap for ties.

Strict holds out teams, event and map. Teams allows the same map.
Maps holds only the map out. Refit by split. Paired intervals resample
series, holding predictions fixed. First call per round uses earliest
clock above threshold and highest forecast on ties. Retrospective
outcome breakdowns are descriptive. No conditioning on future contact
or response for a prospective alert.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast
from history16 import OUT, development
from petaliteview16 import build
from rotateroute16 import bootstrap
from sinhaliteview16 import events


def sectors(d, h, r, j, i):
    with np.load(OUT / "marshview-rhythm-local.npz") as f:
        loc = np.full((len(d), 10), -1)
        loc[f["r"], f["j"]] = np.arange(len(f["r"]))
        active = f["bits"].reshape(-1, 16)
    files = [OUT / "tideview_local" / f"{a}_{b}.npz" for a, b in d.groupby(["series", "demo"]).indices]
    assert len(files) == 83
    raw = np.vstack([np.load(p)["rows"] for p in files])
    # Only CTs in the selected sample, each evaluated once even where
    # acting as nearest helper for multiple other CTs at the same clock.
    idx = np.unique(np.r_[r * 10 + j, r * 10 + i])
    k, player = idx // 10, idx % 10
    lookup = np.full((len(d), 10), -1)
    lookup[k, player] = np.arange(len(k))
    valid = active[loc[k, player]]
    bits = np.zeros((len(k), 16, 4), bool)
    past = np.zeros_like(bits)
    now = np.zeros_like(bits)
    source = np.zeros((len(k), 5), bool)
    raw = raw[(raw[:, 1] < 5) & np.isin(raw[:, 0], k)]
    for slot in range(5, 10):
        e = raw[lookup[raw[:, 0].astype(int), slot] >= 0]
        s, who, age = e[:, :3].astype(int).T
        a = lookup[s, slot]
        bin_ = age // 8
        off = -1 - age // 32
        p = h[s, off, slot, :4]
        q = h[s, off - 1, slot, :4]
        z = (age % 32) / 32
        pos = p[:, :3] * (1 - z[:, None]) + q[:, :3] * z[:, None]
        yaw = p[:, 3] + ((q[:, 3] - p[:, 3] + 180) % 360 - 180) * z
        delta = e[:, 4:] - pos
        absolute = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
        bearing = absolute - yaw
        bearing = ((bearing + 45) % 360 // 90).astype(int)
        keep = valid[a, bin_] & (np.linalg.norm(delta, axis=1) <= e[:, 3])
        bits[a[keep], bin_[keep], bearing[keep]] = True
        # Sensitivity analysis only. Same reach and emission bearing,
        # but rerender sector categories with yaw 0.5s before emission
        # or at current clock. No later turn is observed.
        old = h[s, off - 2, slot, 3]
        oldyaw = q[:, 3] + ((old - q[:, 3] + 180) % 360 - 180) * z
        for tensor, heading in ((past, oldyaw), (now, h[s, -1, slot, 3])):
            sector = ((absolute - heading + 45) % 360 // 90).astype(int)
            tensor[a[keep], bin_[keep], sector[keep]] = True
        recent = keep & (age < 64)
        source[a[recent], who[recent]] = True
    np.testing.assert_array_equal(bits.any(2), valid)
    b, c = lookup[r, j], lookup[r, i]
    assert source[b].any(1).all()
    return bits[b], bits[c], source[b], past[c, :8], now[c, :8], source[c]


def outcomes(d, t, src):
    r, j, i = t["r"], t["j"], t["i"]
    key, tick, log = events(d)

    def lag(ev, col, slot, after=0):
        index = np.sort((ev[:, 0].astype(np.int64) * 10 + ev[:, col]) * 1000000 + ev[:, 1])
        at = (key[r] * 10 + slot) * 1000000 + tick[r]
        return np.minimum(9999, np.r_[index, 10**16][np.searchsorted(index, at + after + 1)] - at)

    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 5)]
    damage = log[(log[:, 5] == 0) & (log[:, 4] == 1) & (log[:, 6] > 0) & (log[:, 2] >= 0) & (log[:, 3] >= 0)]
    death = log[(log[:, 5] == 1) & (log[:, 3] >= 5)]
    incoming = damage[(damage[:, 2] < 5) & (damage[:, 3] >= 5)]
    outgoing = damage[(damage[:, 2] >= 5) & (damage[:, 3] < 5)]
    trigger = lag(shot, 2, i)
    own = lag(shot, 2, j)
    harm = lag(incoming, 3, j)
    np.testing.assert_array_equal(harm, t["lag"])
    hurt = lag(incoming, 3, i)
    end_i = lag(death, 3, i)
    end = np.minimum(lag(death, 3, j), end_i)
    hit = np.column_stack([lag(outgoing[outgoing[:, 3] == a], 2, i) for a in range(5)])
    link = np.where(src, hit, 9999).min(1)
    anyhit = hit.min(1)
    rival = np.column_stack([lag(incoming[incoming[:, 2] == a], 3, j) for a in range(5)])
    source_hit = np.where(src, rival, 9999).min(1)
    fired = (trigger >= 64) & (trigger <= 320)
    contact = np.minimum.reduce([harm, hurt, end])
    initiate = fired & (trigger < own) & (trigger < contact)
    tag = initiate & (link <= 320) & (link >= trigger) & (link < harm)
    hit_any = initiate & (anyhit <= 320) & (anyhit >= trigger) & (anyhit < harm)
    caught = (hurt >= 64) & (hurt <= 320) & (hurt < harm) & (hurt < trigger) & (hurt < own) & (hurt <= end)
    adverse = (harm >= 64) & (harm <= 320) & (harm < trigger)
    clean_death = (end_i <= 320) & (np.minimum.reduce([trigger, own, contact]) >= 64)
    # Outcome attribution only. Which CT dies to one of their own
    # possible step emitters? Does the other CT damage that killer?
    killed_by = np.column_stack([lag(death[death[:, 2] == who], 3, i) for who in range(5)]) == end_i[:, None]
    reply = np.column_stack([lag(outgoing[outgoing[:, 3] == who], 2, j, end_i) for who in range(5)])
    follow = np.where(killed_by, reply, 9999).min(1)
    emitter_death = clean_death & (killed_by & t["helper_src"]).any(1)
    unpaid = emitter_death & (follow > end_i + 128)
    t.update(
        follow=follow,
        end_i=end_i,
        trigger=trigger,
        own=own,
        incoming=harm,
        hurt=hurt,
        both=end > 320,
        link=link,
        emitter_hurt=source_hit <= 320,
        alive=t["death"] > 320,
    )
    return dict(
        fired=fired,
        initiate=initiate,
        hit_any=hit_any,
        tag=tag,
        safe=tag & (end > 320),
        interceptor=tag & (end > 320) & (harm > 320),
        adverse=adverse,
        caught=caught,
        emitter_death=emitter_death,
        unpaid=unpaid,
        helper_death=end_i <= 320,
        clean_death=clean_death,
        loss=end <= 320,
        win=d.win.to_numpy()[r] == 0,
    )


def prepare():
    d, t, x, forms, _ = build()
    use = t["quiet"] & (t["step"] > 0)
    t = {k: v[use] for k, v in t.items()}
    x = x[use]
    r, j, i = t["r"], t["j"], t["i"]
    h = development()[1]
    a, b, src, past, current, t["helper_src"] = sectors(d, h, r, j, i)
    np.testing.assert_array_equal(a[:, :8].any(2).sum(1), t["step"])
    np.testing.assert_array_equal(b[:, :8].any(2).sum(1), t["other"])

    def relative(k):
        v = h[r, -1, k, :3] - h[r, -2, k, :3]
        turn = (h[r, -1, k, 3] - h[r, -2, k, 3] + 180) % 360 - 180
        bearing = np.degrees(np.arctan2(v[:, 1], v[:, 0])) - h[r, -2, k, 3]
        return np.c_[
            np.sin(np.radians(turn)),
            np.cos(np.radians(bearing)) * (np.linalg.norm(v, axis=1) > 20),
            np.linalg.norm(v, axis=1) < 20,
        ]

    def timing(a, b):
        v = a.any(2)
        w = b.any(2)
        return np.column_stack(
            [term for z in (v, w, v & w) for term in (z[:, :4].sum(1) / 4, z[:, 4:].sum(1) / 4, z.any(1))]
        )

    def direction(v):
        front = v[:, :, 0]
        side = v[:, :, 1] | v[:, :, 3]
        back = v[:, :, 2]
        return np.column_stack([z.any(1) for z in (front, side, back)] + [z.sum(1) / 8 for z in (front, side, back)])

    def reaction(v, who):
        turn, drive, stop = relative(who).T
        shift = v[:, 4:, 1].any(1).astype(float) - v[:, 4:, 3].any(1)
        front = v[:, 4:, 0].any(1)
        return np.c_[shift * turn, front * drive, front * stop]

    recent = a[:, :8]
    helper = b[:, :8]
    t["front"] = helper[:, :, 0].any(1)
    t["sync"] = (recent.any(2) & helper.any(2)).any(1)
    t["past"] = past[:, :, 0].any(1)
    t["current"] = current[:, :, 0].any(1)
    t["other_front"] = recent[:, :, 0].any(1)
    t["src"] = src
    # Never features. Distance sensitivity for one common emitter.
    source = src.argmax(1)
    t["source_live"] = h[r, -1, source, 5] > 0
    t["range"] = np.linalg.norm(h[r, -1, i, :3] - h[r, -1, source, :3], axis=1)
    t["alone"] = src.sum(1) == 1
    np.testing.assert_array_equal(t["helper_src"].any(1), t["other"] > 0)
    t["symmetric"] = recent.any(2).sum(1) == helper.any(2).sum(1)

    def speed(k):
        return np.linalg.norm(h[r, -1, k, :3] - h[r, -2, k, :3], axis=1) / 125

    live = h[r, -1, :, 5] > 0
    t["still"] = (speed(i) < 0.3) & (speed(j) < 0.3)
    enter = np.c_[
        np.ones(len(r)),
        d.seconds.to_numpy()[r] / 100,
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        t["gap"] / 1000,
        t["ready"],
        t["shared"],
        speed(i),
        speed(j),
        t["gun"] > 0,
    ]
    blocks = [x]

    def add(v):
        start = sum(z.shape[1] for z in blocks)
        blocks.append(v)
        return np.arange(start, start + v.shape[1])

    z = add(timing(recent, helper))
    dx = add(direction(recent))
    dy = add(direction(helper))
    motion = add(np.c_[relative(i), relative(j)])
    ref = np.r_[forms["full"], motion]
    full = np.r_[ref, z, dx, dy]
    base = np.r_[add(enter), z]
    prior = add(direction(b[:, 8:]))

    # Keep the intercept unpenalized. Rescaling remaining columns by
    # one third multiplies the effective ridge penalty by nine.
    def shrink(indices):
        return np.r_[indices[:1], add(np.column_stack(blocks)[:, indices[1:]] / 3)]

    cols = dict(
        base=ref,
        time=np.r_[ref, z],
        ref=np.r_[ref, z, dx],
        full=full,
        prior=np.r_[ref, z, dx, prior],
        stale=np.r_[forms["stale"], motion, z, dx, dy],
        wrong=np.r_[forms["wrong"], motion, z, dx, dy],
        shifted=np.r_[ref, add(timing(recent, np.roll(helper, 4, axis=1))), dx, dy],
        react=np.r_[full, add(reaction(helper, i))],
        placebo=np.r_[full, add(reaction(helper[:, ::-1], i))],
        no_sound=np.r_[forms["basic"], motion],
        mean=base[:1],
        compact=shrink(np.r_[base, dx, dy]),
        occupancy=shrink(base),
        previous=shrink(np.r_[base, dx, prior]),
        rewind=shrink(np.r_[base, dx, add(direction(past))]),
        current=shrink(np.r_[base, dx, add(direction(current))]),
        only_focal=shrink(np.r_[base, dx]),
        only_helper=shrink(np.r_[base, dy]),
    )
    y = outcomes(d, t, src)
    print(len(r), len(np.unique(t["slot"])), d.series.iloc[r].nunique(), {k: int(v.sum()) for k, v in y.items()})
    return d, t, np.column_stack(blocks), cols, y


def evaluate(d, t, y, p, split, rows):
    r = t["r"]
    time = d.seconds.to_numpy()[r]
    ci = bootstrap(d, r)
    for label, truth in y.items():
        loss = {m: (v[label] - truth) ** 2 for m, v in p.items()}
        for name, v in p.items():
            if label not in ("initiate", "tag") and name not in ("full", "no_sound", "compact", "occupancy", "mean"):
                continue
            if split != "strict" and name not in ("full", "compact", "occupancy"):
                continue
            ref = {
                "full": "ref",
                "compact": "occupancy",
                "occupancy": "compact",
                "previous": "compact",
                "rewind": "compact",
                "current": "compact",
                "only_focal": "compact",
                "only_helper": "compact",
                "mean": "compact",
            }.get(name, "full")
            rows.append(
                dict(
                    split=split,
                    scope="score",
                    label=label,
                    model=name,
                    reference=ref,
                    n=len(r),
                    hits=truth.sum(),
                    rate=truth.mean(),
                    pred=v[label].mean(),
                    brier=loss[name].mean(),
                    **ci(loss[ref] - loss[name]),
                )
            )
    if split == "strict":
        # Account descriptively for public numbers, clock and equipment
        # via held baseline win odds. Outcomes do not identify causal benefits.
        for name, mask in dict(
            initiated=y["initiate"],
            tag=y["tag"],
            intercept=y["interceptor"],
            miss=y["initiate"] & ~y["hit_any"],
            caught=y["caught"],
            adverse=y["adverse"],
            safe=y["safe"],
            unpaid=y["unpaid"],
            late=y["initiate"] & ~y["tag"],
        ).items():
            pred = p["no_sound"]["win"][mask]
            won = y["win"][mask]
            rows.append(
                dict(
                    split=split,
                    scope="after",
                    label="win",
                    model=name,
                    n=mask.sum(),
                    hits=won.sum(),
                    pred=pred.mean(),
                    rate=won.mean(),
                    **bootstrap(d, r[mask])(won - pred),
                )
            )
    for name in ("full", "compact", "no_sound"):
        for label, cuts in dict(
            initiate=(0.1, 0.15, 0.2, 0.25),
            tag=(0.02, 0.04, 0.08),
            interceptor=(0.04, 0.06),
            adverse=(0.15, 0.2),
            clean_death=(0.1, 0.15),
            unpaid=(0.04, 0.06),
        ).items():
            for cut in cuts:
                if name != "compact" and (split != "strict" or label not in ("initiate", "tag")):
                    continue
                q = p[name][label]
                a = first(t["slot"], time, q, q >= cut)
                if len(a) < 10:
                    continue
                ok = a[y[label][a]]
                v = bootstrap(d, r[a])(y[label][a].astype(float))
                lead = t[
                    {
                        "tag": "link",
                        "interceptor": "link",
                        "initiate": "trigger",
                        "adverse": "incoming",
                        "clean_death": "end_i",
                        "unpaid": "end_i",
                    }[label]
                ]
                rows.append(
                    dict(
                        split=split,
                        scope="first",
                        label=label,
                        model=name,
                        n=len(a),
                        hits=len(ok),
                        rate=len(ok) / len(a),
                        pred=q[a].mean(),
                        cut=cut,
                        low=v["low"],
                        high=v["high"],
                        median=np.median(lead[ok]) / 64 if len(ok) else np.nan,
                        early=(t["trigger"][a] < 64).sum(),
                        hurt=(t["incoming"][a] <= 320).sum(),
                        initiated=y["initiate"][a].sum(),
                        linked=y["tag"][a].sum(),
                        clean_deaths=y["clean_death"][a].sum(),
                        unpaid=y["unpaid"][a].sum(),
                        safe=y["safe"][a].sum(),
                        intercept=y["interceptor"][a].sum(),
                        both=t["both"][a].sum(),
                        won=y["win"][a].sum(),
                    )
                )
                if split == "strict" and name == "compact" and label == "unpaid" and cut == 0.06 and len(ok):
                    k = ok[q[ok].argmax()]
                    z = d.iloc[r[k]]
                    print(
                        "danger alert",
                        z.demo,
                        z["round"],
                        z.seconds,
                        "helper/listener",
                        t["i"][k] - 4,
                        t["j"][k] - 4,
                        q[k],
                        t["front"][k],
                        t["trigger"][k],
                        t["own"][k],
                        t["hurt"][k],
                        t["end_i"][k],
                        y["win"][k],
                    )
                if split == "strict" and name == "compact" and label == "initiate" and cut == 0.2:
                    for m in [y["interceptor"], y["adverse"], y["initiate"] & ~y["hit_any"]]:
                        ids = a[m[a]]
                        if not len(ids):
                            continue
                        k = ids[q[ids].argmax()]
                        row = d.iloc[r[k]]
                        print(
                            row.demo,
                            row["round"],
                            row.seconds,
                            "CT listener/helper",
                            t["j"][k] - 4,
                            t["i"][k] - 4,
                            "q",
                            q[k],
                            "step",
                            t["step"][k],
                            t["other"][k],
                            "gap",
                            t["gap"][k],
                            "front",
                            t["front"][k],
                            "shot helper/listener",
                            t["trigger"][k],
                            t["own"][k],
                            "hurt",
                            t["incoming"][k],
                            "link",
                            t["link"][k],
                            "survive",
                            t["both"][k],
                            "win",
                            y["win"][k],
                        )


def audit(t, y, rows):
    a = t["r"] >= 0
    for name, m in dict(
        all=a,
        both=t["other"] > 0,
        alone=t["other"] == 0,
        aligned=t["front"],
        other=(t["other"] > 0) & ~t["front"],
        shared=t["sync"],
        separate=(t["other"] > 0) & ~t["sync"],
        kept=t["front"] & t["past"],
        new=t["front"] & ~t["past"],
        lost=~t["front"] & t["past"],
        turned=t["current"] & ~t["front"],
        away=t["front"] & ~t["current"],
        near=t["gap"] <= 500,
        far=t["gap"] > 500,
        ready=t["ready"],
        unready=~t["ready"],
        early=t["trigger"] < 64,
        initiative=y["initiate"],
        linked=y["tag"],
        adverse=y["adverse"],
    ).items():
        rows.append(
            dict(
                split="observed",
                scope="outcomes",
                label="initiate",
                model=name,
                n=m.sum(),
                hits=y["initiate"][m].sum(),
                rate=y["initiate"][m].mean(),
                hurt=(t["incoming"][m] <= 320).sum(),
                linked=y["tag"][m].sum(),
                safe=y["safe"][m].sum(),
                intercept=y["interceptor"][m].sum(),
                both=t["both"][m].sum(),
                won=y["win"][m].sum(),
                source_hurt=t["emitter_hurt"][m].sum(),
                any_hit=y["hit_any"][m].sum(),
                adverse=y["adverse"][m].sum(),
            )
        )


def matched(d, t, y, rows):
    r = t["r"]
    lookup = np.full((len(d), 10), -1)
    lookup[r, t["j"]] = np.arange(len(r))
    rev = lookup[r, t["i"]]
    mutual = (rev >= 0) & (t["i"][rev] == t["j"])
    np.testing.assert_array_equal(t["front"][mutual], t["other_front"][rev[mutual]])
    c = mutual & t["front"] & ~t["other_front"]
    same = (t["src"] == t["src"][rev]).all(1)
    single = c & same & t["alone"] & t["source_live"]
    ident = first(t["slot"], d.seconds.to_numpy()[r], -t["gap"], c)
    once = np.zeros(len(r), bool)
    once[ident] = True
    for scope, m in dict(
        all=c,
        once=once,
        farther=single & (t["range"] > t["range"][rev]),
        closer=single & (t["range"] < t["range"][rev]),
        same_source=c & same,
        single=c & same & t["alone"],
        same_bins=c & t["symmetric"],
        ready=c & t["ready"] & t["ready"][rev],
        still=c & t["still"],
        previous=c & t["past"] & ~t["past"][rev],
        changed=c & ~t["past"] & ~t["past"][rev],
    ).items():
        a = np.flatnonzero(m)
        if len(a) < 25:
            continue
        u = rev[a]
        if scope == "once":
            episodes = a[y["unpaid"][a] & ~y["win"][a]]
            for k in episodes[:2]:
                z = d.iloc[r[k]]
                print(
                    "front loss",
                    z.demo,
                    z["round"],
                    z.seconds,
                    "helper/listener",
                    t["i"][k] - 4,
                    t["j"][k] - 4,
                    "steps",
                    t["other"][k],
                    t["step"][k],
                    "gap",
                    t["gap"][k],
                    "ready",
                    t["ready"][k],
                    t["ready"][rev[k]],
                    "first shots",
                    t["trigger"][k],
                    t["own"][k],
                    "first hit",
                    t["hurt"][k],
                    "death",
                    t["end_i"][k],
                    "reply",
                    t["follow"][k],
                )
        ci = bootstrap(d, r[a])
        for label in (
            "initiate",
            "tag",
            "interceptor",
            "caught",
            "helper_death",
            "clean_death",
            "emitter_death",
            "unpaid",
        ):
            v = y[label].astype(float)
            rows.append(
                dict(
                    split="matched",
                    scope=scope,
                    label=label,
                    model="front",
                    reference="other",
                    n=len(a),
                    hits=v[a].sum(),
                    rate=v[a].mean(),
                    other=v[u].sum(),
                    other_rate=v[u].mean(),
                    **ci(v[a] - v[u]),
                )
            )


def main():
    d, t, x, f, y = prepare()
    rows = []
    audit(t, y, rows)
    matched(d, t, y, rows)
    for split, p in forecast(d, t, x, f, y):
        evaluate(d, t, y, p, split, rows)
    pd.DataFrame(rows).to_csv(OUT / "scheeliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
