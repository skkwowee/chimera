"""Petalite. Will the nearest defender cover the player at risk?

All live preplant CTs with a live nearest teammate within 1200 units.
Strict primary is Brier improvement on unprotected harm with current
step reports assigned to the correct player instead of only pair totals,
holding friendly movement, sight, readiness and projected cover fixed.
Pressure requires first opposing gun HP loss at +64..320 ticks, unique
attacker. Unprotected requires pressure and no gun HP dealt by this
specific helper to that attacker from the pause through two seconds
after impact. It need not imply other CTs did nothing. Earlier hits,
ties, no harm or shortened rounds remain in the denominator. No future
conditions for model inputs. Dead counts any anchor death within two
seconds of a qualifying hit. No causal or player perception claims.

Quiet excludes gunfire, lost HP and potential sight by either CT in
the preceding second (sampled). Pulse is quiet plus one or more
possible step bins at the focal CT. Local reports are anonymous 125ms
bins in the last second with friendly overlaps suppressed (Marshview,
Sinhalite). Missing step streams act as silence. Enemy alive counts
are public. Shared rays use static geometry, ignoring temporary smoke.
Ready is only weapon, positive clip, no reload or current flash proxy.

The conditional fits train on pressured CTs in each training fold,
predict every held row and multiply by predicted pressure to make a
prospective forecast. The conditional scores alone describe only the
realized pressure subset. Retrospective screen checks at 0 and +1s to
+5s every half second require a half second head start. Missing later
snapshots cannot establish an absence of sight. Strict excludes both
teams, event and map, teams excludes teams and event, maps excludes map.
Series resampling treats predictions as fixed, without multiplicity
correction.

The matched comparison uses the same clock and reciprocal nearest CT pair.
Only one CT has a step cue in the last second. Old uses the prior second
among pairs without a new cue. Signed differences are listener minus
partner. Clean excludes discharges by the pair within 63 ticks of pause
from positive labels only. Arrival models forecast a recorded entry within
500 in the next three seconds among pairs currently farther apart. If no
next snapshot, the label is 0. Verified rows separately score the same
predictions where the entire tracking interval is recorded. Reach is retrospective among quiet pulse pairs
starting >500 units apart and observed through the next sample. The budget
is a hypothetical straight path to 500 units from a stationary listener
at 225 units/s with half a second to spare. Near early uses actual sampled
positions within 500 with that head start. Neither establishes line of fire.
On recorded entries, the helper-led breakdown requires the helper's
projected displacement along the original pair axis to exceed both 50
units and the corresponding listener displacement. It is a retrospective
classification, irrespective of route, tactical intent or who saw whom.
Basic uses state and pose change, full adds projected lanes and reports.
Ref pools the pair's step bins, symmetric adds their unlabeled average
features and assigned identifies the focal CT's share too. Swap replaces
that CT's step with the helper's while retaining totals, so listener
information may be reconstructed. Lag shifts back one second. Stale
drops the latest half-second movement. Wrong replaces that movement with
the next closest CT where one exists.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from exactbridge16 import partners
from foxgloveview16 import matrix
from history16 import OUT, development
from rotateroute16 import bootstrap
from sinhaliteview16 import events, sound
from varisciteview16 import ridge


def upcoming(d, h, t, key, tick, log, screens):
    r, i, j = t["r"], t["i"], t["j"]
    hp = log[(log[:, 5] == 0) & (log[:, 4] == 1) & (log[:, 6] > 0) & (log[:, 2] >= 0) & (log[:, 3] >= 0)]

    def next_event(when, source, slot, from_time=1):
        absolute = np.sort((when[:, 0] * 10 + source) * 1000000 + when[:, 1])
        now = (key[r] * 10 + slot) * 1000000 + tick[r]
        return np.minimum(9999, np.r_[absolute, 10**15][np.searchsorted(absolute, now + from_time)] - now)

    hit = np.full((len(r), 5), 9999)
    for slot in range(5):
        attack = hp[(hp[:, 2] == slot) & (hp[:, 3] >= 5)]
        hit[:, slot] = next_event(attack, attack[:, 3], j)
    lag = hit.min(1)
    src = hit.argmin(1)
    tied = (hit == lag[:, None]).sum(1) > 1
    pressure = (lag >= 64) & (lag <= 320) & ~tied
    pre = np.full(len(r), 9999)
    response = pre.copy()
    for slot in range(5):
        damage = hp[(hp[:, 2] >= 5) & (hp[:, 3] == slot)]
        m = src == slot
        pre[m] = next_event(damage, damage[:, 2], i)[m]
        response[m] = next_event(damage, damage[:, 2], i, lag)[m]
    death = log[(log[:, 5] == 1) & (log[:, 3] >= 5)]
    end = next_event(death, death[:, 3], j)
    live = next_event(death, death[:, 3], i)
    help_ = pressure & (pre <= lag + 128)
    answer = pressure & (response <= lag + 128)
    early = pressure & (pre < lag)
    assert np.array_equal(help_, answer | early)
    dead = pressure & (end <= lag + 128)
    # Retrospective timing only. Anchor HP and attacker identity never
    # used to choose the helper, clock, site or any model input.
    keys = ["series", "demo", "round", "seconds"]
    frame = d.iloc[r][keys].copy()
    frame.seconds += 5
    b = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(frame))
    valid = b >= 0
    b = np.where(valid, b, r)
    np.testing.assert_array_equal(h[b[valid], -11], h[r[valid], -1])
    later = np.arange(64, 321, 32)

    def look(who):
        visible = screens[b, :, who, src] & valid[:, None]
        now = screens[r, -1, who, src]
        return np.minimum(np.where(now, 0, 9999), np.where(visible, later, 9999).min(1))

    seen = look(i)
    peek = look(j)
    v = h[b, -9:, i]
    u = h[b, -9:, j]
    prox = norm(v[:, :, :3] - u[:, :, :3])
    paired = (v[:, :, 5] > 0) & (u[:, :, 5] > 0)
    close = ((prox <= 500) & paired & (later < lag[:, None])).any(1) & valid
    d0 = t["gap"]
    close |= d0 <= 500
    # First observed entry into 500 units, with both players still alive.
    arrival = np.where(d0 <= 500, 0, np.where((prox <= 500) & paired & valid[:, None], later, 9999).min(1))
    t["arrival"] = arrival
    axis = (h[r, -1, j, :3] - h[r, -1, i, :3]) / d0.clip(min=1)[:, None]
    ix = np.arange(len(r))
    step = ((arrival - 64) // 32).clip(0, 8)
    drive = ((v[ix, step, :3] - h[r, -1, i, :3]) * axis).sum(1)
    retreat = ((h[r, -1, j, :3] - u[ix, step, :3]) * axis).sum(1)
    t["drive"] = (drive > 50) & (drive > retreat)
    t["retreat"] = (retreat > 50) & (retreat > drive)
    t["projection"] = drive
    t["anchor"] = retreat
    t["near_early"] = arrival <= lag - 32
    # A 225u/s straight-line sensitivity if listener holds still.
    t["budget"] = (d0 - 500).clip(min=0) / 225 <= lag / 64 - 0.5
    shot = log[(log[:, 5] == 2) & (log[:, 4] == 1) & (log[:, 2] >= 5)]
    nofire = (next_event(shot, shot[:, 2], i) >= 64) & (next_event(shot, shot[:, 2], j) >= 64)
    screen = pressure & (seen <= lag - 32)
    t.update(
        lag=lag,
        seen=seen,
        peek=peek,
        valid=valid,
        reply=pre,
        survive=live > lag,
        close=close,
        death=end,
        shot=pressure & (response <= lag + 128),
    )
    return dict(
        pressure=pressure,
        clean=pressure & ~help_ & nofire,
        help=help_,
        unprotected=pressure & ~help_,
        dead=dead,
        unanswered_death=dead & ~help_,
        early=early,
        answer=answer,
        screen=screen,
        intact=help_ & ~dead,
        win=d.win.to_numpy()[r] == 0,
    )


def build():
    d, h = development()[:2]
    with np.load(OUT / "jettyview-rays-local.npz") as z:
        r, i, j = z["r"], z["i"], z["j"]
        mask = (j >= 5) & (norm(h[r, -1, j, :3] - h[r, -1, i, :3]) <= 1200)
        r, i, j, ray = [v[mask] for v in (r, i, j, z["x"].astype(float))]
    assert not h[r, -1, :, 13].any()
    assert (h[r, -1, j, 5] > 0).all() and (h[r, -1, i, 5] > 0).all()
    assert np.unique(r * 10 + j).size == len(r)
    assert (i >= 5).all() and (j != i).all()
    pos = h[r, -1]
    live = pos[:, :, 5] > 0
    friends = live & (np.arange(10) >= 5)
    m = friends & (np.arange(10) != j[:, None])
    seq = np.arange(len(r))
    distance = norm(pos[:, :, :3] - pos[seq, j, None, :3])
    gap = distance[seq, i]
    np.testing.assert_allclose(np.where(m, distance, np.inf).min(1), gap)
    alt = np.where(friends & (np.arange(10) != i[:, None]) & (np.arange(10) != j[:, None]), distance, np.inf).argmin(1)
    alt = np.where(friends.sum(1) > 2, alt, i)
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        loc = np.full((len(d), 10), -1)
        loc[z["r"], z["j"]] = np.arange(len(z["r"]))
        assert (loc[r][friends] >= 0).all()
        steps = z["bits"][loc[r]].reshape(len(r), 10, 2, 8).sum(3) * friends[:, :, None]
    key, tick, log = events(d)
    gun = sound(d, key, tick, log)[r]
    gun = np.pad(gun, ((0, 0), (5, 0), (0, 0))) * friends[:, :, None]
    with np.load(OUT / "pastview-local.npz") as z:
        screens = z["possible"]
        view = screens[r, -3:, :, :5].any((1, 3))
        flash = z["flash"][r, -1] > 0
    with np.load(OUT / "fireclock-local.npz") as z:
        fired = z["counts"][r, -2:].sum(1) > 0
    item, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    armed = (item >= 4) & (ammo > 0) & (reload == 0)
    lost = h[r, -3, :, 5] > pos[:, :, 5]
    quiet = ~(lost | view | fired)
    clock = d.seconds.to_numpy()[r] / 100

    def own(who):
        return np.c_[
            pos[seq, who, 5] / 100,
            pos[seq, who, 7] / 5000,
            pos[seq, who, 10],
            pos[seq, who, 11],
            flash[seq, who],
            view[seq, who],
            fired[seq, who],
            lost[seq, who],
            armed[seq, who],
            reload[seq, who],
            ammo[seq, who].clip(0, 30) / 30,
        ]

    def heading(u, v, age):
        start = h[r, -2 - age, u, :3]
        end = h[r, -1 - age, u, :3]
        move = end - start
        dest = h[r, -1 - age, v, :3] - end
        aim = np.arctan2(dest[:, 1], dest[:, 0]) - np.deg2rad(h[r, -1 - age, u, 3])
        return np.c_[
            norm(move) / 125,
            norm(move) < 20,
            (move * dest).sum(1) / (125 * norm(dest).clip(min=1)),
            np.cos(aim),
            np.cos(np.deg2rad(h[r, -1 - age, u, 3] - h[r, -2 - age, u, 3])),
        ]

    def movement(age, peer):
        return np.c_[
            heading(j, peer, age),
            heading(peer, j, age),
            np.cos(np.deg2rad(h[r, -1 - age, j, 3] - h[r, -1 - age, peer, 3])),
        ]

    def cue(v, who, age=0):
        return np.c_[np.log1p(v[seq, who, age]), v[seq, who, age] > 0]

    def total(v):
        return np.c_[np.log1p(v[seq, j, 0] + v[seq, i, 0]), np.log1p(v.sum(1)), (v[:, :, 0] > 0).sum(1)]

    state = np.c_[
        np.ones(len(r)),
        clock,
        clock**2,
        clock > 0.5,
        clock > 0.8,
        friends.sum(1),
        live[:, :5].sum(1),
        gap / 1000,
        np.exp(-gap / 350),
        gap < 500,
        own(j),
        own(i),
        (view & friends).sum(1),
        (fired & friends).sum(1),
        (lost & friends).sum(1),
        (np.exp(-distance / 400) * m).sum(1),
    ]

    def zones(w):
        return np.c_[np.log1p(w), w > 0]

    lanes = zones(ray[:, 0, :4])
    shared = zones(ray[:, 0, 4])
    opposite = zones(ray[:, 0, 5])

    def assignment(v):
        return np.c_[v, v * np.log1p(ray[:, 0, 2, None]), v * (gap[:, None] / 1000), v * clock[:, None]]

    s = cue(steps, j)
    ready = armed[seq, i] & ~flash[seq, i]
    blocks = dict(
        state=state,
        path=movement(0, i),
        last=movement(1, i),
        peer=movement(0, alt),
        group=np.c_[total(gun), total(steps)],
        lanes=lanes,
        shared=shared,
        opposite=opposite,
        project=zones(ray[:, 2, :5]),
        reverse=zones(ray[:, 3, :5]),
        step=assignment(s),
        swap=assignment(cue(steps, i)),
        lag=assignment(cue(steps, j, 1)),
        gun=cue(gun, j),
        ally=cue(gun, i),
        saturated=np.c_[s * ready[:, None], s * view[seq, j, None], s * fired[seq, j, None]],
    )
    base = "state path last group lanes shared project"
    full = base + " gun ally step"
    forms = dict(
        basic="state path last",
        pooled=base,
        ref=base + " gun ally",
        step=base + " step",
        full=full,
        swap=base + " gun ally swap",
        lag=base + " gun ally lag",
        static=full.replace("path last ", ""),
        stale=full.replace("path ", ""),
        wrong=full.replace("path ", "peer "),
        reversed=full.replace("project", "reverse"),
        mirror=full.replace("shared", "opposite"),
        interaction=full + " saturated",
    )
    blocks["dist"] = np.c_[np.ones(len(r)), gap / 1000, np.exp(-gap / 350), gap < 500]
    blocks["unordered"] = assignment((s + cue(steps, i)) / 2)
    forms.update(
        dist="dist",
        status="state",
        symmetric=base + " gun ally unordered",
        assigned=base + " gun ally unordered step",
        norays="state path last group gun ally step",
    )
    x, f = matrix(blocks, forms)
    t = dict(
        r=r,
        i=i,
        j=j,
        gap=gap,
        slot=key[r],
        step=steps[seq, j, 0],
        other=steps[seq, i, 0],
        gun=gun[seq, j, 0],
        quiet=quiet[seq, i] & quiet[seq, j],
        previous=steps[seq, j, 1],
        prior_other=steps[seq, i, 1],
        ready=ready,
        shared=ray[:, 0, 4] > 0,
    )
    y = upcoming(d, h, t, key, tick, log, screens)
    print("clocks, rounds, series", len(r), len(np.unique(key[r])), d.series.iloc[r].nunique())
    print("targets", {a: int(v.sum()) for a, v in y.items()})
    return d, t, x, f, y


def score(d, t, y, p, split, rows):
    r = t["r"]
    tick = d.seconds.to_numpy()[r]
    clean = t["quiet"] & (t["step"] > 0)
    for part, mask in dict(all=r >= 0, quiet=t["quiet"], pulse=clean, near=clean & (t["gap"] <= 550)).items():
        if split != "strict" and part not in ("all", "pulse"):
            continue
        ci = bootstrap(d, r[mask])
        for label, truth in y.items():
            if part != "all" and label not in ("pressure", "unprotected", "help"):
                continue
            loss = {name: (model[label][mask] - truth[mask]) ** 2 for name, model in p.items()}
            for name, model in p.items():
                if part != "all" and name not in ("full", "ref", "swap", "lag"):
                    continue
                if label not in ("unprotected", "help", "screen") and name not in (
                    "basic",
                    "ref",
                    "pooled",
                    "full",
                    "interaction",
                    "step",
                ):
                    continue
                ref = dict(full="ref", assigned="symmetric").get(name, "full")
                rows.append(
                    dict(
                        split=split,
                        scope=part,
                        label=label,
                        model=name,
                        reference=ref,
                        n=mask.sum(),
                        rate=truth[mask].mean(),
                        pred=model[label][mask].mean(),
                        brier=loss[name].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )
    for part, mask in dict(all=r >= 0, quiet=t["quiet"]).items():
        for model in ("ref", "full"):
            for cut in (0.15, 0.25, 0.35):
                q = p[model]["unprotected"]
                a = first(t["slot"], tick, q, mask & (q >= cut))
                if len(a) < 15:
                    continue
                ok = a[y["unprotected"][a]]
                ci = bootstrap(d, r[a])(y["unprotected"][a].astype(float))
                rows.append(
                    dict(
                        split=split,
                        scope="first_" + part,
                        label="unprotected",
                        model=model,
                        cut=cut,
                        n=len(a),
                        hits=len(ok),
                        rate=len(ok) / len(a),
                        pred=q[a].mean(),
                        low=ci["low"],
                        high=ci["high"],
                        lead=np.median(t["lag"][ok]) / 64,
                        early=(t["lag"][a] < 64).sum(),
                        help=y["help"][a].sum(),
                        screen=y["screen"][a].sum(),
                        dead=y["dead"][a].sum(),
                        won=y["win"][a].sum(),
                        steps=(t["step"][a] > 0).sum(),
                        clean=y["clean"][a].sum(),
                    )
                )
                if split == "strict" and part == "quiet" and model == "full" and cut == 0.15:
                    ids = a[y["answer"][a] & ~y["early"][a] & y["intact"][a] & y["win"][a]]
                    if len(ids):
                        idx = ids[q[ids].argmax()]
                        z = d.iloc[r[idx]]
                        print(
                            "response",
                            z.demo,
                            z["round"],
                            z.seconds,
                            t["j"][idx] - 4,
                            t["i"][idx] - 4,
                            q[idx],
                            t["gap"][idx],
                            t["step"][idx],
                            t["other"][idx],
                            t["lag"][idx],
                            t["reply"][idx],
                            t["arrival"][idx],
                            t["seen"][idx],
                        )
                if split == "strict" and part == "quiet" and model == "full" and cut == 0.25:
                    for keep in (y["unprotected"][a] & y["dead"][a], y["help"][a], t["lag"][a] > 320):
                        ids = a[keep & (t["step"][a] > 0)]
                        if not len(ids):
                            continue
                        idx = ids[q[ids].argmax()]
                        z = d.iloc[r[idx]]
                        print(
                            z.demo,
                            z["round"],
                            z.seconds,
                            "CT",
                            t["j"][idx] - 4,
                            t["i"][idx] - 4,
                            "prob",
                            q[idx],
                            p["ref"]["unprotected"][idx],
                            "gap",
                            t["gap"][idx],
                            "step",
                            t["step"][idx],
                            t["other"][idx],
                            "hurt/screen/answer",
                            t["lag"][idx],
                            t["seen"][idx],
                            t["reply"][idx],
                            "held",
                            t["ready"][idx],
                            t["shared"][idx],
                            "won",
                            y["win"][idx],
                        )


def audit(d, t, y, rows):
    r = t["r"]
    for part, scope in dict(
        all=r >= 0, quiet=t["quiet"], pulse=t["quiet"] & (t["step"] > 0), silent=t["quiet"] & (t["step"] == 0)
    ).items():
        for name, flag in dict(
            all=r >= 0,
            near=t["gap"] <= 500,
            both=t["other"] > 0,
            alone=t["other"] == 0,
            armed=t["ready"],
            zone=t["shared"],
            far=t["gap"] > 500,
            verified=t["valid"],
            early_screen=t["valid"] & y["screen"],
            no_screen=t["valid"] & ~y["screen"],
            unarmed=~t["ready"],
        ).items():
            a = scope & flag
            h = a & y["pressure"]
            if not h.any():
                continue
            rows.append(
                dict(
                    split="observed",
                    scope=part,
                    label="pressure",
                    model=name,
                    n=a.sum(),
                    hits=h.sum(),
                    rate=h.sum() / a.sum(),
                    lead=np.median(t["lag"][h]) / 64,
                    screen=y["screen"][h].sum(),
                    close=t["close"][h].sum(),
                    help=y["help"][h].sum(),
                    early=y["early"][h].sum(),
                    dead=y["dead"][h].sum(),
                    intact=y["intact"][h].sum(),
                    won=y["win"][h].sum(),
                    missing=(~t["valid"][h]).sum(),
                )
            )
    far = t["quiet"] & (t["step"] > 0) & (t["gap"] > 500) & t["valid"] & y["pressure"]
    for label, m in dict(
        overall=far,
        possible=far & t["budget"],
        tight=far & ~t["budget"],
        arrived=far & t["near_early"],
        away=far & ~t["near_early"],
        helper=far & t["near_early"] & t["drive"],
        listener=far & t["near_early"] & t["retreat"],
    ).items():
        if not m.any():
            continue
        rows.append(
            dict(
                split="observed",
                scope="reach",
                model=label,
                label="help",
                n=m.sum(),
                rate=y["help"][m].mean(),
                help=y["help"][m].sum(),
                early=y["early"][m].sum(),
                lead=np.median(t["lag"][m]) / 64,
                screen=y["screen"][m].sum(),
                close=t["near_early"][m].sum(),
                answer=y["answer"][m].sum(),
                intact=y["intact"][m].sum(),
                dead=y["dead"][m].sum(),
                won=y["win"][m].sum(),
            )
        )
    lookup = np.full((len(d), 10), -1)
    lookup[r, t["j"]] = np.arange(len(r))
    rev = lookup[r, t["i"]]
    mutual = (rev >= 0) & (t["i"][rev] == t["j"]) & t["quiet"]
    current = (t["step"] > 0) & (t["other"] == 0)
    old = (t["previous"] > 0) & (t["prior_other"] == 0) & (t["step"] == 0) & (t["other"] == 0)
    for part, mask in dict(
        now=current, near=current & (t["gap"] <= 500), far=current & (t["gap"] > 500), old=old
    ).items():
        own = np.flatnonzero(mask & mutual)
        pair = rev[own]
        ci = bootstrap(d, r[own])
        for label in ("pressure", "unprotected", "clean", "dead", "help"):
            v = y[label].astype(float)
            rows.append(
                dict(
                    split="observed",
                    scope="matched",
                    model=part,
                    label=label,
                    n=len(own),
                    rate=v[own].mean(),
                    partner_rate=v[pair].mean(),
                    hits=v[own].sum(),
                    partner_hits=v[pair].sum(),
                    **ci(v[own] - v[pair]),
                )
            )


def conditional(d, t, x, f, y, rows):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    maps = d["map"].to_numpy()[r[idx]]
    folds = dict(
        strict=list(partners(d, r[idx], 0, "both", True)),
        teams=list(partners(d, r[idx], 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    a = y["pressure"]
    labels = ["help", "answer", "intact", "dead", "win"]
    target = np.column_stack([y[k] for k in labels]).astype(float)
    models = ["dist", "status", "basic", "norays", "ref", "full", "stale", "wrong", "mirror", "reversed", "swap", "lag"]
    q = {k: ridge(x[:, f[k]], target, a, g, folds, 75, True) for k in models}
    ci = bootstrap(d, r[a])
    for split in folds:
        for j, label in enumerate(labels):
            pred = {k: v[split][a, j].clip(0, 1) for k, v in q.items()}
            loss = {k: (v - y[label][a]) ** 2 for k, v in pred.items()}
            for k, v in pred.items():
                if split != "strict" and k not in ("dist", "basic", "full"):
                    continue
                ref = "basic" if k == "full" else "full"
                rows.append(
                    dict(
                        split=split,
                        scope="given_pressure",
                        label=label,
                        model=k,
                        reference=ref,
                        n=a.sum(),
                        rate=y[label][a].mean(),
                        pred=v.mean(),
                        brier=loss[k].mean(),
                        **ci(loss[ref] - loss[k]),
                    )
                )
    return q


def arrival(d, t, x, f, y, rows):
    # Actual motion vs backward-looking projections, only currently
    # distant pairs. Training eligibility uses only current distance.
    r = t["r"]
    idx = np.flatnonzero(t["gap"] > 500)
    observed = t["arrival"] <= 192
    targets = {"arrival": observed[idx], "helper_entry": observed[idx] & t["drive"][idx]}
    models = [
        "dist",
        "status",
        "basic",
        "ref",
        "full",
        "wrong",
        "stale",
        "static",
        "lag",
        "swap",
        "symmetric",
        "assigned",
    ]
    for split, p in forecast(d, {"r": r[idx]}, x[idx], {k: f[k] for k in models}, targets):
        for scope, part in dict(recorded=r >= 0, verified=t["valid"], quiet_pulse=t["quiet"] & (t["step"] > 0)).items():
            if split != "strict" and scope == "verified":
                continue
            mask = part[idx]
            test = idx[mask]
            ci = bootstrap(d, r[test])
            loss = {k: (v["arrival"][mask] - observed[test]) ** 2 for k, v in p.items()}
            for model in models:
                ref = dict(full="ref", assigned="symmetric").get(model, "full")
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        label="arrival",
                        model=model,
                        reference=ref,
                        n=len(test),
                        rate=observed[test].mean(),
                        pred=p[model]["arrival"][mask].mean(),
                        brier=loss[model].mean(),
                        **ci(loss[ref] - loss[model]),
                    )
                )
            if scope != "verified":
                label = "helper_entry"
                truth = targets[label][mask]
                err = {k: (v[label][mask] - truth) ** 2 for k, v in p.items()}
                for model in models:
                    ref = dict(full="ref", assigned="symmetric").get(model, "full")
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            label=label,
                            model=model,
                            reference=ref,
                            n=len(test),
                            rate=truth.mean(),
                            pred=p[model][label][mask].mean(),
                            brier=err[model].mean(),
                            **ci(err[ref] - err[model]),
                        )
                    )
            if split == "strict" and scope == "quiet_pulse":
                for rule, flag in dict(
                    less=p["full"]["arrival"][mask] < 0.2, more=p["full"]["arrival"][mask] >= 0.2
                ).items():
                    ident = test[flag]
                    injured = ident[y["pressure"][ident]]
                    rows.append(
                        dict(
                            split=split,
                            scope="arrival_calls",
                            model=rule,
                            label="arrival",
                            n=len(ident),
                            rate=observed[ident].mean(),
                            pred=p["full"]["arrival"][mask][flag].mean(),
                            hits=len(injured),
                            close=t["near_early"][injured].sum(),
                            screen=y["screen"][injured].sum(),
                            help=y["help"][injured].sum(),
                            intact=y["intact"][injured].sum(),
                            won=y["win"][injured].sum(),
                        )
                    )
                    if rule == "more":
                        examples = injured[t["near_early"][injured] & y["answer"][injured] & ~y["early"][injured]]
                        for i in examples[:3]:
                            z = d.iloc[r[i]]
                            print(
                                "entry",
                                z.demo,
                                z["round"],
                                z.seconds,
                                t["j"][i] - 4,
                                t["i"][i] - 4,
                                t["gap"][i],
                                t["step"][i],
                                t["other"][i],
                                t["arrival"][i],
                                t["seen"][i],
                                t["lag"][i],
                                t["reply"][i],
                                t["death"][i],
                                y["win"][i],
                                t["projection"][i],
                                t["anchor"][i],
                            )


def main():
    d, t, x, f, y = build()
    rows = []
    audit(d, t, y, rows)
    arrival(d, t, x, f, y, rows)
    q = conditional(d, t, x, f, y, rows)
    ci = bootstrap(d, t["r"])
    for split, p in forecast(d, t, x, f, y):
        score(d, t, y, p, split, rows)
        for k in ("dist", "basic", "full"):
            v = p["full"]["pressure"] * (1 - q[k][split][:, 0].clip(0, 1))
            truth = y["unprotected"]
            loss = (v - truth) ** 2
            ref = (p["full"]["unprotected"] - truth) ** 2
            rows.append(
                dict(
                    split=split,
                    scope="joint",
                    label="unprotected",
                    model=k,
                    reference="full_direct",
                    n=len(v),
                    rate=truth.mean(),
                    pred=v.mean(),
                    brier=loss.mean(),
                    **ci(ref - loss),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "petaliteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
