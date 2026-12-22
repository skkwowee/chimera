"""Garnet. Does an early turn put an unseen emitter in the future field of view?

Fixed primary: first lateral report per Feldspar listener after the
team's +32 tick no-screen landmark. Restart the clock 24 ticks after
the report bin, requiring no interim personal estimated sight, gun
discharge or opposing firearm damage to/from that player, still alive
in an active round. Compare the player's NEW yaw held constant to their
pre-turn yaw on each subsequent replay line, through tick +64 after
the bin. Count whether a report source would enter the horizontal
20-degree half-angle on a clear line (static wall, smoke, vertical
and horizontal viewport, flash, scope) at least once. Count fully
blocked, short, no-turn and no-action sequences as zeros.

This is a replay diagnostic, not a simulated behavioral intervention.
Both orientations use identical realized movements and other states.
All opponent metadata and future positions are scoring labels only.
Clock offsets in ticks at 64 Hz; all screen and movement samples 8 Hz.
First report means first eligible during ticks 32..64 following a gun
kill, not necessarily preceded by silence. See Feldspar for filters,
including a sole lateral quadrant relative to the last pre-bin yaw,
no personal discharge for 32 ticks, no estimated team screen after
the initial anchor through cue and unchanged roster until then.
Fresh additionally needs the preceding 24 ticks free of both proxies.
Step and gun use approximate 1100/2000 unit radii respectively, no
self, suppress within-bin in-range friendly contamination. No claim
about actual hearing. During the 24 tick update, personal eligibility
does not require other players to stay silent, alive or unseen.

Primary narrow uses the recorded scope and pitch with the indicated
yaw. Sensitivities include fixing scope and pitch as of update, using
the full viewport, looking only before personal firearm exchange, and
restricting to other opponents. Prior projects the last 24 tick yaw
change forward. Peer substitutes the concurrent change of another
friendly player. Geometry gain is updated minus reference coverage;
extra and lost are the paired discordances. Actual replays the real
yaw on every frame. Non-source openings help diagnose whether this
merely reflects general map orientation. The review rows condition on
a future clear line and are retrospective only.

Forecasts use no unseen positions, emitter ID or subsequent sight.
Motion refreshes pose and friendly activity; timing adds unsigned
possible reports during update; aligned interacts original bearing
with yaw and lateral changes; actor adds post-bin report quadrants.
World adds frozen and projected static probes from the listener at
update plus prior motion and bearing controls. World_align adds the
same interactions as aligned. World_peer uses a teammate's cue, while
world_pre uses pre-update motion. Slices use held first-observer scores
only for named and an all-player silence label only for silent_team.

Contact is any firearm HP to or from a source through +192 ticks from
report (2.625s from update); same_safe requires outgoing HP to a source
and no death through that endpoint or earlier round end. Single_safe
also precludes taking HP from a source. Alt_safe uses another rival.
Clean_contact and early_safe count earlier gun action anywhere than
one second after update as failure. No exclusions based on future
events. Seen is actual estimated sight of source by +64 ticks. Modeled
sources may include multiple players. Regularized linear probabilities
are fitted separately on development (strict excludes both teams, map
and event; teams permits map overlap; maps excludes only the map).
Brier gains are reference minus model, including matched alert sets.
First per side-round threshold gain is actual rate minus mean predicted;
lead is median seconds among positives until contact or target event,
timely counts a full second, uninterrupted also requires no preceding
firearm action globally for that second. Bootstrap intervals resample
series with fits fixed, many secondary contrasts. Slots printed from 1.
The static probes assume fixed map geometry. This is offline analysis.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from citrinebank16 import load
from feldsparview16 import build, category, effects, nominate, normalize, panel, reports
from history16 import OUT, development
from recoverfield16 import rays
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def links(t, poses):
    # Recover event origins ONLY FOR SCORING. The forecast sees the
    # original anonymous channel and quadrant. Multiple reports in a
    # bin may identify more than one listener-source pair.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    a, b = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    sources = np.zeros((len(a), 10), bool)
    fire, give, take, other = np.full((4, len(a)), 999)
    for h, (lo, hi) in enumerate(zip(a, b, strict=True)):
        _, tick, src, dst, gun, kind, hp = raw[lo:hi].T
        dt = tick - t["tick"][h]
        i = t["i"][h]
        shot = (kind == 2) & (gun == 1)
        active = (dt > -8) & (dt <= 0) & (src >= 0) & ((kind == 3) | shot)
        j = src[active]
        channel = shot[active].astype(int)
        alpha = -dt[active, None, None] / 8
        pos = alpha * poses[h, 0, :, :3] + (1 - alpha) * poses[h, 1, :, :3]
        vec = pos[np.arange(len(j)), j] - pos[:, i]
        near = np.linalg.norm(vec, axis=1) <= np.where(channel, 2000, 1100)
        include = near & t["channel"][h, channel] & (j != i)
        k = j[include]
        assert (k // 5 != i // 5).all() and len(k)
        diff = vec[include]
        angle = np.rad2deg(np.arctan2(diff[:, 1], diff[:, 0])) - poses[h, 0, i, 3]
        assert ((((angle + 45) % 360) // 90) == (2 - t["sign"][h])).all()
        sources[h, k] = True
        valid = (dt > 0) & (dt <= 192)
        wound = valid & (kind == 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (hp > 0)
        give[h] = dt[wound & (src == i) & np.isin(dst, k)].min(initial=999)
        take[h] = dt[wound & (dst == i) & np.isin(src, k)].min(initial=999)
        other[h] = dt[wound & (src == i) & ~np.isin(dst, k)].min(initial=999)
        fire[h] = dt[valid & shot & np.isin(src, k)].min(initial=999)
    t.update(sources=sources, give=give, take=take, other=other, enemy_fire=fire)


def field(d, t, poses, clock):
    # First forecast decision is index 1, the second is index 4.
    # x[t] idles after a round, so only send active frames to rays.
    actor = t["i"]
    rows = np.arange(len(actor))
    x = poses[:, 1:]
    hero = x[rows, :, actor]
    valid = hero[:, :, 5] > 0
    a, m = np.where(valid)
    wall, smoke = rays(d.iloc[t["r"][a]].reset_index(drop=True), x[a, m], clock[a] + m / 8)
    line = np.zeros(x.shape[:-1], bool)
    line[a, m] = wall[np.arange(len(a)), actor[a]] & ~smoke[np.arange(len(a)), actor[a]]
    rivals = (actor[:, None] // 5 != np.arange(10) // 5)[:, None]
    line &= rivals & (hero[:, :, 14, None] <= 0)
    # Same torso viewport as perception16 with yaw held or replayed.
    eye = hero[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * hero[:, :, 11]
    body = x[..., :3].copy()
    body[:, :, :, 2] += 45 - 14 * x[:, :, :, 11]
    rel = body - eye[:, :, None]
    dx, dy, dz = rel.transpose(3, 0, 1, 2)
    azimuth = np.rad2deg(np.arctan2(dy, dx))
    pitch = np.deg2rad(hero[:, :, 4, None])
    narrow = hero[:, :, 10, None] > 0

    def view(yaw, pitch=pitch, narrow=narrow):
        yaw = np.deg2rad(yaw[:, :, None])
        forward = dx * np.cos(yaw) + dy * np.sin(yaw)
        across = np.abs(-dx * np.sin(yaw) + dy * np.cos(yaw))
        along = forward * np.cos(pitch) - dz * np.sin(pitch)
        high = np.abs(forward * np.sin(pitch) + dz * np.cos(pitch))
        return line & (across < along * np.where(narrow, 0.45, 4 / 3)) & (high < along * np.where(narrow, 0.3, 0.75))

    y = hero[:, :, 3]
    actual = view(y)
    assert not actual[:, 0].any()
    visible = actual.any(2)
    # If a teammate acquires first, Beryl may stop following this
    # player. The individual endpoint is observed independently here.
    t["personal"] = np.where(visible.any(1), visible.argmax(1) * 8, 999)
    same = actual & t["sources"][:, None, :]
    t["specific"] = np.where(same.any((1, 2)), same.any(2).argmax(1) * 8, 999)
    delta = normalize(y[:, 3:4] - y[:, :1])
    prior = normalize(y[:, :1] - t["pre_yaw"][:, None])
    choices = dict(
        frozen=y[:, :1],
        updated=y[:, 3:4],
        mirror=y[:, :1] - delta,
        prior=y[:, :1] + prior,
        peer=y[:, :1] + t["peer_turn"][:, None],
        actual=y,
    )
    age = np.arange(9)[None, :, None]
    emitter = t["sources"][:, None, :]
    t["open"] = (line & emitter & (age > 3)).any((1, 2))
    t["open_now"] = (line & emitter & (age <= 3)).any((1, 2))
    t["open_late"] = ~t["open_now"] & t["open"]
    t["screen"] = {}
    for label, yaw in choices.items():
        screen = view(yaw) & (age > 3)
        aligned = screen & (np.abs(normalize(azimuth - yaw[:, :, None])) <= 20)
        frozen_fov = view(yaw, pitch[:, 3:4], narrow[:, 3:4])
        fixed = frozen_fov & (age > 3) & (np.abs(normalize(azimuth - yaw[:, :, None])) <= 20)
        stop = np.minimum(t["damage"], t["incoming"])[:, None, None]
        t["screen"][label] = dict(
            narrow=(aligned & emitter).any((1, 2)),
            fixed=(fixed & emitter).any((1, 2)),
            before_hp=(aligned & emitter & (age * 8 < stop)).any((1, 2)),
            before_shot=(
                aligned & emitter & (age * 8 < t["shoot"][:, None, None]) & (age * 8 < t["enemy_fire"][:, None, None])
            ).any((1, 2)),
            wide=(screen & emitter).any((1, 2)),
            opposite=(aligned & ~emitter).any((1, 2)),
            any=aligned.any((1, 2)),
        )
    return hero


def data(d):
    z = load()
    bank = build(z)
    nominate(d, z)
    t = panel(z, bank, 1)
    effects(z, t)
    poses, _, inv, _, _, _, found, *_ = bank
    i = t["i"]
    g = t["g"]
    end = t["end"]
    sample = t["row"]
    fresh = found[sample] == end
    h = inv[g]
    hist = poses[h[:, None], end[:, None] + np.arange(-1, 9)]
    t["pre_yaw"] = poses[h, end - 3, i, 3]
    peer = z["slot"][z["peer"][sample]]
    assert (peer // 5 == i // 5).all() and (peer != i).all()
    allies = hist[np.arange(len(i)), :, peer]
    t["peer_turn"] = np.where(allies[:, 4, 5] > 0, normalize(allies[:, 4, 3] - allies[:, 1, 3]), 0)
    # Refreshed reports. Bin zero duplicates the alert. Bins 1..3
    # finish no later than the update. Extraction is local to a bin.
    q, own, _, _ = reports(dict(r=t["r"], tick=t["tick"] + 24), hist, np.arange(len(i)))
    rows = np.arange(len(i))
    np.testing.assert_array_equal(q[rows, i, 0].any(-1), t["channel"])
    t["later"] = q[rows, i, 1:4]
    t["others"] = q[rows, peer, 1:4]
    t["ally"] = own[rows, peer, 1:4]
    friendly = (np.arange(10)[None, :] // 5 == i[:, None] // 5) & (np.arange(10)[None, :] != i[:, None])
    alive = (hist[:, 4, :, 5] > 0) & friendly
    vec = hist[:, 4, :, :2] - hist[rows, 4, i, None, :2]
    dist = np.where(alive, np.linalg.norm(vec, axis=-1), np.inf)
    closest = dist.argmin(1)
    dest = vec[rows, closest]
    face = np.arctan2(dest[:, 1], dest[:, 0]) - np.deg2rad(hist[rows, 4, i, 3])
    t["support"] = np.c_[
        alive.sum(1) / 4,
        (dist < 500).sum(1) / 4,
        dist.min(1).clip(0, 2000) / 2000,
        np.sin(face) * alive.any(1),
        np.cos(face) * alive.any(1),
        (own[:, :, 1:4] & friendly[:, :, None, None]).any(1).reshape(len(i), -1),
    ]
    links(t, hist)
    clock = np.rint(z["x"][sample, 4] * 90 * 64) / 64 + (end - 4) / 8
    me = field(d, t, hist, clock)
    keep = t["available"] & (t["personal"] > 24) & (t["shoot"] > 24) & (t["damage"] > 24) & (t["incoming"] > 24)
    assert (t["fall"][keep] > 24).all()
    t["keep"] = keep
    # Stronger sensitivity: legal fixed-map rays at decision and
    # projected shift, as in Beryl. Uses the listener's pose alone.
    from berylview16 import visibility

    past = hist[np.arange(len(i)), :5, i]
    static, ahead, back = visibility(d, dict(r=t["r"], g=np.arange(len(i)), past=past))
    t["world"] = np.c_[static, ahead, back]
    t["me"] = me
    t["toward"] = t["outcome"] * t["sign"] > 0
    axis = normalize(me[:, 3, 3] - me[:, 0, 3]) * t["sign"]
    t["aligned"] = (axis >= 12) & (axis <= 150)
    t["wrongway"] = (axis <= -12) & (axis >= -150)
    scopes = t["scopes"]
    scopes.update(
        fresh=fresh,
        repeat=~fresh,
        fresh_settled=fresh & t["settled"],
        on_axis=t["aligned"],
        other_axis=t["wrongway"],
        persistent=t["toward"],
        silent_team=t["clean"],
        single=t["sources"].sum(1) == 1,
    )
    for key in ("step", "gun"):
        scopes[key + "_fresh"] = scopes[key] & fresh
        scopes[key + "_turn"] = scopes[key] & t["toward"]
    t["targets"] = dict(
        line=t["screen"]["updated"]["narrow"],
        seen=t["specific"] <= 64,
        any_screen=t["personal"] <= 64,
        contact=(t["give"] < 999) | (t["take"] < 999),
        hit=t["give"] < 999,
        taken=t["take"] < 999,
        same_safe=(t["give"] < 999) & (t["fall"] == 999),
        safe=(t["damage"] < 999) & (t["fall"] == 999),
        incoming=t["incoming"] < 999,
        death=t["fall"] < 999,
        win=t["win"],
        warning=(t["first"] >= 88) & (t["damage"] < 999),
    )
    t["targets"].update(
        first_deal=t["give"] < t["take"],
        first_loss=t["take"] < t["give"],
        clean_contact=(t["first"] >= 88) & ((t["give"] < 999) | (t["take"] < 999)),
    )
    t["targets"].update(
        alt_safe=(t["other"] < 999) & (t["fall"] == 999),
        single_safe=(t["give"] < 999) & (t["take"] == 999) & (t["fall"] == 999),
        early_safe=(t["give"] < 999) & (t["fall"] == 999) & (t["first"] >= 88),
        safe_first=(t["give"] < t["take"]) & (t["fall"] == 999),
    )
    sample = t["keep"]
    print(
        "active",
        sample.sum(),
        "origins",
        t["sources"][sample].sum(),
        "outcomes",
        {key: int(val[sample].sum()) for key, val in t["targets"].items()},
        flush=True,
    )
    return z, t


def geometry(d, t, rows):
    screen = t["screen"]
    scopes = t["scopes"]
    for key in (
        "all",
        "fresh",
        "repeat",
        "settled",
        "continuing",
        "step",
        "gun",
        "fresh_settled",
        "named",
        "on_axis",
        "other_axis",
        "persistent",
        "silent_team",
        "single",
        "step_fresh",
        "gun_fresh",
        "step_turn",
        "gun_turn",
    ):
        keep = t["keep"] & scopes[key]
        if not keep.any():
            continue
        n = keep.sum()
        ci = bootstrap(d, t["r"][keep])
        summary = dict(
            task="risk",
            scope=key,
            n=n,
            toward=t["toward"][keep].sum(),
            open_line=t["open"][keep].sum(),
            opens_later=t["open_late"][keep].sum(),
            **{k: v[keep].sum() for k, v in t["targets"].items()},
        )
        rows.append(summary)
        for measure in ("narrow", "wide", "opposite", "any", "fixed", "before_hp", "before_shot"):
            if measure not in ("narrow", "wide") and key not in ("all", "step", "gun", "fresh", "settled"):
                continue
            for alt in ("frozen", "prior", "mirror", "peer"):
                if alt != "frozen" and key not in ("all", "step", "gun"):
                    continue
                a, b = screen["updated"][measure], screen[alt][measure]
                delta = a.astype(int) - b
                rows.append(
                    dict(
                        task="geometry",
                        scope=key,
                        n=n,
                        model=measure,
                        ref=alt,
                        aligned=a[keep].sum(),
                        reference=b[keep].sum(),
                        extra=(delta[keep] > 0).sum(),
                        lost=(delta[keep] < 0).sum(),
                        actual=screen["actual"][measure][keep].sum(),
                        **ci(delta[keep]),
                    )
                )
    for k, v in dict(
        added=screen["updated"]["narrow"] & ~screen["frozen"]["narrow"],
        lost=~screen["updated"]["narrow"] & screen["frozen"]["narrow"],
        both=screen["updated"]["narrow"] & screen["frozen"]["narrow"],
        missed=~screen["updated"]["narrow"] & ~screen["frozen"]["narrow"] & t["open"],
    ).items():
        use = v & t["keep"]
        rows.append(
            dict(
                task="review",
                scope=k,
                n=use.sum(),
                toward=t["toward"][use].sum(),
                open_line=t["open"][use].sum(),
                opens_later=t["open_late"][use].sum(),
                aligned=screen["updated"]["before_hp"][use].sum(),
                **{name: flag[use].sum() for name, flag in t["targets"].items()},
            )
        )


def inputs(t):
    # No emitter, range, geometry or opponent history is read here.
    me = t["me"][:, :4]
    axis = t["sign"]
    dy = normalize(me[:, 1:, 3] - me[:, 0, None, 3])
    disp = me[:, 3, :2] - me[:, 0, :2]
    rad = np.deg2rad(me[:, 0, 3])
    lateral = (disp[:, 1] * np.cos(rad) - disp[:, 0] * np.sin(rad)) / 90
    active = me[:, 3]
    frozen = np.c_[t["controls"], axis, t["scopes"]["fresh"]]
    update = np.c_[
        frozen,
        np.clip(dy / 30, -1, 1),
        np.abs(dy) / 120,
        t["outcome"],
        t["outcome"] != 0,
        lateral,
        np.linalg.norm(disp, axis=1) / 90,
        active[:, 5] / 100,
        active[:, 8] > 0,
        active[:, 9:11],
        active[:, 14] > 0,
        t["support"],
        np.clip(t["peer_turn"] / 30, -1, 1),
    ]
    times = t["later"].any(-1).reshape(len(axis), -1)

    def align(s):
        # Early cue side by observed motion.
        return np.c_[
            np.clip(dy / 30, -1, 1) * s[:, None],
            s * lateral,
            s * t["outcome"],
            (s * t["outcome"])[:, None] * t["channel"],
        ]

    def directional(flags):
        # Later possible sounds by quadrant, without persisting IDs.
        union = flags.any(1)
        return np.c_[union.reshape(len(axis), -1), flags[:, 2].reshape(len(axis), -1)]

    activity = np.c_[update, times]
    # Do not confuse the bearing of the new sound with the
    # player's ongoing turn in the previous half second.
    shift = normalize(me[:, 0, 3] - t["yaw"])
    before = np.c_[t["before"], t["prior"], shift]
    world = np.c_[
        activity,
        t["world"],
        axis[:, None] * np.clip(before / 30, -1, 1),
        axis * t["lateral"] / 60,
        np.sin(np.deg2rad(active[:, 3])),
        np.cos(np.deg2rad(active[:, 3])),
        np.linalg.norm(me[:, 3, :2] - me[:, 2, :2], axis=1) / 30,
        np.abs(normalize(dy[:, 2] - dy[:, 1])) / 90,
        axis[:, None] * t["channel"],
    ]
    # Shift actual post-report movement to pre-bin increments or
    # change who supplied the direction. Magnitudes remain comparable.
    prior = np.c_[
        np.clip(before / 30, -1, 1) * axis[:, None],
        axis * t["lateral"] / 60,
        (axis * category(t["before"]))[:, None] * t["channel"],
    ]
    return dict(
        world=world,
        world_align=np.c_[world, align(axis)],
        world_peer=np.c_[world, align(t["peer"])],
        world_pre=np.c_[world, prior],
        frozen=frozen,
        motion=update,
        timing=activity,
        aligned=np.c_[activity, align(axis)],
        wrong=np.c_[activity, align(t["peer"])],
        actor=np.c_[activity, align(axis), directional(t["later"])],
        swapped=np.c_[activity, align(axis), directional(t["others"])],
    )


def fitted(d, z, t):
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[t["r"]]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    folds = {}
    for split in ("strict", "teams", "maps"):
        folds[split] = []
        for a, u in zip(z["train_" + split], z["test_" + split], strict=True):
            tr, te = a[t["g"]], u[t["g"]]
            assert np.array_equal(tr[idx][b], tr) and np.array_equal(te[idx][b], te)
            if te.any():
                folds[split].append((tr[idx], te[idx]))
    labels = np.stack(list(t["targets"].values()), axis=1).astype(float)
    out = {}
    for model, x in inputs(t).items():
        assert np.isfinite(x).all()
        pred = ridge(x.astype(float), labels, t["keep"], b, folds, 55, True)
        out[model] = {split: dict(zip(t["targets"], p.clip(0.001, 0.999).T, strict=True)) for split, p in pred.items()}
    return out


def metric(d, t, est, rows):
    keep = t["keep"]
    ci = bootstrap(d, t["r"][keep])
    compare = [
        ("motion", "frozen"),
        ("timing", "motion"),
        ("aligned", "timing"),
        ("aligned", "wrong"),
        ("actor", "aligned"),
        ("actor", "motion"),
        ("actor", "swapped"),
    ]
    compare.extend([("world_align", "world"), ("world_align", "world_peer"), ("world_align", "world_pre")])
    for split in ("strict", "teams", "maps"):
        for name, y in t["targets"].items():
            if split != "strict" and name not in ("contact", "same_safe", "seen", "first_deal", "death"):
                continue
            scores = {m: p[split][name][keep] for m, p in est.items()}
            loss = {m: np.square(s - y[keep]) for m, s in scores.items()}
            for model, ref in compare:
                if split != "strict" and (model, ref) not in (
                    ("actor", "motion"),
                    ("aligned", "timing"),
                    ("world_align", "world"),
                ):
                    continue
                rows.append(
                    dict(
                        task="brier",
                        split=split,
                        scope=name,
                        model=model,
                        ref=ref,
                        n=keep.sum(),
                        events=y[keep].sum(),
                        loss=loss[model].mean(),
                        predict=scores[model].mean(),
                        **ci(loss[ref] - loss[model]),
                    )
                )
    for name in ("contact", "same_safe", "seen", "first_deal", "clean_contact"):
        label = t["targets"][name]
        for model in ("motion", "actor", "world_align"):
            p = est[model]["strict"][name]
            for threshold in (0, 0.05, 0.10, 0.15, 0.20, 0.25):
                ids = first(2 * t["r"] + t["i"] // 5, t["tick"], p, keep & (p >= threshold))
                if len(ids) < 5:
                    continue
                hits = label[ids]
                lag = np.minimum(t["give"], t["take"])[ids] - 24
                if name == "seen":
                    lag = t["specific"][ids] - 24
                if name == "same_safe":
                    lag = t["give"][ids] - 24
                timely = (lag >= 64) & hits
                rows.append(
                    dict(
                        task="first",
                        split="strict",
                        scope=name,
                        model=model,
                        cut=threshold,
                        n=len(ids),
                        events=hits.sum(),
                        precision=hits.mean(),
                        predict=p[ids].mean(),
                        lead=np.median(lag[hits]) / 64 if hits.any() else np.nan,
                        timely=timely.sum(),
                        uninterrupted=(timely & (t["first"][ids] >= 88)).sum(),
                        **bootstrap(d, t["r"][ids])(hits - p[ids]),
                    )
                )
    # Compare player-side forecasts at the same clocks and callers,
    # including misses. Avoid claiming causal benefits from selection.
    for name in ("contact", "same_safe"):
        for cut in (0.10, 0.15):
            model = "world_align"
            score = est[model]["strict"][name]
            ids = first(2 * t["r"] + t["i"] // 5, t["tick"], score, keep & (score >= cut))
            if len(ids) < 10:
                continue
            truth = t["targets"][name][ids]
            alt = est["world"]["strict"][name][ids]
            rows.append(
                dict(
                    task="matched",
                    scope=name,
                    model=model,
                    ref="world",
                    cut=cut,
                    n=len(ids),
                    events=truth.sum(),
                    predict=score[ids].mean(),
                    precision=truth.mean(),
                    ref_rate=alt.mean(),
                    **bootstrap(d, t["r"][ids])((truth - alt) ** 2 - (truth - score[ids]) ** 2),
                )
            )
    gained = t["screen"]["updated"]["narrow"] & ~t["screen"]["frozen"]["narrow"]
    p = est["world_align"]["strict"]["contact"]
    cases = {
        "gain_safe": gained & t["targets"]["same_safe"],
        "gain_hurt": gained & t["targets"]["taken"] & ~t["targets"]["same_safe"],
        "call_hit": t["targets"]["contact"] & (t["first"] >= 88),
        "call_miss": ~t["targets"]["contact"],
    }
    for example, mask in cases.items():
        pool = (
            first(2 * t["r"] + t["i"] // 5, t["tick"], p, keep & (p >= 0.20))
            if example.startswith("call")
            else np.flatnonzero(keep)
        )
        candidates = pool[mask[pool]]
        if not len(candidates):
            continue
        h = candidates[p[candidates].argmax()]
        m = d.iloc[t["r"][h]]
        print(
            example,
            m["map"],
            m["round"],
            "r",
            t["r"][h],
            "tick",
            t["tick"][h] + 24,
            "slot",
            t["i"][h] + 1,
            "step/gun",
            t["channel"][h],
            "side",
            t["sign"][h],
            "yaw",
            t["dy"][h, :3],
            "p",
            round(p[h], 3),
            "first/seen/give/take/fall",
            *(t[k][h] - 24 if t[k][h] < 999 else 999 for k in ("first", "specific", "give", "take", "fall")),
            "win",
            t["win"][h],
        )


def main():
    d = development()[0]
    z, t = data(d)
    rows = []
    geometry(d, t, rows)
    metric(d, t, fitted(d, z, t), rows)
    pd.DataFrame(rows).to_csv(OUT / "garnetview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
