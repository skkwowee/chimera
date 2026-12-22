"""Kyanite. Is a quiet teammate walking into an unanswered shot?

Development only. End of tick +16 after the first opposing gun damage
in a second to the original recipient. As in Jasper require no deaths
since impact, at least two other friendly players alive, and the round
still active. Consider every one of those helpers lacking a current
opponent screen flag, a personal gun discharge and any received HP
damage in the 32 ticks through decision. No future filtering. Poses
and anonymous reports are shared within the team. There is no source
identity, opponent gaze, opposing event credit or precise sound location
in forecasts. These are replay proxies, never measured communications,
verified perception, tactical instructions or a causal rescue analysis.

Fixed primary before scoring. Predict opposing gun HP to this helper
STRICTLY BEFORE their next firearm discharge within two seconds or
earlier round end. Ties, earlier shots and no hit are misses. Compare
strict helper Brier of Rays against Nearby. Conditional on absence of
contact at the decision, a later incident can still happen after the
player spots an enemy. The label describes order, not surprise. Also
report first gun HP >=1 s away under the same condition (earlier cases
remain misses), any opposing gun death before firing, a first hit from
a different enemy from the wound source, clean supporting damage to
that source before receiving opposing gun HP with survival to deadline,
and current spectator pressure by a different enemy per Ilmenite.

Nearby sees the victim and helper resources, motions, turns, public
clock and counts, discharge and step activity, Feldspar hypothetical
contact geometry, anonymous gunfire and step sectors, recent personal
contacts, and current and past contact flags on nearby allies. Current
screens use Salal potential views. Sound quadrants and masking follow
Garnet, including friendly emission masking and assumed 1100 or 2000
unit step and gun cutoffs. Pressure from Ilmenite is a target only.

Rays adds hypothetical threats inferred from other friendly players'
current screens. Reduce currently visible blobs to five coarse yaw
regions and discard identities. Cast level rays from the observer at
that bearing to five ranges, rejecting obstructed points. Test paths
from these points to the quiet helper now and after 32 ticks of
straight-line displacement at the latest speed, capped at 112 units,
rejecting blocked displacements at waist height. Discount points the
helper could already see and compare their bearing to the helper's own
anonymous sound sectors. These are line and orientation proxies. No
elevation change, physics, moving smoke or hidden attacker poses are
used to position the hypothetical points. Actual past screen eligibility
does account for approximate scope, walls, smoke and flash.

Motion omits screen and sound. Self adds the helper's own past screens.
Ear adds the helper's own audio. Nearby adds the ally observations.
Old repeats the ray calculation using allied observations and poses at
impact only. Rotate shifts the observer's gaze 90 degrees. Mirror
reverses screen strips. Static omits displacement. Back reverses it.
Quiet excludes audio throughout. Swap cycles listening opportunities
among living helpers. No_history omits the helper's own screen past,
Step and Gun isolate one sound channel. Other contrasts are exploratory.
Strict refits exclude teams, event and map. Teams and maps refits
overlap. Intervals resample whole series holding forecasts fixed.
One call per round per method and threshold, earliest qualifying tick,
then highest score. Times from decision unless an example gives offsets
from the impact. Clocks in the same round can overlap.

Exploratory after the primary result. Fine adds 30-degree bins and event
counts for anonymous audio to Nearby. Level adds four simulated intensity
bands using true distance thresholds at 300, 650, 1050 units. This is an
optimistic sensitivity analysis with privileged range, not actual audio.
Different cycles the enhanced reports among living helpers. Side rotates
sectors by 90 degrees. Previous substitutes the earlier two windows.
Gunlevel and Steplevel isolate one enhanced channel. Noyaw keeps
counts and activity, dropping angle interactions.
Offear, Finerotate, Fineold, Finegun and Finestep repeat the analogous
controls for Fine. These secondary models retain Nearby's coarse
baseline reports. None use hypothetical rays.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, dist, norm
from garnetcue16 import stats
from hematitecue16 import mesh_for
from history16 import OUT
from jaspercue16 import bucket, common, read, sensor
from peonycue16 import slot
from refugeline16 import eye
from sight16 import clear
from varisciteview16 import ridge

ANGLES = np.array([-38, -15, 0, 15, 38])
RANGE = np.array([120, 275, 550, 900, 1400])


def labels(t, z, h):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    g, j = t["idx"]
    who = t["person"]
    n = len(t["r"])
    lo, hi = np.searchsorted(raw[:, 0], [t["r"], t["r"] + 1])
    count = hi - lo
    u = np.repeat(np.arange(n), count)
    row = np.arange(len(u)) + (lo - count.cumsum() + count)[u]
    dt = raw[row, 1] - t["tick"][u] - 16
    valid = (dt > 0) & (dt <= 128)
    i, k, gun, kind, value = raw[row[valid], 2:].T
    u, dt = u[valid], dt[valid]
    hp = (kind == 0) & (gun == 1) & (value > 0) & (i >= 0) & (k >= 0) & (i // 5 != k // 5)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    death = (kind == 1) & (k >= 0)

    def first(ok, actor):
        out = np.full((n, 10), 999)
        np.minimum.at(out, (u[ok], actor[ok]), dt[ok])
        return out

    shot = first(fire, i)[g, who]
    all_hits = first(hp, k)
    hurt = all_hits[g, who]
    attacker = np.full((n, 10), 10)
    which = hp & (dt == all_hits[u, k])
    np.minimum.at(attacker, (u[which], k[which]), i[which])
    attacker = attacker[g, who]
    # A same-tick tie of sources needs to be different for all sources.
    other = first(hp & (i == t["k"][u]), k)[g, who] > hurt
    dead = first(death, k)[g, who]
    gun_dead = t["kills_by"][g, who]
    gun_dead = np.where(gun_dead == 999, 999, gun_dead - 16)
    assert ((gun_dead == 999) | (gun_dead == dead)).all()
    response = t["assist"][g, j]
    response = np.where(response == 999, 999, response - 16)
    ambush = hurt < shot
    late = ambush & (hurt >= 64)
    survives = dead == 999
    safe = (response < hurt) & (response <= 128) & survives
    assert (hurt[ambush] <= 128).all() and (hurt[ambush] > 0).all()
    ok = t["valid"] & ~z["screen"][g, j] & (h["fire"] == 0) & (t["now"][:, 4:6].sum(1) == 0)
    ix = np.where(ok)[0]
    context = dict(
        group=t["group"][g],
        folds=t["folds"],
        frame=t["frame"].iloc[g].reset_index(drop=True),
        r=t["r"][g],
        tick=t["tick"][g],
        i=t["k"][g],
        v=t["v"][g],
        who=who,
        shot=shot,
        hurt=hurt,
        response=response,
        dead=dead,
        attacker=attacker,
        ok=ok,
        helper_idx=ix,
        age=16,
        won=t["win"][g],
    )
    y = dict(
        ambush=ambush,
        late=late,
        death=gun_dead < shot,
        outside=ambush & other,
        safe=safe,
        pressure=t["truth"]["marked"],
        hit=hurt < 999,
    )
    context["y"] = y
    print("quiet helpers", len(ix), {k: int(v[ok].sum()) for k, v in y.items()}, flush=True)
    return context


def anonymous(t, z):
    # Obtain coarse bins only for screens that met the nominal mask.
    # Retain neither opposing identities nor the distance of any target.
    x = t["state"]
    on = t["geo"][:, :, :5, 5:, 3].astype(bool)
    u, k, i, j = np.where(on)
    yaw = angle(x[u, j + 5, k, :2] - x[u, i, k, :2]) - x[u, i, k, 3]
    strips = np.zeros((len(x), 6, 5, 5), bool)
    strips[u, k, i, bucket((yaw + 180) % 360 - 180)] = True
    np.testing.assert_array_equal(strips[:, -1], z["bands"][:, :, :5])
    np.testing.assert_array_equal(strips[:, 3:5].any(-1).transpose(0, 2, 1), z["past"])
    return strips


def potential(t, z, h, c, strips, k, mode):
    # One observation per friendly per strip, including the injured ally.
    g, j = t["idx"]
    n = len(g)
    row = np.arange(n)
    obs = strips[g, k].copy()
    obs[row, j] = False
    obs[~c["ok"]] = False
    u, report, sector = np.where(obs)
    ordered = g[u]
    probe = z["x"][ordered, report, k]
    yaw = probe[:, 3] + ANGLES[sector]
    if mode == "rotate":
        yaw += 90
    if mode == "mirror":
        yaw = probe[:, 3] - ANGLES[sector]
    yaw = np.deg2rad(yaw)
    ray = np.c_[np.cos(yaw), np.sin(yaw), np.zeros(len(u))].astype("f")
    origin = eye(probe)
    points = (origin[:, None] + ray[:, None] * RANGE[None, :, None]).astype("f")
    actor = z["x"][ordered, j[u], -1]
    here = eye(actor)
    past = eye(z["x"][ordered, j[u], 3])
    d = here - past
    d[:, 2] = 0
    velocity = d * 112 / norm(d).clip(min=56)[:, None]
    maps = t["frame"]["map"].to_numpy()[ordered]

    def cast(scene, a, b):
        return clear(scene, np.repeat(a, len(RANGE), axis=0), b.reshape(-1, 3)).reshape(len(a), -1)

    possibility = np.zeros((len(u), len(RANGE)), bool)
    known = np.zeros_like(possibility)
    route = np.zeros_like(possibility)
    reverse = np.zeros_like(possibility)
    for name in np.unique(maps):
        scene, _, _ = mesh_for(name)
        ids = np.where(maps == name)[0]
        p = points[ids]
        possibility[ids] = cast(scene, origin[ids], p)
        known[ids] = cast(scene, here[ids], p)
        waist = actor[ids, :3].copy()
        waist[:, 2] += 32
        for sign, flag in [(1, route), (-1, reverse)]:
            shift = velocity[ids] * sign
            mask = clear(scene, waist, waist + shift) & (norm(shift) > 1)
            flag[ids] = np.where(mask[:, None], cast(scene, here[ids] + shift, p), known[ids])
    vector = points - here[:, None]
    yaw = angle(vector)
    err = dist(yaw, actor[:, 3, None])
    not_on = err > np.where(actor[:, 10, None] > 0, 24, 53)
    danger = possibility & (~known | not_on)
    present = danger & known
    close = np.exp(-norm(vector) / 850)
    center = np.exp(-np.abs(ANGLES[sector]) / 18)[:, None]
    twin = norm(here - origin)
    buddy = np.exp(-twin / 450)[:, None]
    aligned = np.exp(-err / 25)
    moving = norm(d)[:, None] / 64

    def gather(risk):
        compact = []
        for x in risk:
            y = np.zeros(n)
            np.maximum.at(y, u, x.max(1))
            compact.append(y)
        return np.column_stack(compact)

    fixed = gather(
        [
            danger,
            danger * close,
            danger * center,
            danger * buddy,
            present,
            present * close,
            present * buddy,
            present * center,
            present * (err > 100),
            present * close * center,
            present * moving,
            danger * (~known) * aligned,
            danger * (~known) * close,
        ]
    )

    def project(visible):
        enter = visible & danger & ~known
        leave = ~visible & present
        active = visible & danger
        return gather(
            [
                active,
                active * close,
                active * center,
                enter,
                enter * close,
                enter * center,
                enter * aligned,
                enter * moving,
                enter * buddy,
                leave,
                leave * close,
            ]
        )

    # Only use quantities prior to decision. The latest two bins span
    # impact+1 to impact+16 and reference poses at +8 and impact.
    notes = z["notes"][ordered, j[u]]
    pose = z["x"][ordered, j[u]][:, [4, 3], 3]
    region = (((yaw[:, None] - pose[:, :, None] + 45) % 360) // 90).astype(int) % 4

    def sound_bins(code):
        return [np.take_along_axis(notes[:, kind, :2], code, axis=-1).any(1) for kind in (0, 1)]

    def match(code):
        out = []
        for heard in sound_bins(code):
            out.extend(
                [
                    danger * heard,
                    present * heard,
                    present * heard * close,
                    danger * route * heard,
                    danger * route * heard * close,
                ]
            )
        return gather(out)

    return dict(
        fixed=fixed, plus=project(route), minus=project(reverse), echo=match(region), skew=match((region + 1) % 4)
    )


def baseline(t, z, h, c, strips):
    g, j = t["idx"]
    n = len(g)
    # Historical screen probes belong to this player only.
    own = strips[g, :, j]
    past = own[:, :-1].any(-1)
    my = np.c_[past, own[:, :-1, 2], past.any(1), past[:, -2:].any(1), past[:, 2:].any(1) * h["turn"] / 45]
    # Observe all available friendlies, never the opponent's true range.
    here = eye(z["x"][g, j, -1])
    ally = z["x"][g, :, -1]
    offset = eye(ally) - here[:, None]
    distance = norm(offset)
    near = np.exp(-distance / 500)
    valid = (ally[:, :, 5] > 0) & (np.arange(5) != j[:, None])
    near *= valid
    direction = dist(angle(offset), z["x"][g, j, -1, 3, None])
    echo = dist(ally[:, :, 3], z["x"][g, j, -1, 3, None])
    # Latest step and gun activity by the other living helpers, not
    # the recipient. The recipient's history is included separately.
    loud = np.zeros((len(z["live"]), 5))
    loud[g, j] = z["fire"]
    nearby = np.c_[
        near.max(1),
        near.sum(1),
        np.max(near * (direction < 45), axis=1),
        np.max(near * (echo < 30), axis=1),
        np.max(near * loud[g], axis=1),
        np.max(valid * loud[g], axis=1),
        np.max(near * (ally[:, :, 8] > 0), axis=1),
    ]
    observer = []
    for k in (1, 3, 4, 5):
        available = strips[g, k].any(2) & valid
        cover = available * near
        center = strips[g, k, :, 2] & valid
        observer.extend(
            [
                available.any(1),
                available.sum(1),
                cover.max(1),
                (cover * (direction <= 53)).max(1),
                (cover * (echo <= 45)).max(1),
                (cover * loud[g]).max(1),
                center.any(1),
                (center * near).max(1),
            ]
        )
    team = np.column_stack(observer)
    # Retain only helpful dynamic terms. No screen in this block.
    base = np.c_[np.ones(n), h["own"], h["common"][g], nearby]
    audio = sensor(z, h, "sound")[0]
    quiet = np.c_[base, my, team]
    standard = np.c_[quiet, audio]
    c.update(
        past=past.any(1),
        seeing=(strips[g, -1].any(2) & valid).any(1),
        steps=z["notes"][g, j, 0].any((1, 2)),
        shots=z["notes"][g, j, 1].any((1, 2)),
    )
    return dict(
        motion=base,
        self=np.c_[base, my],
        ear=np.c_[base, my, audio],
        nearby=standard,
        plain=quiet,
        no_history=np.c_[base, team, audio],
        swap=np.c_[quiet, audio[t["wrong"]]],
    )


def acoustic(t, z, h, c):
    # Rebuild the anonymous reports with the identical identity mask.
    # Retain only their sectors, quantized distance and count.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    ev = raw[(raw[:, 2] >= 0) & ((raw[:, 5] == 3) | ((raw[:, 5] == 2) & (raw[:, 4] == 1)))]
    g, j = t["idx"]
    n = len(g)
    with np.load(OUT / "refugegrid-local.npz") as f:
        search = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "j")])
        q = search.get_indexer(pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")]))
        assert q.min() >= 0
        offset = f["off"]
        poses = f["x"][q]
    low, high = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    count = high - low
    row = np.repeat(np.arange(len(count)), count)
    ix = np.arange(len(row)) + (low - count.cumsum() + count)[row]
    lag = t["tick"][row] + 16 - ev[ix, 1]
    good = (lag >= 0) & (lag < 32)
    row, ix, lag = row[good], ix[good], lag[good]
    sz = t["size"][row]
    a = np.repeat(np.arange(len(row)), sz)
    listener = t["begin"][row[a]] + np.arange(len(a)) - (sz.cumsum() - sz)[a]
    source = ev[ix[a], 2]
    age = lag[a]
    channel = (ev[ix[a], 5] == 2).astype(int)
    window = age // 8
    r = g[listener]
    assert np.array_equal(row[a], r)
    tick = offset.searchsorted(16 - age, side="right") - 1
    id = t["person"][listener]
    self = poses[r, tick, id]
    gap = poses[r, tick, source, :3] - self[:, :3]
    radius = norm(gap)
    inside = (radius <= np.where(channel, 2000, 1100)) & (self[:, 5] > 0) & (id != source)
    channel_bin = 8 * listener + 4 * channel + window
    blocked = np.bincount(channel_bin[inside & (source // 5 == id // 5)], minlength=n * 8) > 0
    use = inside & ~blocked[channel_bin]
    gate = offset.searchsorted(8 - 8 * window)
    yaw = (angle(gap) - poses[r, gate, id, 3]) % 360
    sector = ((yaw + 45) // 90).astype(int) % 4
    bits = np.zeros((n, 2, 4, 4), bool)
    bits[listener[use], channel[use], window[use], sector[use]] = True
    np.testing.assert_array_equal(bits, z["notes"][g, j])
    report = np.zeros((n, 2, 4, 12, 4), np.int8)
    # Optimistic analysis only. Distance bins are simulated levels.
    band = np.searchsorted([300, 650, 1050], radius)
    direction = ((yaw + 15) // 30).astype(int) % 12
    np.add.at(report, (listener[use], channel[use], window[use], direction[use], band[use]), 1)
    x = z["x"][g, j]
    prior = x[:, [4, 3, 2, 1], 3]
    latest = x[:, -1, 3]
    movement = x[:, -1, :2] - x[:, 3, :2]
    speed = norm(movement) / 48

    def terms(m, range_info=True, rotate=0, no_angle=False):
        seq = []
        for k in [0, 1]:
            a = m[:, k]
            level = np.array([1, 0.6, 0.3, 0.1]) if range_info else np.ones(4)
            live = ((a > 0) * level).max(3)
            b = prior[:, :, None] + np.arange(12) * 30 + rotate
            center = dist(b, latest[:, None, None])
            velocity = dist(b, angle(movement)[:, None, None])
            now = live[:, :2].max((1, 2))
            past = live[:, 2:].max((1, 2))
            seq.extend(
                [
                    now,
                    past,
                    now - past,
                    (a.sum((1, 2, 3)) / 5).clip(max=1),
                    now * speed,
                    now * h["near"],
                    now * h["co"],
                    now * h["line"],
                ]
            )
            for tag in (
                ()
                if no_angle
                else (center <= 20, (center > 20) & (center <= 60), center > 60, center > 100, velocity < 40)
            ):
                score = (live * tag).max((1, 2))
                seq.extend([score, score * speed])
            if range_info:
                seq.extend([a[:, :, :, i].any((1, 2)) for i in (0, 1, 2)])
        return np.column_stack(seq)

    c.update(close=report[:, :, :, :, 0].any((1, 2, 3)))
    old = np.concatenate([report[:, :, 2:], report[:, :, 2:]], axis=2)
    return dict(
        level=terms(report),
        fine=terms(report, False),
        noyaw=terms(report, False, no_angle=True),
        offear=terms(report[t["wrong"]], False),
        finerotate=terms(report, False, 90),
        fineold=terms(old, False),
        finegun=terms(report * np.array([0, 1])[None, :, None, None, None], False),
        finestep=terms(report * np.array([1, 0])[None, :, None, None, None], False),
        side=terms(report, True, 90),
        previous=terms(old),
        different=terms(report[t["wrong"]]),
        gunlevel=terms(report * np.array([0, 1])[None, :, None, None, None]),
        steplevel=terms(report * np.array([1, 0])[None, :, None, None, None]),
    )


def models(t, z, h, c):
    strips = anonymous(t, z)
    features = baseline(t, z, h, c, strips)
    fixed = potential(t, z, h, c, strips, 5, "current")

    def attach(base, r):
        return np.c_[base, r["fixed"], r["plus"], r["echo"]]

    full = features["nearby"]
    team = features["plain"]
    features["rays"] = attach(full, fixed)
    features["quiet"] = np.c_[team, fixed["fixed"], fixed["plus"]]
    features["static"] = np.c_[full, fixed["fixed"]]
    features["back"] = np.c_[full, fixed["fixed"], fixed["minus"]]
    features["forward"] = np.c_[full, fixed["fixed"], fixed["plus"]]
    features["skew"] = np.c_[features["forward"], fixed["skew"]]
    features["control"] = np.c_[features["swap"], fixed["fixed"], fixed["plus"]]
    features["gun"] = np.c_[team, sensor(z, h, "gun")[0][:, 12:], fixed["fixed"], fixed["plus"]]
    features["step"] = np.c_[team, sensor(z, h, "step")[0][:, 12:], fixed["fixed"], fixed["plus"]]
    for mode, k in (("old", 3), ("mirror", 5), ("rotate", 5)):
        features[mode] = attach(full, potential(t, z, h, c, strips, k, mode))
    for k, v in acoustic(t, z, h, c).items():
        features[k] = np.c_[full, v]
    print("rays", features["rays"].shape, flush=True)
    y = np.column_stack(list(c["y"].values())).astype(float)
    bank = {}
    for name, x in features.items():
        assert np.isfinite(x[c["ok"]]).all()
        held = ridge(x, y, c["ok"], c["group"], c["folds"], 75, True)
        for s, v in held.items():
            bank[s, name] = v.clip(0, 1)
    return bank


def at_risk(c, forecast, cutoff):
    order = np.lexsort((-forecast, c["tick"], c["r"]))
    chosen = order[c["ok"][order] & (forecast[order] >= cutoff)]
    return chosen[np.unique(c["r"][chosen], return_index=True)[1]]


def alerts(c, name, f, y, task, rows):
    times = {"ambush": "hurt", "late": "hurt", "death": "dead", "safe": "response"}
    cuts = dict(ambush=[0.05, 0.1, 0.15, 0.25], late=[0.03, 0.06, 0.1], death=[0.05, 0.1], safe=[0.05, 0.1, 0.2])
    if task not in cuts:
        return
    for threshold in cuts[task]:
        idx = at_risk(c, f, threshold)
        if not len(idx):
            continue
        hits = idx[y[idx]]
        lag = c[times[task]][hits]
        assert ((lag > 0) & (lag <= 128)).all()
        rows.append(
            dict(
                scope="call",
                task=task,
                model=name,
                split="strict",
                cut=threshold,
                n=len(idx),
                events=len(hits),
                expected=f[idx].sum(),
                lead=np.median(lag) / 64 if len(lag) else np.nan,
                delayed=(lag >= 64).sum(),
                death=c["y"]["death"][idx].sum(),
                clean=c["y"]["safe"][idx].sum(),
                won=c["won"][idx].sum(),
            )
        )


def score(c, b, rows):
    groups = dict(
        all=c["ok"],
        prior=c["past"],
        blank=~c["past"],
        observer=c["seeing"],
        none=~c["seeing"],
        shots=c["shots"],
        steps=c["steps"],
    )
    names = [
        ("rays", "nearby"),
        ("rays", "motion"),
        ("rays", "old"),
        ("rays", "rotate"),
        ("rays", "mirror"),
        ("rays", "forward"),
        ("rays", "skew"),
        ("forward", "static"),
        ("forward", "back"),
        ("rays", "quiet"),
        ("forward", "control"),
        ("forward", "gun"),
        ("forward", "step"),
        ("nearby", "ear"),
        ("nearby", "plain"),
        ("ear", "self"),
        ("self", "motion"),
        ("nearby", "no_history"),
        ("nearby", "swap"),
        ("fine", "nearby"),
        ("fine", "motion"),
        ("fine", "noyaw"),
        ("fine", "offear"),
        ("fine", "finerotate"),
        ("fine", "fineold"),
        ("fine", "finegun"),
        ("fine", "finestep"),
        ("level", "nearby"),
        ("level", "fine"),
        ("level", "different"),
        ("level", "side"),
        ("level", "previous"),
        ("level", "gunlevel"),
        ("level", "steplevel"),
    ]
    for s in c["folds"]:
        for j, (task, y) in enumerate(c["y"].items()):
            if s == "strict":
                for label in ("motion", "nearby", "rays", "forward", "quiet", "level", "fine"):
                    alerts(c, label, b[s, label][:, j], y, task, rows)
            for model, ref in names:
                if s != "strict" and task not in ("ambush", "late", "safe"):
                    continue
                p = b[s, model][:, j]
                q = b[s, ref][:, j]
                loss = (p - y) ** 2
                old = (q - y) ** 2
                scopes = ["all"]
                if task in ("ambush", "late") and s == "strict" and (model, ref) in names[:2] + [("nearby", "ear")]:
                    scopes = list(groups)
                for key in scopes:
                    m = groups[key] & c["ok"]
                    if not m.any():
                        continue
                    gain = (old - loss)[m]
                    rows.append(
                        dict(
                            scope=key,
                            model=model,
                            task=task,
                            ref=ref,
                            split=s,
                            n=m.sum(),
                            events=y[m].sum(),
                            expected=p[m].sum(),
                            score=loss[m].mean(),
                            old=old[m].mean(),
                            gain=gain.mean(),
                            **stats(c["frame"].iloc[m], gain),
                        )
                    )
    frame = pd.DataFrame(rows)
    print(
        frame.query("task=='ambush' and split=='strict' and scope=='all'")[
            ["model", "ref", "score", "old", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def examples(c, b):
    core = b["strict", "nearby"][:, 0]
    p = b["strict", "rays"][:, 0]
    y = c["y"]
    m = c["ok"]
    for label, q, priority in [
        ("hit", y["ambush"], p),
        ("late", y["late"], p - core),
        ("miss", ~y["ambush"], p),
        ("clear", y["safe"], b["strict", "rays"][:, 4]),
        ("silent", y["ambush"] & ~c["seeing"], -p),
    ]:
        ids = np.where(m & q)[0]
        if not len(ids):
            continue
        i = ids[priority[ids].argmax()]
        row = c["frame"].iloc[i]
        print(
            label,
            row.demo,
            row["round"],
            c["r"][i],
            c["tick"][i],
            "injured shooter helper incoming",
            slot(c["v"][i]),
            slot(c["i"][i]),
            slot(c["who"][i]),
            slot(c["attacker"][i]) if c["hurt"][i] < 999 else "-",
            "nearby rays safe",
            np.round([core[i], p[i], b["strict", "rays"][i, 4]], 4),
            "past seeing steps shots",
            [int(c[k][i]) for k in ("past", "seeing", "steps", "shots")],
            "from decision hurt fired died replied",
            [int(c[k][i]) for k in ("hurt", "shot", "dead", "response")],
            flush=True,
        )


def main():
    t, z = read()
    h = common(z)
    c = labels(t, z, h)
    b = models(t, z, h, c)
    rows = []
    score(c, b, rows)
    examples(c, b)
    pd.DataFrame(rows).to_csv(OUT / "kyanitecue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
