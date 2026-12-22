"""Dahlia. Player-facing pressure after an opposing firearm kill.

Development only. Follow all active Camellia gun kills where the killer and
at least one opponent survive the kill tick and the round is ongoing. Keep
simultaneous kills as recorded. Inputs are frozen at that tick. Use own
and friendly poses, gear, health and activity, public alive counts and
estimated visual and anonymous acoustic cues. No hidden enemy positions,
identities or gaze enter the forecasts. Friendly information assumes team
telemetry. Sound reports assume possible audibility in a radius and crude
directional localization. No actual sensory or communication logs exist.

Primary comparison is Direction versus Counts on incoming gun damage to
the killer before any more outgoing gun damage in ticks 1..128 at 64 Hz.
Ties, no further gun damage and early ends without qualifying damage are
negative. Delayed requires the first damage at least a second later. Death
uses all causes. Punish requires opposing gun death before another opposing
gun kill by the player. Escape means gun damage received first but survival.
Double requires an opposing gun kill by this player and survival through
tick 128 or round end if sooner. Loss is the team's eventual round loss.
Multiple means damage received from two or more distinct opposing shooters.

Analyze 16 ticks ending at the kill. Estimate positions by interpolation
between -16 and the pause. An in-range player_sound step or weapon_fire
gun message (1100 and 2000 units) contributes one anonymous flag per sound
type, 125ms bin, listener and coarse bearing relative to current yaw. Remove
bins with another friendly in-range emitter of that type in the same time
bin regardless of direction. Own emissions excluded. Do not remove signals
from the enemy who just died. No directional labels are ground-truth audio.
A noisy report cannot identify additional enemies by itself. Visible means
an approximate wall, smoke, scope, FOV and flash screen estimate in Salal.
All kills remain eligible even with incomplete sound capture.

Counts includes 125ms anonymous step and gun pulse bits for the killer
and their pooled teammate rates. Direction adds occupied side sectors,
front versus flank, multiple sectors and readiness interactions, with
pooled teammate sectors. Peer gives the nearest ally's cues instead of
the killer's directional features, retaining the killer when alone.
Rotated shifts directions by 90 degrees. Recent and Old add only killer
bearing from the newest or earlier bin. Fresh and Early limit personal
counts too. Personal drops teammate sound. Silent drops anonymous sound
but keeps friendly fire. Noview drops screen features. Own also drops
friendly context except for the roster.

Volume adds number of emissions per bin to Counts. Breadth adds whether
multiple sectors were occupied per channel, without their locations.
Guns and Steps add one own bearing channel to Volume. Gun and Step add
that channel to Breadth. Previous substitutes the old listener orientation
for gun bearings. Plus and Minus rotate by 15 degrees. Before omits shots
at the kill tick from the Gun bearing block only. Off means outside ±45
degrees. Single and Multi require one off-front or multiple gun sectors.
Precue uses an off-front gun pulse strictly before the pause. Blind
means no estimated current surviving enemy on the killer's screen, not
necessarily flashed. Intact adds unchanged health for 16 ticks. Quiet
also requires no surviving enemy on an ally screen. Off_live and Off_hit
audit whether any lateral or rear gun source was alive and whether one
of those dealt first incoming HP before the next outgoing HP. These
identity checks are outcomes only. Fired counts another gunshot through
+32 and Exposed counts Harm without firing again through that damage.
Residual, Rule and First_rule gain compares observed rate to predicted.

Response uses exact Dahlia poses after kills as outcomes only, with
one lateral quadrant active per cue type. Count 12..150 degree turns
toward versus away from that side of the screen at Cut ticks. Move uses
over 20 units lateral displacement, Prior the preceding 16-tick turn,
Change the signed turn minus Prior. Prehit excludes credit for turning
if already hit by that time. Death and missing later frames score zero.
Report the mean signed difference. Stable uses Quiet with less than 12
degrees of prior yaw change. A turn after a sound may reflect later events.

Matched is retrospective, never part of a forecast. Compare a nearest
hidden rival 45..135 degrees from gaze within 1100 units emitting the
cue with silent-sector controls. For steps exclude same-side gun cues.
Require unchanged HP, under 12 degrees prior yaw change and no current
screen. Match greedily without replacement within side across different
rounds, within 180 units and 22 degrees, favoring similar movement, health,
sight, readiness, support and map. Motion also limits both displacement
differences to 20 units. Report signed turn at +32 and first-harm rate
contrasts. Series intervals use fixed matches with centered contributions.

Strict folds exclude both teams, event and map. Teams allows shared maps,
Maps excludes only map. Overlapping ratios are sensitivity checks. Positive
gain favors the named model, except calibration is observed minus predicted.
Intervals resample series, holding fits fixed. Alerts take the first crossing
per round and break simultaneous ties by score then original order. Report
median lead on hits. No causal effect of retreat or any other action inferred.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from zephyrview16 import gaze


def norm(x):
    return np.linalg.norm(x, axis=-1)


def load():
    parts = []
    for n in range(4):
        with np.load(OUT / f"camelliacue-{n}-local.npz") as f:
            parts.append(dict(f))
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.argsort(data["ix"])
    np.testing.assert_array_equal(data["ix"][order], np.arange(len(order)))
    r, tick, i, j = data["kills"][order].T
    raw = np.load(OUT / "popfire-local.npz")["events"]
    good = (
        (raw[:, 4] == 1) & (raw[:, 5] == 1) & (raw[:, 2] >= 0) & (raw[:, 3] >= 0) & (raw[:, 2] // 5 != raw[:, 3] // 5)
    )
    np.testing.assert_array_equal(data["kills"][order], raw[good, :4])
    live = data["x"][order, 1, :, 5] > 0
    valid = (
        live[np.arange(len(r)), i]
        & (live & (np.arange(10) // 5 != i[:, None] // 5)).any(1)
        & (data["remaining"][order] > 0)
    )
    with np.load(OUT / "camelliacue-grid-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], data["kills"][order])
        geom = f["geom"][valid]
    out = {k: v[order[valid]] for k, v in data.items() if k in ("seconds", "x", "weapon", "helmet")}
    out.update(
        idx=np.flatnonzero(valid), r=r[valid], j=j[valid], tick=tick[valid], i=i[valid], live=live[valid], geom=geom
    )
    assert (out["seconds"] > 0.25).all() and (out["x"][:, 0, :, 5][out["live"]] > 0).all()
    return out, raw


def times(t, raw, d):
    r, i, clock = t["r"], t["i"], t["tick"]
    n = len(r)
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    incoming, outgoing, death, killed, frag = np.full((5, n), 999)
    counts = np.zeros(n, int)
    fire = np.full(n, 999)
    sounds = np.zeros((n, 10, 2, 2, 4), bool)
    own = np.zeros((n, 10, 2, 2))
    # Anonymous alternatives. No source metadata retained except labels for audit.
    volume = np.zeros((n, 2, 2))
    rotated = np.zeros((n, 4, 2, 2, 4), bool)
    emitters = np.zeros((n, 10, 2), bool)
    diagnostic = np.zeros((n, 5), bool)
    slot = np.arange(10)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, gun, kind, dmg = raw[a:b].T
        dt = tick - clock[k]
        future = (dt > 0) & (dt <= 128)
        opp = future & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        hp = opp & (kind == 0) & (dmg > 0)
        fall = opp & (kind == 1)
        received = hp & (dst == i[k])
        fire[k] = dt[future & (kind == 2) & (gun == 1) & (src == i[k])].min(initial=999)
        counts[k] = len(np.unique(src[received]))
        for key, eligible in [
            (incoming, received),
            (outgoing, hp & (src == i[k])),
            (death, future & (kind == 1) & (dst == i[k])),
            (killed, fall & (dst == i[k])),
            (frag, fall & (src == i[k])),
        ]:
            key[k] = dt[eligible].min(initial=999)
        recent = (dt > -16) & (dt <= 0) & (src >= 0) & ((kind == 3) | ((kind == 2) & (gun == 1)))
        who = src[recent]
        age = -dt[recent]
        channel = (kind[recent] == 2).astype(int)
        np.add.at(own[k], (who, channel, age // 8), 1)
        # Only presence bits after radius and angle filtering are retained.
        start, end = t["x"][k, :, :, :3]
        end = np.where((norm(end) == 0)[:, None], start, end)
        loc = end + (start - end) * age[:, None, None] / 16
        delta = loc[np.arange(len(who)), who, None] - loc
        near = (norm(delta) <= np.where(channel, 2000, 1100)[:, None]) & (who[:, None] != slot)
        angle = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - t["x"][k, 1, :, 3]
        sector = ((angle + 45) % 360 // 90).astype(int)
        emit, ear = np.where(near)
        bits = np.zeros((2, 10, 2, 2, 4), bool)
        bits[(who[emit] // 5 == ear // 5).astype(int), ear, channel[emit], age[emit] // 8, sector[emit, ear]] = True
        sounds[k] = bits[0] & ~bits[1].any(3, keepdims=True)
        # Shift orientation, use previous bearing, and omit kill-tick events.
        take = i[k]
        use = near[:, take] & ~bits[1, take, channel, age // 8].any(1)
        emitters[k, who[use], channel[use]] = True
        np.add.at(volume[k], (channel[use], age[use] // 8), 1)
        prior = t["x"][k, 1, take, 3] - t["x"][k, 0, take, 3]
        for m, offset in enumerate([15, -15, prior, 0]):
            keep = use & (age > 0 if m == 3 else True)
            rotated[
                k, m, channel[keep], age[keep] // 8, ((angle[keep, take] + offset + 45) % 360 // 90).astype(int)
            ] = True
        # Source identity is examined only as retrospective ground truth.
        lateral = use & (channel == 1) & (sector[:, take] != 0)
        shooter = who[lateral]
        survivors = shooter[t["live"][k, shooter]]
        new_source = np.isin(src, survivors)
        hit_from = new_source & received & (dt == incoming[k])
        death_from = new_source & fall & (dt == killed[k]) & (dst == take)
        diagnostic[k] = (
            len(survivors) > 0,
            hit_from.any(),
            death_from.any(),
            (age[lateral] == 0).any(),
            len(np.unique(shooter)) >= 2,
        )
    t.update(emitters=emitters, fire=fire, volume=volume, rotated=rotated, diag=diagnostic)
    first_hit = incoming < outgoing
    died = death <= 128
    lost = d.win.to_numpy()[r] != (i < 5)
    labels = dict(
        harm=first_hit,
        delayed=first_hit & (incoming >= 64),
        death=died,
        punish=killed < frag,
        escape=first_hit & ~died,
        double=(frag <= 128) & ~died,
        loss=lost,
        multiple=counts > 1,
    )
    t.update(
        own=own,
        sounds=sounds,
        wait=dict(harm=incoming, delayed=incoming, death=death, punish=killed, escape=incoming, double=frag),
        frag=frag,
        incoming=incoming,
        outgoing=outgoing,
        death=death,
    )
    return labels


def design(t):
    i = t["i"]
    n = len(i)
    row = np.arange(n)
    x = t["x"][:, 1].astype(float)
    old = t["x"][:, 0].astype(float)
    k = x[row, i]
    prev = old[row, i]
    side = np.arange(10) // 5 == i[:, None] // 5
    live = t["live"]
    ally = live & side & (np.arange(10) != i[:, None])
    count = ally.sum(1)
    enemies = (live & ~side).sum(1)
    arm = gaze(k)
    delta = x[:, :, :3] - k[:, None, :3]
    gap = norm(delta)
    near = np.where(ally, gap, 9999)
    peer = np.where(count > 0, near.argmin(1), i)
    alignment = (delta * arm[:, None]).sum(2) / np.maximum(1, gap)
    speed = x[:, :, :3] - old[:, :, :3]
    rel = norm(old[:, :, :3] - prev[:, None, :3]) - gap
    fired = t["own"][:, :, 1].sum(2)
    motion = t["own"][:, :, 0].sum(2)
    recent = t["own"][row, i]

    def pool(z):
        return (z * ally).sum(1) / np.maximum(1, count)

    def top(z):
        return (z * ally).max(1)

    gun = t["weapon"][:, 1]
    available = (gun != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    scoped = np.isin(gun[row, i], ["awp", "ssg08", "scar20", "g3sg1"])
    rifle = np.isin(gun[row, i], ["ak47", "m4a1", "m4a1_silencer", "aug", "sg556", "galilar", "famas"])
    ready = available[row, i]
    weapon = k[:, 8].clip(0, 30)
    slow = norm(speed[row, i]) < 12
    face = (arm * gaze(prev)).sum(1)
    shift = (speed[row, i] * arm).sum(1) / 60
    kit = np.c_[
        np.ones(n),
        i < 5,
        t["seconds"] / 90,
        k[:, 13],
        count / 4,
        enemies / 5,
        enemies == 1,
        count == 0,
        k[:, 5] / 100,
        k[:, 5] < 35,
        (prev[:, 5] - k[:, 5]) / 100,
        k[:, 6] / 100,
        k[:, 7] / 5000,
        t["helmet"][row, 1, i],
        weapon / 30,
        weapon <= 3,
        k[:, 9:12],
        k[:, 14] > 0,
        prev[:, 14] > 0,
        ready,
        scoped,
        rifle,
        recent.reshape(n, -1),
        norm(speed[row, i]) / 60,
        slow,
        shift,
        face,
        abs(k[:, 4]) / 45,
    ]
    close = np.exp(-gap / 520)
    line = t["geom"][:, 1, :, :, 1][row, i]
    cover = np.c_[
        pool(x[:, :, 5]) / 100,
        pool(x[:, :, 7]) / 5000,
        pool(available),
        pool(fired > 0),
        pool(motion > 0),
        top(close),
        pool(close),
        top(close * available),
        top(close * (fired > 0)),
        top(close * line),
        pool(line),
        top(close * (alignment > 0.5)),
        pool(rel) / 100,
        top(close * (rel > 20)),
        top(close * (x[:, :, 14] > 0)),
        top(close * (norm(speed) > 36)),
    ]
    # All opposing geometry is gated by estimated sight. Only aggregates.
    g = t["geom"]
    shown = (g[:, :, :, :, 3] > 0) & ~side[:, None, None, :]
    selfseen = shown[row, :, i]
    seen = selfseen[:, 1].any(1)
    was = selfseen[:, 0].any(1)
    left = selfseen[:, 0]
    refreshed = selfseen[:, 1] & ~selfseen[:, 0]
    shared = (shown[:, 1] & ally[:, :, None]).any(1)
    danger = (g[row, 1, i, :, 6] * selfseen[:, 1]).max(1)
    sight = np.c_[
        seen,
        was,
        selfseen.sum(2),
        (left.sum(1) >= 2),
        refreshed.any(1),
        (left & selfseen[:, 1]).any(1),
        danger,
        (g[row, 1, i, :, 7] * selfseen[:, 1]).max(1),
        seen * ready,
        seen * slow,
        seen * scoped,
        seen * (k[:, 5] < 35),
    ]
    helpview = np.c_[
        shared.any(1),
        shared.sum(1),
        (shared & selfseen[:, 1]).any(1),
        (shared & ~selfseen[:, 1]).any(1),
        top(close * shown[:, 1].any(2)),
        pool(shown[:, 1].any(2)),
        pool(shown[:, 0].any(2)),
        top(close * shown[:, 1].any(2) * available),
    ]
    bits = t["sounds"]
    totals = bits.any(-1)
    own = bits[row, i]
    personal = totals[row, i]

    def basic(a):
        flag = a.any(2)
        return np.c_[
            a.reshape(n, -1), flag * seen[:, None], flag * ready[:, None], flag * slow[:, None], flag * scoped[:, None]
        ]

    def facing(a):
        off = a[:, :, :, 1:].any(3)
        both = a.any(2).sum(2) > 1
        across = a[:, :, :, 2].any(2)
        return np.c_[
            off.reshape(n, -1),
            both,
            across,
            off.any(2) * seen[:, None],
            off.any(2) * ready[:, None],
            off.any(2) * slow[:, None],
        ]

    team = np.column_stack([pool(totals[:, :, s, b]) for s in range(2) for b in range(2)])
    spread = np.column_stack([pool(bits[:, :, s, b, 1:].any(2)) for s in range(2) for b in range(2)])
    blocks = dict(
        kit=kit,
        cover=cover,
        sight=sight,
        help=helpview,
        pulse=basic(personal),
        team=team,
        sector=facing(own),
        spread=spread,
        wrong=facing(bits[row, peer]),
        lag=facing(own[:, :, 1:]),
        latest=facing(own[:, :, :1]),
        rot=facing(np.roll(own, 1, axis=-1)),
        peer=basic(totals[row, peer]),
        prior=basic(personal[:, :, 1:]),
        new=basic(personal[:, :, :1]),
    )
    assert not np.any(t["diag"][:, 0] & ~own[:, 1, :, 1:].any((1, 2)))
    # Strong unordered controls know the number of emissions and how many
    # occupied sectors, but not their relation to gaze. Two guns in a bin
    # need not mean two different emitters.
    vol = t["volume"]
    sectors = own.any(2).sum(2)
    many = sectors > 1
    blocks.update(
        volume=np.c_[vol.reshape(n, -1), vol.sum(2) > 1, vol.sum(2) > 2],
        breadth=np.c_[many, many * seen[:, None], many * ready[:, None], many * slow[:, None]],
        gun=facing(own[:, 1:]),
        step=facing(own[:, :1]),
    )
    for z, key in enumerate(["plus", "minus", "previous", "before"]):
        blocks[key] = facing(t["rotated"][:, z, 1:])
    cols = {}
    a = 0
    for key, z in blocks.items():
        cols[key] = np.arange(a, a + z.shape[1])
        a += z.shape[1]
    values = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(values).all()
    base = "kit cover sight help"
    names = dict(
        state="kit cover",
        silent=base,
        own="kit sight pulse sector",
        counts=base + " pulse team",
        direction=base + " pulse team sector spread",
        peer=base + " pulse team wrong spread",
        old=base + " pulse team lag spread",
        recent=base + " pulse team latest spread",
        rotated=base + " pulse team rot spread",
        noself=base + " team spread",
        other=base + " team peer wrong spread",
        early=base + " team prior lag spread",
        fresh=base + " team new latest spread",
        personal=base + " pulse sector",
        noview="kit cover pulse team sector spread",
        noally=base + " pulse team sector",
    )
    counts = base + " pulse team volume"
    spread_model = counts + " breadth"
    names.update(volume=counts, breadth=spread_model, guns=counts + " gun", steps=counts + " step")
    for key in ("gun", "step", "plus", "minus", "previous", "before"):
        names[key] = spread_model + " " + key
    forms = {name: np.concatenate([cols[k] for k in seq.split()]) for name, seq in names.items()}
    t.update(
        seen=seen,
        was=was,
        shared=shared.any(1),
        solo=count == 0,
        threats=selfseen[:, 1].sum(1),
        ready=ready,
        sector=own[:, :, :, 1:].any((1, 2, 3)),
        gunoff=own[:, 1, :, 1:].any((1, 2)),
        stepoff=own[:, 0, :, 1:].any((1, 2)),
        gun=personal[:, 1].any(1),
        step=personal[:, 0].any(1),
        hp=k[:, 5],
        slow=slow,
        root=top(close),
    )
    t.update(
        multi=many[:, 1],
        multiple_step=many[:, 0],
        intact=prev[:, 5] == k[:, 5],
        prior_off=t["rotated"][:, 3, 1, :, 1:].any((1, 2)),
        ally_off=(bits[:, :, :, :, 1:].any((2, 3, 4)) & ally).any(1),
        sound_n=vol[:, 1].sum(1),
    )
    return values, forms


def forecast(d, t, m, forms, y):
    r = t["r"]
    labels = np.column_stack(list(y.values())).astype(float)
    groups = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, g = np.unique(groups, return_index=True, return_inverse=True)
    blocks = [np.flatnonzero(g == q) for q in range(len(ix))]
    gg = np.stack([m[k].T @ m[k] for k in blocks])
    dst = np.stack([m[k].T @ labels[k] for k in blocks])
    for split in ["strict", "teams", "maps"]:
        if split == "maps":
            arena = d["map"].to_numpy()[r[ix]]
            folds = [(arena != v, arena == v) for v in np.unique(arena)]
        else:
            folds = list(partners(d, r[ix], 0, "both", split == "strict"))
        np.testing.assert_array_equal(sum(te.astype(int) for tr, te in folds), np.ones(len(ix)))
        pred = {k: np.zeros_like(labels) for k in forms}
        for tr, te in folds:
            stat = gg[tr].sum(0)
            cov = dst[tr].sum(0)
            rows = np.flatnonzero(te[g])
            for name, c in forms.items():
                penalty = np.eye(len(c)) * 25
                penalty[0, 0] = 0
                w = np.linalg.solve(stat[np.ix_(c, c)] + penalty, cov[c])
                pred[name][rows] = (m[np.ix_(rows, c)] @ w).clip(0, 1)
        yield split, {name: dict(zip(y, v.T, strict=True)) for name, v in pred.items()}


def evaluate(d, t, y, split, p, rows):
    r = t["r"]
    tick = t["tick"]
    n = len(r)
    all_rows = np.ones(n, bool)
    initial = first(r, tick, np.zeros(n), all_rows)
    groups = {"all": all_rows}
    if split == "strict":
        groups.update(
            first=np.isin(np.arange(n), initial),
            blind=~t["seen"],
            supported=~t["solo"],
            flank=t["sector"],
            sight=t["seen"],
        )
    for scope, eligible in groups.items():
        ids = np.flatnonzero(eligible)
        stats = bootstrap(d, r[ids])
        for key, actual in y.items():
            if (scope != "all" or split != "strict") and key not in ("harm", "delayed", "death", "punish"):
                continue

            def loss(model, ids=ids, key=key, actual=actual):
                return (actual[ids] - p[model][key][ids]) ** 2

            tests = [
                ("counts", ["counts", "direction"]),
                (
                    "direction",
                    ["state", "silent", "own", "peer", "rotated", "noself", "other", "personal", "noview", "noally"],
                ),
                ("recent", ["old"]),
                ("fresh", ["early"]),
            ]
            if scope != "all" or split != "strict":
                tests = [
                    ("counts", ["counts", "direction"]),
                    ("direction", ["silent", "peer", "rotated", "noview"]),
                    ("recent", ["old"]),
                ]
            if key in ("harm", "death", "delayed", "punish", "loss") and scope in ("all", "blind", "first"):
                tests.extend(
                    [
                        ("volume", ["breadth", "guns", "steps"]),
                        ("breadth", ["gun", "step"]),
                        ("gun", ["previous", "before", "plus", "minus"]),
                    ]
                )
            for ref, targets in tests:
                baseline = loss(ref)
                for model in targets:
                    score = loss(model)
                    rows.append(
                        dict(
                            split=split,
                            test="brier",
                            scope=scope,
                            label=key,
                            model=model,
                            ref=ref,
                            n=len(ids),
                            hits=actual[ids].sum(),
                            rate=actual[ids].mean(),
                            pred=p[model][key][ids].mean(),
                            brier=score.mean(),
                            **stats(baseline - score),
                        )
                    )
    if split != "strict":
        return
    for key, cuts in dict(
        harm=[0.30, 0.45, 0.60],
        delayed=[0.10, 0.15, 0.2],
        death=[0.25, 0.4, 0.55],
        punish=[0.25, 0.40],
        double=[0.15, 0.25],
    ).items():
        for model in ["counts", "direction", "guns"]:
            value = p[model][key]
            for cut in cuts:
                for scope, eligible in [("all", all_rows), ("blind", ~t["seen"])]:
                    k = first(r, tick, value, eligible & (value >= cut))
                    if len(k) < 12:
                        continue
                    hit = k[y[key][k]]
                    wait = t["wait"][key][hit]
                    rows.append(
                        dict(
                            split=split,
                            test="calls",
                            scope=scope,
                            label=key,
                            model=model,
                            cut=cut,
                            n=len(k),
                            rounds=len(np.unique(r[eligible])),
                            hits=len(hit),
                            pred=value[k].mean(),
                            rate=y[key][k].mean(),
                            lead=np.median(wait) / 64 if len(hit) else np.nan,
                            half=(wait >= 32).sum(),
                            long=(wait >= 64).sum(),
                            death=y["death"][k].sum(),
                            double=y["double"][k].sum(),
                            loss=y["loss"][k].sum(),
                            **bootstrap(d, r[k])(y[key][k] - value[k]),
                        )
                    )
                    if (scope, key, model, cut) == ("blind", "harm", "direction", 0.30):
                        for state in [y["delayed"] & y["punish"], y["double"] & ~y["harm"]]:
                            pool = k[state[k] & t["sector"][k]]
                            if len(pool):
                                a = pool[value[pool].argmax()]
                                print(
                                    "case r,tick,slot,p,hp,off step/gun,ally view,next incoming,outgoing,death,frag",
                                    r[a],
                                    tick[a],
                                    t["i"][a],
                                    value[a],
                                    t["hp"][a],
                                    t["stepoff"][a],
                                    t["gunoff"][a],
                                    t["shared"][a],
                                    t["incoming"][a],
                                    t["outgoing"][a],
                                    t["death"][a],
                                    t["frag"][a],
                                )
    k = first(r, tick, np.zeros(n), t["multi"] & ~t["seen"])
    for flag in [y["delayed"] & y["punish"] & t["diag"][:, 1], y["double"] & ~y["harm"]]:
        v = k[flag[k]]
        if len(v):
            a = v[p["direction"]["harm"][v].argmax()]
            print(
                "multi case r,tick,i,hp,p,in,out,shot,death,frag",
                r[a],
                tick[a],
                t["i"][a],
                t["hp"][a],
                p["direction"]["harm"][a],
                t["incoming"][a],
                t["outgoing"][a],
                t["fire"][a],
                t["death"][a],
                t["frag"][a],
            )
    for cue in ["step", "gun"]:
        for scope, eligible in [("all", all_rows), ("blind", ~t["seen"]), ("none", ~t["seen"] & ~t["shared"])]:
            for suffix in ["front", "off"]:
                mask = t[cue + "off"]
                k = np.flatnonzero(eligible & t[cue] & (mask if suffix == "off" else ~mask))
                if len(k) < 16:
                    continue
                for key in ("harm", "death", "delayed", "double", "multiple"):
                    value = p["counts"][key]
                    rows.append(
                        dict(
                            split=split,
                            test="residual",
                            scope=scope,
                            label=key,
                            model=cue + "_" + suffix,
                            n=len(k),
                            hits=y[key][k].sum(),
                            pred=value[k].mean(),
                            rate=y[key][k].mean(),
                            **bootstrap(d, r[k])(y[key][k] - value[k]),
                        )
                    )


def diagnostics(d, t, y, p, rows):
    n = len(t["r"])
    r = t["r"]
    tick = t["tick"]
    diag = t["diag"]
    event = t["gunoff"]
    blind = ~t["seen"]
    any_clock = np.ones(n, bool)
    quiet = blind & ~t["shared"] & t["intact"]
    # Identical prospective eligibility for rule comparisons and held scores.
    for label, flag in {
        "off": event,
        "multi": t["multi"],
        "single": event & ~t["multi"],
        "precue": t["prior_off"],
        "step": t["stepoff"] & ~event,
        "front": t["gun"] & ~event,
    }.items():
        for scope, who in {"all": any_clock, "blind": blind, "intact": blind & t["intact"], "quiet": quiet}.items():
            for mode in ["rule", "first_rule"]:
                ids = np.flatnonzero(flag & who)
                if mode == "first_rule":
                    ids = first(r, tick, np.zeros(n), flag & who)
                if len(ids) < 10:
                    continue
                actual = y["harm"][ids]
                lag = t["incoming"][ids][actual]
                stats = bootstrap(d, r[ids])
                rows.append(
                    dict(
                        split="strict",
                        test=mode,
                        scope=scope,
                        label="harm",
                        model=label,
                        n=len(ids),
                        rounds=len(np.unique(r[who])),
                        hits=actual.sum(),
                        lead=np.median(lag) / 64 if len(lag) else np.nan,
                        half=(lag >= 32).sum(),
                        long=(lag >= 64).sum(),
                        death=y["death"][ids].sum(),
                        double=y["double"][ids].sum(),
                        loss=y["loss"][ids].sum(),
                        off_live=diag[ids, 0].sum(),
                        off_hit=(diag[ids, 1] & actual).sum(),
                        off_kill=diag[ids, 2].sum(),
                        same_tick=diag[ids, 3].sum(),
                        fired=(t["fire"][ids] <= 32).sum(),
                        exposed=((t["fire"][ids] > t["incoming"][ids]) & actual).sum(),
                        pred=p["volume"]["harm"][ids].mean(),
                        sector_pred=p["guns"]["harm"][ids].mean(),
                        rate=actual.mean(),
                        **stats(actual - p["volume"]["harm"][ids]),
                    )
                )
    # Compare new gun cues at the same pulse volume and no current sight.
    for count in [1, 2, 3]:
        for flag, mask in [("front", ~event), ("off", event & ~t["multi"]), ("multi", t["multi"])]:
            ids = np.flatnonzero(blind & mask & (t["sound_n"].clip(max=3) == count))
            if len(ids) < 8:
                continue
            actual = y["harm"][ids]
            rows.append(
                dict(
                    split="strict",
                    test="volume",
                    scope="blind",
                    label="harm",
                    cut=count,
                    model=flag,
                    n=len(ids),
                    hits=actual.sum(),
                    rate=actual.mean(),
                    pred=p["volume"]["harm"][ids].mean(),
                    off_live=diag[ids, 0].sum(),
                    off_hit=(diag[ids, 1] & actual).sum(),
                    **bootstrap(d, r[ids])(actual - p["volume"]["harm"][ids]),
                )
            )


def reactions(d, t, y, rows):
    # Exact kill-aligned post-pause poses only enter retrospective outcomes.
    r = t["r"]
    mapped = np.ones(len(r), bool)
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f:
            parts.append(dict(f))
    ix = np.concatenate([q["ix"] for q in parts])
    order = ix.argsort()
    np.testing.assert_array_equal(ix[order], np.arange(len(ix)))
    ids = order[t["idx"]]
    np.testing.assert_array_equal(np.concatenate([q["kills"] for q in parts])[ids], np.c_[r, t["tick"], t["i"], t["j"]])
    x = np.concatenate([q["x"] for q in parts])[ids]
    np.testing.assert_allclose(x[:, 3], t["x"][:, 1])
    del parts
    row = np.arange(len(r))
    now = t["x"][row, 1, t["i"]]
    old = t["x"][row, 0, t["i"]]
    sides = t["sounds"][row, t["i"]].any(2)[:, :, [1, 3]]

    def wrap(x):
        return (x + 180) % 360 - 180

    def signed(angle):
        return np.where((abs(angle) >= 12) & (abs(angle) <= 150), np.sign(angle), 0.0)

    for channel, label in [(1, "gun"), (0, "step")]:
        positive = sides[:, channel, 0]
        lateral = positive ^ sides[:, channel, 1]
        sign = np.where(positive, 1, -1)
        prior = signed(sign * wrap(now[:, 3] - old[:, 3]))
        yaw = np.deg2rad(now[:, 3])
        axis = np.c_[-np.sin(yaw), np.cos(yaw)] * sign[:, None]
        for elapsed in [8, 16, 32, 48]:
            dt = np.full(len(r), elapsed)
            future = x[row, 3 + elapsed // 8, t["i"]]
            alive = (future[:, 5] > 0) & (t["death"] > dt)
            if label == "gun" and elapsed == 32:
                audit(d, t, y, mapped, dt, alive, future, rows)
            turn = signed(sign * wrap(future[:, 3] - now[:, 3])) * alive
            movement = ((future[:, :2] - now[:, :2]) * axis).sum(1)
            move = (abs(movement) > 20) * np.sign(movement) * alive
            for scope, sub in [
                ("blind", ~t["seen"]),
                ("intact", ~t["seen"] & t["intact"]),
                ("stable", ~t["seen"] & t["intact"] & (abs(wrap(now[:, 3] - old[:, 3])) < 12) & ~t["shared"]),
            ]:
                k = np.flatnonzero(mapped & lateral & sub)
                if len(k) < 12:
                    continue
                stats = bootstrap(d, r[k])
                for action, v in [
                    ("turn", turn),
                    ("move", move),
                    ("prior", prior),
                    ("change", turn - prior),
                    ("prehit", turn * (t["incoming"] > dt)),
                ]:
                    rows.append(
                        dict(
                            split="strict",
                            test="response",
                            scope=scope,
                            label=action,
                            model=label,
                            cut=elapsed,
                            n=len(k),
                            hits=(v[k] > 0).sum(),
                            opposite=(v[k] < 0).sum(),
                            observed=alive[k].sum(),
                            first_harm=y["harm"][k].sum(),
                            fired=(t["fire"][k] <= dt[k]).sum(),
                            **stats(v[k]),
                        )
                    )


def audit(d, t, y, mapped, dt, alive, future, rows):
    """Retrospective geometry check only. Never called inside a forecast."""
    i = t["i"]
    row = np.arange(len(i))
    r = t["r"]
    pose = t["x"][:, 1]
    old = t["x"][:, 0]
    own = pose[row, i]
    past = old[row, i]
    rivals = t["live"] & (np.arange(10) // 5 != i[:, None] // 5)
    delta = pose[:, :, :3] - own[:, None, :3]
    gap = norm(delta)
    target = np.where(rivals, gap, np.inf).argmin(1)
    dist = gap[row, target]

    def turn(a):
        return (a + 180) % 360 - 180

    heading = turn(np.rad2deg(np.arctan2(delta[row, target, 1], delta[row, target, 0])) - own[:, 3])
    direction = np.sign(heading)
    change = direction * turn(future[:, 3] - own[:, 3])
    prior = direction * turn(own[:, 3] - past[:, 3])
    result = alive * np.sign(change) * (abs(change) >= 12) * (abs(change) <= 150)
    moving = norm(own[:, :3] - past[:, :3])
    other = norm(pose[row, target, :3] - old[row, target, :3])
    side = i // 5
    arena = d["map"].to_numpy()[r]
    broad = (
        mapped
        & ~t["seen"]
        & (abs(heading) >= 45)
        & (abs(heading) < 135)
        & (dist <= 1100)
        & t["intact"]
        & (abs(prior) < 12)
    )
    gun_side = t["sounds"][row, i, 1, :].any(1)[row, np.where(direction > 0, 1, 3)]
    for channel, key in [(0, "step"), (1, "gun")]:
        cue = t["emitters"][row, target, channel]
        quiet = broad & ~t["gunoff"] & ~t["stepoff"]
        for variant in ("range", "motion"):
            use = broad & cue
            if not channel:
                use &= ~gun_side
            train = np.flatnonzero(use)
            cand = np.flatnonzero(quiet)
            valid = (
                (abs(dist[train, None] - dist[cand]) < 180)
                & (abs(abs(heading[train, None]) - abs(heading[cand])) < 22)
                & (side[train, None] == side[cand])
                & (r[train, None] != r[cand])
            )
            if variant == "motion":
                valid &= (abs(other[train, None] - other[cand]) < 20) & (abs(moving[train, None] - moving[cand]) < 20)
            metric = np.c_[
                dist / 100,
                abs(heading) / 12,
                prior / 8,
                moving / 30,
                other / 30,
                own[:, 5] / 100,
                t["shared"],
                t["was"],
                t["ready"],
                t["root"],
            ]
            a, b = np.where(valid)
            cost = norm(metric[train[a]] - metric[cand[b]]) + 0.5 * (arena[train[a]] != arena[cand[b]])
            pairs = []
            used = set()
            for k in np.argsort(cost, kind="stable"):
                lft, rgt = train[a[k]], cand[b[k]]
                if lft in used or rgt in used:
                    continue
                pairs.append((lft, rgt))
                used.update((lft, rgt))
            if len(pairs) < 10:
                continue
            tr, ct = np.array(pairs).T
            ids = np.r_[tr, ct]
            stats = bootstrap(d, r[ids])
            for title, val in {
                "turn": result,
                "harm": y["harm"],
                "prior": prior,
                "distance": dist,
                "motion": other,
            }.items():
                v = val.astype(float)
                mean = np.r_[v[tr] - v[tr].mean(), v[ct].mean() - v[ct]]
                diff = v[tr].mean() - v[ct].mean()
                z = stats(2 * mean + diff)
                rows.append(
                    dict(
                        split="audit",
                        test="matched",
                        scope=variant,
                        label=title,
                        model=key,
                        n=len(tr),
                        rate=v[tr].mean(),
                        control=v[ct].mean(),
                        **z,
                    )
                )


def main():
    d = development()[0]
    t, raw = load()
    y = times(t, raw, d)
    m, forms = design(t)
    rows = []
    for split, p in forecast(d, t, m, forms, y):
        evaluate(d, t, y, split, p, rows)
        if split == "strict":
            diagnostics(d, t, y, p, rows)
            reactions(d, t, y, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "dahliaview.csv", index=False, float_format="%.8f")
    print(
        df.query("split=='strict' and scope=='all' and label=='harm' and test=='brier'")[
            ["model", "ref", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )
    print(
        df.query("test=='calls' and model=='direction' and label in ('harm','delayed')")[
            ["scope", "label", "cut", "n", "rounds", "hits", "pred", "rate", "lead", "half", "long"]
        ].to_string(index=False)
    )
    print(
        df.query("test=='residual' and scope=='blind' and label in ('harm','death','delayed')")[
            ["model", "label", "n", "pred", "rate", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
