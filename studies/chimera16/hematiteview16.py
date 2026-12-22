"""Hematite. Before our team's first shot, anticipate unsupported opening contact.

Primary: team Brier for a clean solo exchange, current step model versus
motion plus gun reports and friendly activity. Development preplant 5v5,
no estimated friendly screen at the last three half-second samples, zero
friendly firearm discharges since round start. No opponent state inputs.
The first cross-team firearm damage in the next five seconds must have one
unique pair. Require at least a second before ANY firearm discharge,
firearm HP or death. Solo means everyone else on the friendly side
stays silent from pause until one second after impact or round end.
The friendly actor can deal or take the hit. Early action, ties, short
rounds without contact and no contact count as failures.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from groveview16 import clock
from history16 import OUT
from quinceview16 import heading
from rotateroute16 import bootstrap
from varisciteview16 import ridge
from xyliaview16 import norm, sample


def prepare():
    d, t, _, _ = sample()
    r = t["r"]
    row = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rep = np.full(row.max() + 1, len(d))
    np.minimum.at(rep, row, np.arange(len(d)))
    raw = np.load(OUT / "popfire-local.npz")["events"]
    tick = clock(d)[r]
    lo, hi = np.searchsorted(raw[:, 0], [rep[row[r]], rep[row[r]] + 1])
    t["tick"] = tick
    keep = np.zeros(len(r), bool)
    gun, other, hurt, support, self_fire, reply, stop, fall = np.full((8, len(r)), 999)
    actor = np.full(len(r), -1)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, time, i, j, flag, kind, hp = raw[a:b].T
        dt = time - tick[k]
        shot = (flag == 1) & (kind == 2) & (i >= 0)
        team = i // 5 == t["side"][k]
        if (team & shot & (dt <= 0)).any():
            continue
        keep[k] = True
        fired = shot & (dt > 0)
        gun[k] = dt[fired].min(initial=999)
        death = (kind == 1) & (dt > 0)
        stop[k] = dt[death].min(initial=999)
        first_hp = t["lag"][k]
        if t["dealer"][k] < 0:
            continue
        initiator = t["dealer"][k] // 5 == t["side"][k]
        ally, enemy = (t["dealer"][k], t["victim"][k]) if initiator else (t["victim"][k], t["dealer"][k])
        actor[k] = ally
        end = first_hp + 64
        assist = team & (i != ally)
        inside = (dt > 0) & (dt <= end)
        other[k] = dt[inside & fired & assist].min(initial=999)
        self_fire[k] = dt[inside & fired & (i == ally)].min(initial=999)
        harmed = inside & (flag == 1) & (kind == 0) & (hp > 0) & (j == enemy)
        hurt[k] = dt[harmed & assist].min(initial=999)
        support[k] = dt[inside & fired & assist & (dt > first_hp)].min(initial=999)
        reply[k] = dt[harmed & assist & (dt > first_hp)].min(initial=999)
        fall[k] = dt[death & (j == ally) & inside].min(initial=999)
    t.update(
        actor=actor,
        gun_lag=gun,
        other=other,
        hurt=hurt,
        support=support,
        self_fire=self_fire,
        reply=reply,
        stop=stop,
        fall=fall,
    )
    t = {k: v[keep] for k, v in t.items()}
    lead = np.minimum.reduce([t["gun_lag"], t["lag"], t["stop"]])
    clean = lead >= 64
    eligible = (t["lag"] <= 320) & (t["actor"] >= 0)
    contact = clean & eligible
    joined = t["other"] < 999
    incoming = t["victim"] == t["actor"]
    active = t["self_fire"] < 999
    solo = contact & ~joined
    t.update(lead=lead, eligible=eligible)
    y = dict(
        solo=solo,
        paired=contact & joined,
        contact=contact,
        late_fire=clean & (t["shot"] <= 320),
        early=lead < 64,
        early_contact=eligible & (lead < 64),
        caught=solo & incoming,
        silent=solo & ~active,
        responds=contact & (t["support"] < 999),
        answers=contact & (t["reply"] < 999),
        backed=contact & (t["hurt"] < 999),
        live_answer=contact & (t["reply"] < t["fall"]),
        fatal=solo & (t["fall"] < 999),
        initiator_alive=solo & ~incoming & (t["fall"] == 999),
        win=t["won"],
    )
    assert np.array_equal(solo | y["paired"], contact)
    print(
        "cohort",
        len(r),
        keep.sum(),
        t["signal"].sum(),
        t["bits"].any((1, 2)).sum(),
        "labels",
        {k: int(v.sum()) for k, v in y.items()},
        flush=True,
    )
    return d, t, y


def cues(d, t):
    # Use raw step radius, source and listener position only inside
    # the proxy. Return anonymous occupied 125 ms bins and octants.
    raw = np.vstack(
        [np.load(OUT / "tideview_local" / f"{a}_{b}.npz")["rows"] for a, b in d.groupby(["series", "demo"]).indices]
    )
    r = t["r"]
    n = len(r)
    lookup = np.full((len(d), 2), -1)
    lookup[r, t["side"]] = np.arange(n)
    events = []
    for side in (0, 1):
        m = lookup[raw[:, 0].astype(int), side]
        events.append(np.c_[m[m >= 0], raw[m >= 0, 1:]])
    tab = np.vstack(events)
    a, src, age = tab[:, :3].T.astype(int)
    assert ((age >= 0) & (age < 128)).all()
    pose = t["pos"]
    assert np.all(pose[:, :, :, 5] > 0)
    b = age // 8
    xy = tab[:, None, 4:]
    friendly = src // 5 == t["side"][a]

    def interpolate(width):
        j = 16 - age // width * (width // 8)
        ratio = (age % width)[:, None, None] / width
        return pose[a, :, j, :3] * (1 - ratio) + pose[a, :, j - width // 8, :3] * ratio

    def reports(width):
        shift = xy - interpolate(width)
        active = (norm(shift) <= tab[:, 3, None]) & (t["team"][a] != src[:, None])
        event, listener = np.where(active)
        mask = np.zeros((n, 5, 16, 8), bool)
        blocked = np.zeros((n, 5, 16), bool)
        ref = pose[a[event], listener, 15 - b[event], 3]
        vec = shift[event, listener]
        angle = np.rad2deg(np.arctan2(vec[:, 1], vec[:, 0])) - ref
        sector = (((angle + 22.5) % 360) // 45).astype(int)
        ix = a[event], listener, b[event]
        mask[(*ix, sector)] = True
        np.logical_or.at(blocked, ix, friendly[event])
        mask[blocked] = False
        return mask, blocked

    coarse, _ = reports(32)
    high, blocked = reports(8)
    disagreement = (coarse.any(-1) != t["pulse"]).sum()
    assert disagreement <= 10, disagreement
    t["heard"] = high.any(-1)
    t["quadrant"] = high
    t["friendly"] = blocked
    t["source_step"] = np.zeros((n, 5, 16), bool)
    t["source_step"][a[friendly], src[friendly] % 5, b[friendly]] = True
    print(
        "8Hz cells",
        high.any(-1).sum(),
        "2Hz change",
        (high.any(-1) != t["pulse"]).sum(),
        "preexisting discrepancies",
        disagreement,
        flush=True,
    )


def features(d, t):
    r = t["r"]
    side = t["side"]
    n = len(r)
    sec = d.seconds.to_numpy()[r] / 100
    team = t["team"]
    x = t["state"]
    pose = t["pos"]
    with np.load(OUT / "mapopen-local.npz") as f:
        ix = np.full((len(d), 10), -1)
        ix[f["r"], f["j"]] = np.arange(len(f["r"]))
        a = ix[r[:, None], team]
        assert (a >= 0).all()
        area = f["x"][a].astype(float)
    current = pose[:, :, 16, :3]
    heading_now = heading(pose[:, :, 16, 3])
    step = current - pose[:, :, 12, :3]
    speed = norm(step) / 125
    friend = current[:, None] - current[:, :, None]
    gap = norm(friend)
    outer = ~np.eye(5, dtype=bool)
    w = outer * np.exp(-gap / 500)
    closeness = norm(friend + step[:, None] - step[:, :, None])
    attention = (friend[:, :, :, :2] * heading_now[:, :, None]).sum(3) / gap.clip(1)
    facing = (heading_now[:, :, None] * heading_now[:, None]).sum(-1)
    shooting = t["bits"]
    own = t["source_step"]
    friendly = t["friendly"]

    def compact(c):
        return np.stack([c[:, :, :4].sum(2) / 4, c[:, :, 4:8].sum(2) / 4, c[:, :, :8].any(2)], axis=2)

    stance = np.stack(
        [
            x[:, :, 5] / 100,
            x[:, :, 6] / 100,
            x[:, :, 7] / 5000,
            t["armed"],
            t["injured"],
            speed,
            w.sum(2),
            w.max(2),
            (w * attention).sum(2),
            (w * facing).sum(2),
            (outer * np.exp(-closeness / 500)).max(2),
            ((closeness - gap) * w).sum(2) / 125,
            (w * t["armed"][:, None]).sum(2),
            area[:, :, 1] / 16,
            area[:, :, 2] / 16,
            area[:, :, 3] / 8,
            area[:, :, 5] / 8,
            area[:, :, 8] / 8,
        ],
        axis=2,
    )
    state = np.concatenate([stance, t["motion"], t["previous"][:, :, :7], compact(own), compact(friendly)], 2)
    public = np.c_[np.ones(n), sec, sec**2, side, sec * side, sec < 0.2, sec > 0.45]

    def pool(z):
        return np.c_[z.mean(1), z.max(1)]

    gun = np.concatenate([compact(shooting), compact(t["close"])], axis=2)
    no_cue = np.c_[public, pool(state)]
    motion = np.c_[no_cue, pool(gun)]

    def steps(bits):
        v = bits.any(2)
        many = bits.sum(1)
        recent = bits.any(1)
        return np.c_[
            pool(compact(bits)),
            recent.sum(1) / 4,
            many.max(1),
            (many > 1).sum(1) / 4,
            (recent[:, 1:] & recent[:, :-1]).sum(1) / 4,
            v.sum(1) / 5,
            v.any(1) * side,
            v.any(1) * sec,
            ((many == 1).sum(1) > 0),
            ((many > 1).sum(1) > 0),
            v.any(1) * t["bits"].any((1, 2)),
        ]

    def matching(q, offset=0):
        has = q.any(-1)
        k = has.argmax(2)
        ix = np.arange(n)[:, None], np.arange(5)
        b = q[*ix, k]
        # Relative to the listener's yaw just before the reporting bin.
        u = heading(np.arange(8) * 45)
        axis = b @ u / b.sum(2).clip(1)[:, :, None]
        prior = pose[*ix, 15 - k - offset, 3]
        origin = heading(prior)
        left = np.stack([-origin[:, :, 1], origin[:, :, 0]], axis=2)
        direction = origin * axis[:, :, :1] + left * axis[:, :, 1:]
        current = (direction * heading_now).sum(2)
        old = (origin * direction).sum(2)
        lead = (step[:, :, :2] * direction).sum(2) / 125
        support = (direction[:, :, None] * heading_now[:, None]).sum(-1)
        cover = (w * support).sum(2)
        active = has.any(2)
        return np.stack(
            [
                current,
                current - old,
                lead,
                old,
                cover,
                active * (w * t["armed"][:, None]).sum(2),
                active * speed,
                active * t["armed"],
                active * (area[:, :, 5] / 8),
                active * area[:, :, 1] / 16,
                active * (w * active[:, None]).sum(2),
                active * k / 8,
                active * (current > 0.7),
                active * (old < 0.3) & (current > 0.7),
            ],
            2,
        )

    pulse = t["heard"]
    q = t["quadrant"][:, :, :8]
    timing = steps(pulse[:, :, :8])
    directional = matching(q)
    team = np.c_[motion, timing]
    forms = dict(
        body=no_cue,
        gun=motion,
        step=np.c_[no_cue, timing],
        current=team,
        stale=np.c_[motion, steps(pulse[:, :, 8:])],
        direction=np.c_[team, pool(directional)],
        rotated=np.c_[team, pool(matching(np.roll(q, 1, axis=1)))],
        mirror=np.c_[team, pool(matching(q[:, :, :, -np.arange(8)]))],
    )
    t["reported"] = pulse[:, :, :8].any((1, 2))
    t["busy"] = shooting.any((1, 2))
    t["heard_now"] = pulse[:, :, :8].any(2)
    t["turned"] = (directional[:, :, 1] > 0.3) & (directional[:, :, 0] > 0.7)
    own = np.concatenate([state, gun], 2)
    kinematic = np.concatenate([own, compact(pulse[:, :, :8])], 2)
    t["actor_inputs"] = dict(
        body=own,
        timing=kinematic,
        direction=np.concatenate([kinematic, directional], 2),
        rotated=np.concatenate([kinematic, matching(np.roll(q, 1, axis=1))], 2),
        mirror=np.concatenate([kinematic, matching(q[:, :, :, -np.arange(8)])], 2),
    )
    # Stricter role controls retain 8-Hz timing and interaction
    # between reporting and the actor's speed, gear, exposure and
    # teammate position regardless of the bearing condition.
    nonangle = [5, 6, 7, 8, 9, 10, 11]
    angle = [0, 1, 2, 3, 4, 12, 13]
    rigid = np.concatenate([kinematic, pulse[:, :, :8], directional[:, :, nonangle]], 2)
    nplayer = t["actor_inputs"]
    nplayer["rigid"] = rigid

    def add(q, offset=0):
        return np.concatenate([rigid, matching(q, offset)[:, :, angle]], 2)

    nplayer["now"] = add(q)
    nplayer["prior"] = add(t["quadrant"][:, :, 8:], 8)
    nplayer["peer"] = add(np.roll(q, 1, axis=1))
    # Keep angular variation while erasing its alignment relative
    # to the scene by assigning a seeded nuisance rotation per listener.
    rot = np.random.default_rng(198).integers(0, 8, (n, 5, 1, 1))
    nplayer["scramble"] = add(np.take_along_axis(q, (np.arange(8) + rot) % 8, axis=3))
    # Exploratory carry-over. Give every variant pulse timing and
    # motion interactions for BOTH seconds. Erode coincidence between
    # cue age and direction before assessing later alignment.
    older = matching(t["quadrant"][:, :, 8:], 8)
    past = np.concatenate([rigid, pulse[:, :, 8:], older[:, :, nonangle]], 2)
    a, b = directional[:, :, angle], older[:, :, angle]
    nplayer["track_base"] = past
    nplayer["track_now"] = np.concatenate([past, a], 2)
    nplayer["track_prior"] = np.concatenate([past, b], 2)
    nplayer["track_start"] = np.concatenate([past, a[:, :, [3]], b[:, :, [3]]], 2)
    nplayer["track"] = np.concatenate([past, a, b], 2)
    return forms


def estimate(d, t, y, forms):
    r = t["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[ix]]
    folds = dict(
        strict=list(partners(d, r[ix], 0, "both", True)),
        teams=list(partners(d, r[ix], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    labels = np.column_stack(list(y.values())).astype(float)
    pred = {k: {} for k in folds}
    for name, x in forms.items():
        assert (x[:, 0] == 1).all() and np.isfinite(x).all()
        scores = ridge(x.astype(float), labels, np.ones(len(r), bool), b, folds, 75, True)
        for split, p in scores.items():
            q = pred[split][name] = dict(zip(y, p.clip(0.001, 0.999).T, strict=True))
            if name not in ("current", "direction", "gun"):
                continue
            # Fit the gates on outcome-defined subsets of training
            # data only. Every held clock receives a prediction.
            gates = ridge(x, y["contact"].astype(float)[:, None], ~y["early"], b, {split: folds[split]}, 75, True)
            conditional = ridge(
                x,
                np.c_[y["solo"], y["caught"], y["answers"]].astype(float),
                y["contact"],
                b,
                {split: folds[split]},
                75,
                True,
            )
            event = (1 - q["early"]) * gates[split][:, 0].clip(0.001, 0.999)
            solo, caught, answers = conditional[split].clip(0.001, 0.999).T
            pred[split][name + "_gate"] = dict(
                contact=event,
                solo=event * solo,
                paired=event * (1 - solo),
                caught=event * caught,
                answers=event * answers,
            )
    named = {}
    truth = t["team"] == t["actor"][:, None]
    targets = ["contact", "solo", "paired", "caught"]
    for name, x in t["actor_inputs"].items():
        centered = (x - x.mean(1, keepdims=True)).reshape(len(r) * 5, -1)
        outcome = np.stack([(truth - 0.2) * y[key][:, None] for key in targets], axis=2).reshape(-1, len(targets))
        # Estimate conditional roles with a common team event rate.
        # Only qualifying training exchanges are used for each task.
        named[name] = {}
        for col, label in enumerate(targets):
            if name.startswith("track") and label not in ("solo", "contact"):
                continue
            fitted = ridge(
                centered, outcome[:, col : col + 1], np.repeat(y[label], 5), np.repeat(b, 5), folds, 65, False
            )
            for split, value in fitted.items():
                share = (value.reshape(-1, 5) + 0.2).clip(0.01, 0.99)
                share /= share.sum(1, keepdims=True)
                suffix = "" if split == "strict" else "_" + split
                named[name][label + suffix] = share * pred[split]["current_gate"][label][:, None]
    return pred, named


def quality(d, t, y, p, named, rows):
    r = t["r"]
    n = len(r)
    idx = np.arange(n)
    actual = t["team"] == t["actor"][:, None]
    flags = dict(
        all=np.ones(n, bool),
        steps=t["reported"],
        silent=~t["reported"] & ~t["busy"],
        both=t["reported"] & t["busy"],
        gun=t["busy"],
        step_only=t["reported"] & ~t["busy"],
        fresh=t["reported"] & ~t["heard"][:, :, 8:].any((1, 2)),
        turn=t["turned"].any(1),
        T=t["side"] == 0,
        CT=t["side"] == 1,
        first=np.isin(idx, first(t["seq"], t["tick"], np.zeros(n), idx >= 0)),
    )
    for scope, mask in flags.items():
        if mask.sum() < 10:
            continue
        ci = bootstrap(d, r[mask])
        rows.append(dict(task="counts", scope=scope, n=mask.sum(), **{key: v[mask].sum() for key, v in y.items()}))
        for split, models in p.items():
            if scope != "all" and split != "strict":
                continue
            for name, ref in (
                ("gun", "body"),
                ("current", "gun"),
                ("current", "stale"),
                ("direction", "current"),
                ("direction", "rotated"),
                ("direction", "mirror"),
                ("current_gate", "current"),
                ("current_gate", "gun_gate"),
                ("direction_gate", "current_gate"),
            ):
                if scope != "all" and name not in ("direction", "current", "current_gate"):
                    continue
                for key, values in models[name].items():
                    if key not in models[ref]:
                        continue
                    if (scope != "all" or split != "strict") and key not in ("solo", "contact", "paired"):
                        continue
                    if scope != "all" and (scope not in ("steps", "turn") or key == "paired"):
                        continue
                    true = y[key][mask]
                    loss = (values[mask] - true) ** 2
                    base = (models[ref][key][mask] - true) ** 2
                    rows.append(
                        dict(
                            task="brier",
                            split=split,
                            scope=scope,
                            label=key,
                            model=name,
                            ref=ref,
                            n=mask.sum(),
                            hits=true.sum(),
                            loss=loss.mean(),
                            predict=values[mask].mean(),
                            **ci(base - loss),
                        )
                    )
        if scope not in ("all", "steps", "turn"):
            continue
        for key in named["body"]:
            label = y[key.split("_")[0]][:, None] & actual
            for name, ref in (
                ("timing", "body"),
                ("direction", "timing"),
                ("direction", "rotated"),
                ("direction", "mirror"),
                ("now", "rigid"),
                ("now", "peer"),
                ("now", "prior"),
                ("now", "scramble"),
                ("track", "track_base"),
                ("track", "track_start"),
                ("track", "track_now"),
                ("track", "track_prior"),
            ):
                if key not in named[name]:
                    continue
                if "_" in key and (
                    scope != "all" or name not in ("now", "track") or key.split("_")[0] not in ("solo", "contact")
                ):
                    continue

                def errors(model, key=key, label=label):
                    z = named[model][key]
                    pick = z.argmax(1)
                    return ((z - label) ** 2).sum(1), label[idx, pick]

                loss, hit = errors(name)
                base, old = errors(ref)
                rows.append(
                    dict(
                        task="role",
                        scope=scope,
                        label=key,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        possible=label[mask].sum(),
                        hits=hit[mask].sum(),
                        base_hits=old[mask].sum(),
                        loss=loss[mask].mean(),
                        **ci((base - loss)[mask]),
                    )
                )


def alerts(d, t, y, models, named, rows):
    n = len(t["r"])
    coverage = len(np.unique(t["seq"]))
    all_rows = np.ones(n, bool)

    def audit(kind, key, model, score, truth, scope, valid, cuts):
        for cut in cuts:
            ix = first(t["seq"], t["tick"], score, valid & (score >= cut))
            if len(ix) < 10:
                continue
            m = truth[ix]
            hit = ix[m]
            lag = t["lag"][hit] if key != "late_fire" else t["shot"][hit]
            rows.append(
                dict(
                    task=kind,
                    label=key,
                    scope=scope,
                    model=model,
                    cut=cut,
                    n=len(ix),
                    available=coverage,
                    possible=len(np.unique(t["seq"][valid & truth])),
                    hits=len(hit),
                    miss=len(ix) - len(hit),
                    precision=m.mean(),
                    predict=score[ix].mean(),
                    early=y["early"][ix].sum(),
                    engaged=y["contact"][ix].sum(),
                    active=y["paired"][ix].sum(),
                    fatal_on_hit=y["fatal"][hit].sum(),
                    won=y["win"][hit].sum(),
                    seconds=np.median(t["lead"][hit]) / 64 if len(hit) else np.nan,
                    impact=np.median(lag) / 64 if len(hit) else np.nan,
                    two=(t["lead"][hit] >= 128).sum(),
                    **bootstrap(d, t["r"][ix])(m - score[ix]),
                )
            )

    for model in ("gun", "current", "current_gate", "direction_gate"):
        for key in ("solo", "paired", "contact", "late_fire"):
            if key not in models[model]:
                continue
            score = models[model][key]
            panels = {"all": all_rows}
            if model == "current_gate" and key != "paired":
                panels.update(steps=t["reported"], step_only=t["reported"] & ~t["busy"])
            for scope, select in panels.items():
                audit("first", key, model, score, y[key], scope, select, (0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4))
    for model in ("body", "direction", "rigid", "now", "track"):
        for key in ("contact", "solo", "paired"):
            if key not in named[model]:
                continue
            prob = named[model][key]
            truth = y[key] & (t["team"][np.arange(n), prob.argmax(1)] == t["actor"])
            audit("name", key, model, prob.max(1), truth, "all", all_rows, (0, 0.05, 0.08, 0.1, 0.15))
    # Fixed first calls with and without the anonymous step reports.
    for key in ("solo", "contact"):
        for cut in (0.10, 0.15, 0.20):
            a = models["current_gate"][key]
            b = models["gun_gate"][key]
            ix = first(t["seq"], t["tick"], a, t["reported"] & (a >= cut))
            if len(ix) < 10:
                continue
            truth = y[key][ix]
            rows.append(
                dict(
                    task="fixed",
                    model="current_gate",
                    ref="gun_gate",
                    label=key,
                    scope="steps",
                    cut=cut,
                    n=len(ix),
                    hits=truth.sum(),
                    precision=truth.mean(),
                    predict=a[ix].mean(),
                    baseline=b[ix].mean(),
                    **bootstrap(d, t["r"][ix])((truth - b[ix]) ** 2 - (truth - a[ix]) ** 2),
                )
            )
    # Inspect incremental role prediction on identical team-level
    # calls. The listener ranking never selects clocks in this test.
    for key in ("contact", "solo"):
        prob = models["current_gate"][key]
        truth = (t["actor"][:, None] == t["team"]) & y[key][:, None]
        for cut in (0, 0.10, 0.15, 0.20, 0.25):
            ids = first(t["seq"], t["tick"], prob, t["reported"] & (prob >= cut))
            if len(ids) < 10:
                continue
            for model, ref in (("now", "rigid"), ("direction", "timing"), ("now", "body"), ("track", "track_start")):
                u = named[model][key][ids].argmax(1)
                v = named[ref][key][ids].argmax(1)
                correct = truth[ids, u]
                old = truth[ids, v]
                rows.append(
                    dict(
                        task="named_fixed",
                        label=key,
                        model=model,
                        ref=ref,
                        scope="steps",
                        cut=cut,
                        n=len(ids),
                        possible=y[key][ids].sum(),
                        hits=correct.sum(),
                        base_hits=old.sum(),
                        engaged=(u != v).sum(),
                        **bootstrap(d, t["r"][ids])(correct.astype(float) - old),
                    )
                )
    choose = named["now"]["contact"]
    ids = first(t["seq"], t["tick"], choose.max(1), t["reported"] & (choose.max(1) >= 0.10))
    top = choose.argmax(1)
    old = named["rigid"]["contact"].argmax(1)
    good = t["team"][np.arange(n), top] == t["actor"]
    for title, mask in dict(
        changed=y["contact"] & good & (top != old),
        paired=y["paired"] & good,
        silent=y["solo"] & good,
        wrong=y["contact"] & ~good,
        early=y["early"],
    ).items():
        select = ids[mask[ids]]
        if not len(select):
            continue
        k = select[choose[select, top[select]].argmax()]
        meta = d.iloc[t["r"][k]]
        print(
            "name",
            title,
            meta["map"],
            meta["round"],
            "tick",
            t["tick"][k],
            "listeners",
            t["team"][k, t["heard_now"][k]] + 1,
            "pick",
            1 + t["team"][k, top[k]],
            "ref",
            t["team"][k, old[k]] + 1,
            "p",
            round(choose[k, top[k]], 3),
            "lag/hp/slot/own/ally/fall",
            t["lead"][k],
            t["lag"][k],
            t["actor"][k] + 1,
            t["self_fire"][k],
            t["other"][k],
            t["fall"][k],
            "won",
            t["won"][k],
        )
    # Retrospective breakdown: given incoming first HP, who
    # discharged during the next second? Do not equate a teammate
    # firing with actually hitting that opponent.
    incoming = y["contact"] & (t["victim"] == t["actor"])
    for tag, mask in dict(
        solo=y["solo"],
        silent=y["silent"],
        alone=y["solo"] & ~y["silent"],
        joined=y["paired"],
        after=y["responds"],
        returned=y["answers"],
        pre=(t["other"] <= t["lag"]),
        surprise=(t["self_fire"] > t["lag"]),
    ).items():
        use = incoming & mask
        rows.append(
            dict(
                task="incoming",
                scope=tag,
                n=use.sum(),
                base_hits=(t["self_fire"][use] < 999).sum(),
                responds=y["responds"][use].sum(),
                answers=y["answers"][use].sum(),
                live_answer=y["live_answer"][use].sum(),
                fatal=(t["fall"][use] < 999).sum(),
                won=y["win"][use].sum(),
            )
        )
    # Copy the same retrospective split before and after a death.
    for label in ("contact", "solo"):
        p = named["track"][label]
        forecast = p.argmax(1)
        pred = t["team"][np.arange(n), forecast]
        ids = first(t["seq"], t["tick"], p.max(1), p.max(1) >= 0.10)
        hit = (pred == t["actor"]) & y[label]
        for title, flag in dict(
            unsupported=hit & y["caught"],
            paired=hit & y["paired"],
            early=y["early"],
            incorrect=y["contact"] & (pred != t["actor"]),
        ).items():
            use = ids[flag[ids]]
            if not len(use):
                continue
            k = use[p[use].max(1).argmax()]
            print(
                "track",
                label,
                title,
                d.iloc[t["r"][k]]["map"],
                d.iloc[t["r"][k]]["round"],
                t["tick"][k],
                "listeners",
                t["team"][k, t["heard_now"][k]] + 1,
                "pick",
                pred[k] + 1,
                "p",
                round(p[k].max(), 3),
                "lead/hp/actor/own/other/live/fall",
                t["lead"][k],
                t["lag"][k],
                t["actor"][k] + 1,
                t["self_fire"][k],
                t["other"][k],
                y["live_answer"][k],
                t["fall"][k],
                "won",
                t["won"][k],
            )
    score = models["current_gate"]["solo"]
    ix = first(t["seq"], t["tick"], score, t["reported"] & (score >= 0.10))
    for case, flag in dict(
        silent=y["silent"], caught=y["caught"], active=y["paired"], early=y["early"], absent=t["lag"] == 999
    ).items():
        ids = ix[flag[ix]]
        if not len(ids):
            continue
        k = ids[score[ids].argmax()]
        m = d.iloc[t["r"][k]]
        print(
            case,
            m["map"],
            "round",
            m["round"],
            "r",
            t["r"][k],
            "tick",
            t["tick"][k],
            "side",
            t["side"][k],
            "listeners",
            t["team"][k, t["heard_now"][k]] + 1,
            "prob",
            round(score[k], 3),
            "lead/impact",
            t["lead"][k],
            t["lag"][k],
            "actor",
            t["actor"][k] + 1,
            "give",
            t["actor"][k] >= 0 and t["dealer"][k] == t["actor"][k],
            "self/other/allyHit/fall",
            *(t[name][k] for name in ("self_fire", "other", "hurt", "fall")),
            "won",
            t["won"][k],
        )


def main():
    d, t, y = prepare()
    cues(d, t)
    forms = features(d, t)
    p, named = estimate(d, t, y, forms)
    rows = []
    quality(d, t, y, p, named, rows)
    alerts(d, t, y, p["strict"], named, rows)
    pd.DataFrame(rows).to_csv(OUT / "hematiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
