"""Peony. Anonymous footsteps and gunfire just after a personal kill.

Dahlia development firearm kills. Move the decision to +16 ticks, when
the killer and at least one opponent are alive and the round continues.
Keep injuries, trades and additional casualties by the new decision.
No selection on later behavior. Primary comparison Sound vs Update on
death by +128 from original kill, or round end if sooner (112 ticks of
opportunity). All other contrasts exploratory. Late requires at least
64 ticks to death from decision. Harm requires opposing gun HP taken
before dealing gun HP. Aid is another ally damaging the first incoming
attacker after that damage and before this player dies. Cover is an ally
dealing gun HP to any opponent before this player takes gun HP. Safe
adds surviving through +128. Linked requires ally damage to an opponent
also exchanging gun HP with the player within 64 ticks either side of
that ally damage, all within the forecast window. Double means another
gun kill with survival. Win uses the eventual result. An early end
before an event counts as a negative for that event. Trade
marks a public revenge kill within 128 ticks of losing an ally.

Freeze uses Dahlia friendly, screen and sound inputs through original
kill. Update adds current roster, friendly actions and HP, motion and
estimated personal and team screens. All sound models add reports on
ticks 1..16 only, from two 8-tick bins. Use Dahlia 1100 unit step message
and 2000 unit gun emission proxies. Exclude self. Suppress channel/bin if
another friendly emits in range. Interpolate replay positions between
kill and update to estimate potential reports relative to update yaw.
No raw enemy identity or hidden position enters the features. Public
kill feed and shared friendly data assumed. Neither perception nor intent
is observed. The initial weapon and helmet classes remain frozen.

Overlap projects each reported quadrant 600 units, asks if any living
ally aims in the approximate direction of that point, and if they are
ready, have fired or have a potential contact on screen. No claim that
teammates see the same opponent. Back reverses the reported direction.
Flat keeps distance to the projection without aiming. Hold freezes
ally aim at original kill.
Context replaces the projection with each ally's range to the player.
Screen, firing and readiness features are otherwise identical. Strong
adds Context to Sound, Stronger adds Overlap too. Peer uses nearest
ally reports with self fallback. History substitutes earlier personal
reports. Counts retains pulse bins, Amount totals. Reverse turns
personal reports by 180 degrees. Earliest selects the first eligible
landmark per round, before comparing models. Later is the complement.
Small and large use at most two and at least three remaining opponents,
respectively. Interaction compares gains for later minus earliest within
rounds containing both, with one mean per round (diagnostic only). First calls take the
earliest qualifying decision per round
and break ties by highest prediction. Lead is median seconds among hits.
Strict excludes event, both teams and map. Pointwise 95 percent intervals
resample series with fits held fixed. Positive gain reduces Brier
for scores. Residual is observed minus expected death rate. Exploratory
Fixed restricts to the same first calls and measures calibration gap
and paired Brier improvement. No_step_missing restricts evaluation (not
training) to demos containing step messages. No screen is current only.
Quiet also excludes HP loss and personal gunfire since the kill.
New removes players with personal pulse reports at the previous clock.
Soon and Recent compare personal cues from update ticks 1..8 and 9..16
with the same teammate information. Plus and Minus rotate personal
reports by 15 degrees. Mixed conditions on reports of both types,
Concordant also requires at least one common bearing quadrant. Report
retrospective origins of first gun HP (any tied source) and gun death,
via the corresponding update channel. Neither emitter nor attacker
identity enters any prediction or call selection. Retrospective checks
condition on a later gun death and compare the source match with random
reassignment among living opponents. Local picks an emitter and nonemitter
pair with the same screen flag and closest matching range to this player
at +16, difference at most 250 units. Choose by range before examining
labels. Evaluate only where one of them subsequently killed the player.
Living compares with the report proportion among all available opponents,
requiring both emitter and nonemitter. This audit uses spectator-only
data and cannot show that a message was perceived.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import design, forecast, load, norm, times
from history16 import OUT, development
from rotateroute16 import bootstrap


def landmark(t):
    parts = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as z:
            np.testing.assert_array_equal(f["ix"], z["ix"])
            parts.append((f["ix"], f["x"][:, 5], z["remaining"]))
    ids = np.concatenate([q[0] for q in parts]).argsort()[t["idx"]]
    x = np.concatenate([q[1] for q in parts])[ids]
    ongoing = np.concatenate([q[2] for q in parts])[ids] > 16
    with np.load(OUT / "dahliaframe-local.npz") as f:
        np.testing.assert_array_equal(f["kills"][t["idx"]], np.c_[t["r"], t["tick"], t["i"], t["j"]])
        geom = f["h"][t["idx"]]
    side = np.arange(10) // 5 == t["i"][:, None] // 5
    live = x[:, :, 5] > 0
    keep = ongoing & live[np.arange(len(live)), t["i"]] & (~side & live).any(1)
    out = {k: t[k][keep] for k in ("r", "tick", "i", "j", "weapon", "helmet", "seconds")}
    out.update(
        tick=out["tick"] + 16,
        seconds=out["seconds"] + 0.25,
        geom=np.concatenate([t["geom"][keep, 1:], geom[keep]], axis=1),
        x=np.stack([t["x"][keep, 1], x[keep]], axis=1),
        live=live[keep],
    )
    print("kills, eligible", len(t["r"]), keep.sum())
    return out, keep


def labels(d, t, raw):
    i, r, clock = t["i"], t["r"], t["tick"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    n = len(i)
    trade = np.zeros(n, bool)
    linked = np.full(n, 999)
    fatal = np.full(n, -1)
    source = np.zeros((n, 2, 2), bool)
    incoming, outgoing, death, helped, ally, frag = np.full((6, n), 999)
    for k, (a, b) in enumerate(zip(lo, hi, strict=True)):
        _, tick, src, dst, gun, kind, hp = raw[a:b].T
        dt = tick - clock[k]
        combat = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
        trade[k] = np.any(combat & (kind == 1) & (src == t["j"][k]) & (dt >= -144) & (dt < -16))
        future = (dt > 0) & (dt <= 112)
        damage = future & combat & (kind == 0) & (hp > 0)
        other = damage & (src // 5 == i[k] // 5) & (src != i[k])
        for l, flag in [
            (incoming, damage & (dst == i[k])),
            (outgoing, damage & (src == i[k])),
            (death, future & (kind == 1) & (dst == i[k])),
            (ally, other),
            (frag, future & combat & (kind == 1) & (src == i[k])),
        ]:
            l[k] = dt[flag].min(initial=999)
        connects = damage & ((dst == i[k]) | (src == i[k]))
        rivals = np.where(dst[connects] == i[k], src[connects], dst[connects])
        shared = (dst[other, None] == rivals) & (np.abs(dt[other, None] - dt[connects]) <= 64)
        linked[k] = dt[other][shared.any(1)].min(initial=999)
        foes = np.unique(src[damage & (dt == incoming[k]) & (dst == i[k])])
        # Retrospective source counts only. Absolutely no predictive use.
        lethal = src[future & combat & (kind == 1) & (dst == i[k]) & (dt == death[k])]
        if len(lethal) == 1:
            fatal[k] = lethal[0]
        source[k, 0] = t["emitters"][k, foes].any(0)
        source[k, 1] = t["emitters"][k, lethal].any(0)
        if len(foes) == 1:
            helped[k] = dt[other & (dt > incoming[k]) & (dt < death[k]) & (dst == foes[0])].min(initial=999)
    t.update(
        fatal=fatal, origin=source, linked=linked, trade=trade, incoming=incoming, death=death, ally=ally, helped=helped
    )
    dead = death <= 112
    return dict(
        death=dead,
        late=dead & (death >= 64),
        harm=incoming < outgoing,
        hit=incoming <= 112,
        aid=helped <= 112,
        cover=ally < incoming,
        escape=(incoming < outgoing) & ~dead,
        linked=linked <= 112,
        safe=(ally < incoming) & ~dead,
        double=(frag <= 112) & ~dead,
        win=d.win.to_numpy()[r] == (i < 5),
    )


def angles(t):
    i = t["i"]
    n = len(i)
    row = np.arange(n)
    side = np.arange(10) // 5 == i[:, None] // 5
    ally = side & t["live"] & (np.arange(10) != i[:, None])
    x = t["x"][:, 1]
    center = x[row, i, :2]
    yaw = np.deg2rad(x[:, :, 3])
    aim = np.stack([np.cos(yaw), np.sin(yaw)], axis=-1)
    seen = (t["geom"][:, 1, :, :, 3].astype(bool) & ~side[:, None, :]).any(2)
    fired = t["own"][:, :, 1].sum(2) > 0
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    gap = norm(x[:, :, :3] - x[row, None, i, :3])
    near = np.where(ally, gap, 9999)
    peer = np.where(ally.any(1), near.argmin(1), i)
    flag = t["sounds"][row, i]
    t.update(near=near.min(1), peer=peer, pulse=flag.any((2, 3)), firing=fired[row, i])

    def projected(offset, mode="direct"):
        angle = yaw[row, i, None] + np.arange(4) * np.pi / 2 + offset
        points = center[:, None] + np.stack([np.cos(angle), np.sin(angle)], axis=-1) * 600
        delta = points[:, None] - x[:, :, None, :2]
        dist = norm(delta)
        cos = (delta * aim[:, :, None]).sum(-1) / (1 + dist)
        if mode == "hold":
            before = np.deg2rad(t["x"][:, 0, :, 3])
            old_aim = np.stack([np.cos(before), np.sin(before)], axis=-1)
            cos = (delta * old_aim[:, :, None]).sum(-1) / (1 + dist)
        if mode in ("flat", "context"):
            cos = np.ones_like(cos)
        if mode == "context":
            dist = gap[:, :, None]
        weight = np.exp((cos - 1) * 8 - dist / 1300) * ally[:, :, None]
        summary = []
        for context in [ally, fired, ready, seen]:
            strength = (weight * context[:, :, None]).max(1)
            summary.append((strength[:, None] * flag.any(2)).max(2))
        return np.column_stack(summary)

    face = (aim * aim[row, i, None]).sum(-1)
    similar = np.exp((face - 1) * 6 - gap / 1300) * ally
    overlap = np.column_stack([(similar * q).max(1) for q in (ally, fired, ready, seen)])
    probes = {k: projected(0, k) for k in ("hold", "flat", "context")}
    probes.update(fresh=projected(0), back=projected(np.pi))
    return probes, overlap


def features(t, m, f, u, keep):
    now, forms = design(t)
    a = np.arange(len(now))
    i = t["i"]
    n = len(a)
    probes, parallel = angles(t)
    old = t["x"][:, 0]
    x = t["x"][:, 1]
    friend = (np.arange(10) // 5 == i[:, None] // 5) & (np.arange(10) != i[:, None])
    change = (old[:, :, 5] - x[:, :, 5]).clip(0, 100)
    previous = np.where(friend, change, 0)
    touched = change[a, i] > 0
    t["wound"] = touched
    delta = x[:, :, :2] - old[:, :, :2]
    own = delta[a, i]
    aim = np.deg2rad(x[a, i, 3])
    forward = (own * np.column_stack([np.cos(aim), np.sin(aim)])).sum(1)
    move = np.c_[
        touched,
        (old[a, i, 5] - x[a, i, 5]) / 100,
        (previous > 0).sum(1),
        previous.max(1) / 100,
        forward / 50,
        norm(own) / 60,
        t["firing"] * touched,
        t["trade"],
        t["seen"] * touched,
    ]
    current = now[:, forms["silent"]]
    prior = m[keep][:, f["direction"]]
    bits = t["sounds"]
    original = u["sounds"][keep]
    channel = bits[a, i]
    ally = friend & t["live"]
    t["prior"] = original[a, i].any((1, 2, 3))
    t["concordant"] = channel.any(2).all(1).any(1)
    np.testing.assert_array_equal(t["pulse"], t["emitters"].any(1))

    def signal(b):
        off = b[:, :, 1:].any(2)
        front = b[:, :, 0]
        flag = b.any(2)
        return np.c_[
            flag,
            off,
            front,
            flag.any(1) * touched,
            off.any(1) * touched,
            flag.any(1) * t["firing"],
            flag.any(1) * t["seen"],
            off.any(1) * ~t["ready"],
        ]

    def team(b):
        z = b.astype(float)
        v = np.maximum(1, ally.sum(1))[:, None]
        return np.c_[(z.any(3) * ally[:, :, None]).sum(1) / v, (z[:, :, :, 1:].any(3) * ally[:, :, None]).sum(1) / v]

    def peer(b):
        return np.column_stack([signal(b[a, t["peer"], k]) for k in range(2)])

    blocks = dict(
        freeze=prior,
        up=current,
        move=move,
        parallel=parallel,
        step=signal(channel[:, 0]),
        gun=signal(channel[:, 1]),
        teamstep=team(bits[:, :, 0]),
        teamgun=team(bits[:, :, 1]),
        lag=np.column_stack([signal(original[a, i, k]) for k in range(2)]),
        proxy=peer(bits),
        spin=np.column_stack([signal(np.roll(channel[:, k], 2, axis=-1)) for k in range(2)]),
        counts=channel.any(-1).reshape(n, -1),
        mask=channel.any(-1).sum(-1),
        **probes,
    )
    for key, part in [
        ("soon", channel[:, :, 1:]),
        ("recent", channel[:, :, :1]),
        ("plus", t["rotated"][:, 0]),
        ("minus", t["rotated"][:, 1]),
    ]:
        blocks[key] = np.column_stack([signal(part[:, k]) for k in range(2)])
    cols = {}
    cursor = 0
    for name, b in blocks.items():
        cols[name] = np.arange(cursor, cursor + b.shape[1])
        cursor += b.shape[1]
    total = np.column_stack(list(blocks.values())).astype(float)
    assert np.isfinite(total).all()
    update = "freeze up move parallel"
    team = update + " teamstep teamgun"
    full = team + " step gun"
    config = dict(
        freeze="freeze",
        update=update,
        team=team,
        steps=update + " step teamstep",
        guns=update + " gun teamgun",
        self=update + " step gun",
        sound=full,
        overlap=full + " fresh",
        back=full + " back",
        peer=team + " proxy",
        history=team + " lag",
        reverse=team + " spin",
        counts=team + " counts",
        amount=team + " mask",
    )
    for key in ("hold", "context", "flat"):
        config[key] = full + " " + key
    for key in ("soon", "recent", "plus", "minus"):
        config[key] = team + " " + key
    config["strong"] = full + " context"
    config["stronger"] = full + " context fresh"
    return total, {name: np.concatenate([cols[c] for c in spec.split()]) for name, spec in config.items()}


def run():
    d = development()[0]
    u, raw = load()
    times(u, raw, d)
    m, f = design(u)
    t, keep = landmark(u)
    times(t, raw, d)
    series = d.groupby(["series", "demo"]).ngroup().to_numpy()
    t["has_step"] = np.isin(series[t["r"]], np.unique(series[raw[raw[:, 5] == 3, 0]]))
    y = labels(d, t, raw)
    matrix, forms = features(t, m, f, u, keep)
    print("size", matrix.shape, [(name, item.sum()) for name, item in y.items()])
    return d, t, y, matrix, forms


def scores(d, t, y, split, p, rows):
    r = t["r"]
    both = ["death", "harm", "hit", "late", "cover", "win"]
    groups = {"all": r >= 0}
    if split == "strict":
        earliest = first(r, t["tick"], np.zeros(len(r)), r >= 0)
        prior = np.isin(np.arange(len(r)), earliest)
        enemies = (t["live"] & (np.arange(10) // 5 != t["i"][:, None] // 5)).sum(1)
        groups.update(
            earliest=prior,
            later=~prior,
            small=enemies <= 2,
            large=enemies >= 3,
            later_large=~prior & (enemies >= 3),
            later_small=~prior & (enemies <= 2),
            new=~t["prior"],
            no_step_missing=t["has_step"],
            trade=t["trade"],
            no_screen=~t["seen"],
            quiet=~t["seen"] & ~t["wound"] & ~t["firing"],
            intact=~t["wound"],
            no_help=t["solo"],
            help=~t["solo"],
            close=t["near"] < 500,
            hit=t["wound"],
        )
    tests = [
        ("sound", "update"),
        ("sound", "guns"),
        ("sound", "steps"),
        ("sound", "team"),
        ("sound", "self"),
        ("sound", "counts"),
        ("sound", "history"),
        ("sound", "peer"),
        ("sound", "reverse"),
        ("sound", "amount"),
        ("overlap", "sound"),
        ("overlap", "back"),
        ("overlap", "flat"),
        ("overlap", "context"),
        ("overlap", "hold"),
        ("stronger", "strong"),
        ("steps", "update"),
        ("guns", "update"),
        ("update", "freeze"),
        ("recent", "soon"),
        ("sound", "soon"),
        ("sound", "recent"),
        ("sound", "plus"),
        ("sound", "minus"),
    ]
    for scope, mask in groups.items():
        stats = bootstrap(d, r[mask])
        for label, target in y.items():
            broad = scope == "all" and split == "strict"
            if not broad and label not in both + ["safe", "linked"]:
                continue
            if scope != "all" and label not in ("death", "harm", "cover", "win"):
                continue
            if scope not in ("all", "trade", "help", "quiet") and label != "death":
                continue
            for model, ref in tests:
                if ref in ("soon", "recent", "plus", "minus") and label not in ("death", "harm", "hit"):
                    continue
                if label in ("late", "hit", "aid", "double", "harm", "escape", "win") and ref in (
                    "hold",
                    "strong",
                    "context",
                    "flat",
                ):
                    continue
                if scope != "all" and ref not in ("update", "guns", "steps", "peer", "sound", "back", "strong"):
                    continue
                if scope not in ("all", "trade", "quiet", "help") and ref != "update":
                    continue
                if split != "strict" and ref not in ("update", "guns", "steps", "sound", "peer", "strong", "context"):
                    continue
                q = p[model][label][mask]
                z = target[mask]
                loss = (z - q) ** 2
                control = (z - p[ref][label][mask]) ** 2
                rows.append(
                    dict(
                        split=split,
                        test="brier",
                        scope=scope,
                        label=label,
                        model=model,
                        ref=ref,
                        n=len(z),
                        hits=z.sum(),
                        rate=z.mean(),
                        pred=q.mean(),
                        brier=loss.mean(),
                        baseline=control.mean(),
                        **stats(control - loss),
                    )
                )


def alerts(d, t, y, p, rows):
    r = t["r"]
    channels = t["pulse"]
    for scope, mask in {
        "all": r >= 0,
        "trade": t["trade"],
        "intact": ~t["wound"],
        "quiet": ~t["seen"] & ~t["wound"] & ~t["firing"],
    }.items():
        for name in ["sound", "update"]:
            for label, threshold, wait in [
                ("death", 0.25, "death"),
                ("death", 0.4, "death"),
                ("late", 0.10, "death"),
                ("harm", 0.3, "incoming"),
                ("cover", 0.25, "ally"),
            ]:
                q = p[name][label]
                ix = first(r, t["tick"], q, mask & (q >= threshold))
                if not len(ix):
                    continue
                h = ix[y[label][ix]]
                delay = t[wait][h]
                stats = bootstrap(d, r[ix])(y[label][ix].astype(float))
                rows.append(
                    dict(
                        split="strict",
                        test="first",
                        scope=scope,
                        label=label,
                        model=name,
                        threshold=threshold,
                        n=len(ix),
                        rounds=len(np.unique(r[mask])),
                        hits=len(h),
                        false=len(ix) - len(h),
                        pred=q[ix].mean(),
                        rate=len(h) / len(ix),
                        low=stats["low"],
                        high=stats["high"],
                        series=stats["series"],
                        lead=np.median(delay) / 64 if len(h) else None,
                        lead1=(delay >= 64).sum(),
                        wins=y["win"][ix].sum(),
                        hit_won=y["win"][h].sum(),
                        deaths=y["death"][ix].sum(),
                    )
                )
                if scope in ("trade", "intact") and name == "sound" and label == "death" and threshold == 0.25:
                    ok = (delay >= 64) & (q[h] - p["update"][label][h] > 0.025)
                    miss = ix[~y[label][ix] & (q[ix] - p["update"][label][ix] > 0.025)]
                    for j in np.r_[h[ok][:2], miss[:1]]:
                        print(
                            scope,
                            "r",
                            r[j],
                            d.iloc[r[j]]["map"],
                            "slot",
                            t["i"][j],
                            "tick",
                            t["tick"][j],
                            "step,gun",
                            channels[j],
                            "base,update",
                            round(p["update"][label][j], 3),
                            round(q[j], 3),
                            "hurt,death",
                            t["incoming"][j],
                            t["death"][j],
                            "screen",
                            t["seen"][j],
                            "win",
                            y["win"][j],
                        )
    first_ix = first(r, t["tick"], np.zeros(len(r)), r >= 0)
    extra = ~np.isin(np.arange(len(r)), first_ix)
    population = np.bincount(r[extra], minlength=len(d))
    keep = first_ix[population[r[first_ix]] > 0]
    for name in ("sound", "steps", "guns"):
        gain = (p["update"]["death"] - y["death"]) ** 2 - (p[name]["death"] - y["death"]) ** 2
        later = np.bincount(r[extra], weights=gain[extra], minlength=len(d))[r[keep]] / population[r[keep]]
        rows.append(
            dict(
                split="strict",
                test="interaction",
                model=name,
                ref="update",
                label="death",
                n=len(keep),
                later=later.mean(),
                earliest=gain[keep].mean(),
                **bootstrap(d, r[keep])(later - gain[keep]),
            )
        )
    for cue, condition in dict(
        mixed=channels.all(1),
        concordant=t["concordant"],
        distinct=channels.all(1) & ~t["concordant"],
        step=channels[:, 0] & ~channels[:, 1],
        gun=channels[:, 1] & ~channels[:, 0],
    ).items():
        for scope, mask in dict(all=r >= 0, no_screen=~t["seen"], new=~t["prior"]).items():
            use = condition & mask
            for j, label in enumerate(("hit", "death")):
                a = t["origin"][use, j]
                rows.append(
                    dict(
                        split="strict",
                        test="origins",
                        scope=scope,
                        label=label,
                        model=cue,
                        n=use.sum(),
                        rate=y[label][use].mean(),
                        hits=y[label][use].sum(),
                        pred=p["sound"][label][use].mean(),
                        steps=a[:, 0].sum(),
                        guns=a[:, 1].sum(),
                        either=a.any(1).sum(),
                        both=a.all(1).sum(),
                    )
                )
    for cutoff in (0.25, 0.4):
        q = p["sound"]["death"]
        ix = first(r, t["tick"], q, q >= cutoff)
        for name in ["sound", "update", "guns", "steps"]:
            z = y["death"][ix]
            prob = p[name]["death"][ix]
            base = (p["update"]["death"][ix] - z) ** 2
            loss = (prob - z) ** 2
            rows.append(
                dict(
                    split="strict",
                    test="fixed",
                    scope="all",
                    label="death",
                    model=name,
                    ref="update",
                    threshold=cutoff,
                    n=len(ix),
                    hits=z.sum(),
                    rate=z.mean(),
                    pred=prob.mean(),
                    brier=loss.mean(),
                    baseline=base.mean(),
                    **bootstrap(d, r[ix])(base - loss),
                )
            )
    for key, mask in dict(
        all=r >= 0,
        new=~t["prior"],
        trade=t["trade"],
        no_screen=~t["seen"],
        quiet=~t["seen"] & ~t["wound"] & ~t["firing"],
    ).items():
        for number, tag in enumerate(["neither", "step", "gun", "both"]):
            ids = mask & ((channels[:, 0] + 2 * channels[:, 1]) == number)
            if not ids.any():
                continue
            residual = y["death"][ids] - p["update"]["death"][ids]
            rows.append(
                dict(
                    split="strict",
                    test="residual",
                    scope=key,
                    label="death",
                    model=tag,
                    ref="update",
                    n=ids.sum(),
                    hits=y["death"][ids].sum(),
                    rate=y["death"][ids].mean(),
                    pred=p["update"]["death"][ids].mean(),
                    wins=y["win"][ids].sum(),
                    lead1=y["late"][ids].sum(),
                    **bootstrap(d, r[ids])(residual),
                )
            )


def audit(d, t, rows):
    # Spectator labels only. Assess spatial concentration as a confound.
    r = t["r"]
    row = np.arange(len(r))
    side = t["i"][:, None] // 5 == np.arange(10) // 5
    other = t["live"] & ~side
    x = t["x"][:, 1, :, :3]
    distance = norm(x - x[row, t["i"], None])
    screen = t["geom"][row, 1, t["i"], :, 3] > 0
    f = t["fatal"]
    available = (f >= 0) & other[row, f]
    gap = np.abs(distance[:, :, None] - distance[:, None, :])
    possible = (gap <= 250) & other[:, :, None] & other[:, None, :] & (screen[:, :, None] == screen[:, None, :])
    for name in ["living", "local"]:
        for channel, emitted in dict(
            step=t["emitters"][:, :, 0], gun=t["emitters"][:, :, 1], either=t["emitters"].any(2)
        ).items():
            if name == "local":
                pairs = possible & emitted[:, :, None] & ~emitted[:, None, :]
                rank = np.where(pairs, gap, np.inf).reshape(len(r), -1)
                i, j = np.divmod(rank.argmin(1), 10)
                valid = available & pairs[row, i, j] & ((f == i) | (f == j))
                rate = np.full(len(r), 0.5)
            else:
                rate = (emitted & other).sum(1) / np.maximum(other.sum(1), 1)
                valid = available & (rate > 0) & (rate < 1)
            for scope, seen in dict(all=r >= 0, no_screen=~t["seen"]).items():
                use = valid & seen
                if not use.any():
                    continue
                hit = emitted[row, f][use]
                chance = rate[use]
                rows.append(
                    dict(
                        split="audit",
                        test="source",
                        scope=scope,
                        model=channel,
                        ref=name,
                        label="gun_death",
                        n=len(hit),
                        hits=hit.sum(),
                        rate=hit.mean(),
                        pred=chance.mean(),
                        **bootstrap(d, r[use])(hit - chance),
                    )
                )


def main():
    d, t, y, matrix, forms = run()
    rows = []
    for split, p in forecast(d, t, matrix, forms, y):
        scores(d, t, y, split, p, rows)
        if split == "strict":
            alerts(d, t, y, p, rows)
    audit(d, t, rows)
    pd.DataFrame(rows).to_csv(OUT / "peonyview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
