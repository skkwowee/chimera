"""Zunyite. Will a quiet teammate damage the same opponent after a fresh wound?

Development spectator analysis. Clock at end of a unique preplant opposing
gun hit I on J, with no gun damage received by J in the preceding second.
Both live at cutoff. At least one living teammate K of I has not fired
in the 32 ticks ending at impact. No filtering on later deaths, engagement,
plant or round length. One vote per eligible wound. Repeated wounds in a
round may overlap.

Fixed primary. Over the next 192 ticks, name which quiet K first deals
positive firearm HP damage to J. Earlier damage from I may happen. If an
already active teammate of I deals damage to J before all quiet K or two
teammates tie for first on J, count none. All other wounds without a
qualifying handover also count none. Strict six-state Brier of simultaneous
Forward projections over Static. Timings and alternative outcomes exploratory.
Every feature uses information available at impact. Damage, not gaze or a
discharge alone, identifies contact. No inference of intent, cooperation,
perception, or the causal effect of moving.

The impact is a unique shooter-victim firearm injury for that victim.
Both are alive. Shared is the primary above. Replace requires the hit by
K before I's next gun hit on J. Unanswered uses the stricter condition of
before I next fires anywhere. Late requires K's first gunshot after the
cutoff to be at least 64 ticks later and by K's hit. Finish requires K
to shoot J dead by +320. Clean also requires K to survive through +320
or the earlier round ending. Trade requires J to kill I by gun strictly
before K kills J and no more than 128 ticks earlier. K can first damage J
before I dies. Safe_trade adds K survival. Save adds I survival to Clean.
Win is I's team winning on Shared. No earlier fight or ending censors a
forecast. All horizons are relative to impact at 64 ticks per second.

Static uses current and earlier poses, speed, closing, separation, health,
armament proxies, shot history, aim, movement relative to J and direct
wall and smoke opportunities at the pause. Positive ammo and no reload
or flash is a proxy. Forward freezes gaze, posture, and smoke. Project
the preceding 16 ticks of horizontal motion for I, K, J for 8, 16, 32,
and 64 ticks ahead. Stop a movement at blocked eye or upper torso steps,
then test eye-to-head or eye-to-torso opportunity with a common smoke
ellipsoid check. Ignore changes in movement, weapon and obstruction.
These probes are neither observed movements nor a visibility guarantee.

Reverse flips all motion. Earlier takes velocity from ticks -32..-16.
Gunner holds J still. Target holds the entire shooting side still. Fixed
helper or shooter freezes only K or I, respectively. Heading keeps the
projected gaze measure without projected ray checks. Cross adds projected
times at which J could escape the gun line of I but remain exposed to K.
Peer cycles extra openings among eligible helpers, keeping static features
and the opening for I. A lone K cannot be permuted.

Fit held-out logistic occurrence plus multinomial logit identity, using
training events for identity only. Standardize occurrence inputs within
training folds, ridge 100 and one joint Newton update to each extension.
Rank on fixed scales, ridge 8. Narrower outcomes refit occurrence and use
the same Shared conditional allocations. Exploratory Refit instead fits
the named role only on the Late or Trade target in that training fold. Binary heads are separate tests,
not a joint probability tree. Identity and Rate switch only that component
to Forward. The primary includes the no-event probability and does not
condition on observed occurrence. Conditional is a separate diagnostic.
Correct columns count top helper on realized events. Positive gain
means lower Brier. Strict excludes event, both teams and map. Teams
allows map overlap. Maps holds out only map. Series intervals resample
the held predictions over whole series 10,000 times, treating fits as fixed.
Development comparisons overlap, with no adjustment for model selection.

Alert takes the first qualifying forecast per round, highest-probability
helper on the clock. Lead is median ticks to K damaging J on correct
names. Half and Full count correct calls with at least that many seconds
of warning before the helper's own first gunshot. Same counts all events
on the called clocks, including different helper identities. Hidden
requires no current shot line from K for the alert and from any eligible
K for the Brier subset. First takes one earliest clock per round.
Examples selected after scoring. Team slots start at one, delays in ticks
and 999 represents absent actions through tick 320.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development
from peonycue16 import slot
from perovskitecue16 import conditional
from petalitecue16 import first
from refugegrid16 import read
from reticlepath16 import align, movement
from scheelitecue16 import pack, shift
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from sugilitecue16 import forecast
from tidetail16 import intervals


def events(z):
    e = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    a, b = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    size = b - a
    row = np.repeat(np.arange(n), size)
    idx = np.arange(len(row)) + (a + size - size.cumsum())[row]
    tick = e[idx, 1] - z["tick"][row]
    m = (tick >= -63) & (tick <= 320)
    k = tick[m]
    row = row[m]
    src, dst, gun, kind, hp = e[idx[m], 2:].T
    opp = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
    i, j = z["i"][row], z["j"][row]
    fire = (kind == 2) & (gun == 1) & (src >= 0)
    injury = (kind == 0) & opp & (hp > 0)
    died = (kind == 1) & (dst >= 0)
    fatal = died & opp

    def first_tick(flag, who):
        use = flag & (k > 0)
        out = np.full((n, 10), 999)
        np.minimum.at(out, (row[use], who[use]), k[use])
        return out

    def previous(flag, who):
        use = flag & (k <= 0)
        out = np.full((n, 10), 999)
        np.minimum.at(out, (row[use], who[use]), -k[use])
        return out

    def count(flag, who):
        use = flag & (k <= 0)
        out = np.zeros((n, 10), int)
        np.add.at(out, (row[use], who[use]), 1)
        return out

    return dict(
        since=previous(fire, src),
        fired=first_tick(fire, src),
        dealt=first_tick(injury & (dst == j), src),
        dealt_i=first_tick(injury & (dst == i), src),
        received=first_tick(injury & (src == j), dst),
        killed=first_tick(fatal & (dst == j), src),
        lost=first_tick(fatal & (src == j), dst),
        death=first_tick(died, dst),
        hurt=previous(injury, dst),
        credits=previous(injury, src),
        steps=previous((kind == 3) & (src >= 0), src),
        nshots=count(fire & (k >= -31), src),
        short=count(fire & (k >= -7), src),
    )


def sample():
    raw = read()
    q = np.arange(len(raw["i"]))
    clock = raw["x"][:, np.searchsorted(raw["off"], [-32, -16, -8, 0])]
    live = clock[:, -1, :, 5] > 0
    keep = live[q, raw["i"]] & live[q, raw["j"]]
    z = {k: v[keep] for k, v in raw.items() if k in ["r", "tick", "i", "j", "start", "dmg"]}
    z.update(x=clock[keep], live=live[keep])
    z.update(events(z))
    team = 5 * (z["i"][:, None] // 5) + np.arange(5)
    ix = np.arange(len(team))[:, None]
    ally = z["live"][ix, team] & (team != z["i"][:, None])
    legal = ally & (z["since"][ix, team] >= 32)
    z.update(team=team, valid=legal, ally=ally)
    use = legal.any(1)
    z = {k: v[use] for k, v in z.items()}
    d = development()[0]
    f = d.iloc[z["r"]].reset_index(drop=True)
    f["seconds"] = (z["tick"] - z["start"]) / 64
    _, index, g = np.unique(f.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    arena = f["map"].to_numpy()[index]
    demo = z["r"][index]
    folds = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != a, arena == a) for a in np.unique(arena)],
    )
    plans = {s: [(a[g], b[g]) for a, b in cv] for s, cv in folds.items()}
    for cv in plans.values():
        assert (np.stack([b for a, b in cv]).sum(0) == 1).all()
    for t in range(3):
        missing = z["live"] & (z["x"][:, t, :, 5] <= 0)
        z["x"][:, t][missing] = z["x"][:, -1][missing]
    z.update(frame=f, plan=plans, won=f.win.to_numpy(bool) == (z["i"] < 5))
    return z


def labels(z):
    ally, valid, team, i, j = [z[k] for k in ["ally", "valid", "team", "i", "j"]]
    ix = np.arange(len(i))
    damage = np.where(ally, z["dealt"][ix[:, None], team], 999)
    when = damage.min(1)
    named = damage == when[:, None]
    match = valid & named & ((named.sum(1) == 1) & (when <= 192))[:, None]
    who = team[ix, damage.argmin(1)]
    shot = z["fired"][ix, who]
    resume = z["fired"][ix, i]
    ihit = z["dealt"][ix, i]
    finish = z["killed"][ix, who]
    live = z["death"][ix, who] > 320
    trade = z["lost"][ix, i]
    target = match & (finish <= 320)[:, None]
    traded = target & ((trade < finish) & (finish <= trade + 128))[:, None]
    replacement = ihit > when
    before = resume > when
    z.update(when=when, who=who, firing=shot, resume=resume, repeat=ihit, finish=finish, return_fire=trade)
    return dict(
        shared=match,
        replace=match & replacement[:, None],
        unanswered=match & before[:, None],
        late=match & ((shot >= 64) & (shot <= when))[:, None],
        finish=target,
        clean=target & live[:, None],
        trade=traded,
        safe_trade=traded & live[:, None],
        save=target & ((z["death"][ix, i] > 320) & live)[:, None],
        win=match & z["won"][:, None],
    )


def project(z):
    # Physical opportunities, not paths chosen by players. Exact cutoff only.
    frame = z["frame"]
    smoke = clouds(frame)
    x = z["x"]
    now = x[:, -1]
    eye = now[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    body = now[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    yaw, pitch = np.deg2rad(now[:, :, 3]), np.deg2rad(now[:, :, 4])
    gaze = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=2)

    def velocity(first, last):
        move = (x[:, last, :, :3] - x[:, first, :, :3]) / 2
        move[:, :, 2] = 0
        move *= np.minimum(1, 31.25 / np.linalg.norm(move, axis=2, keepdims=True).clip(min=1))
        return move * z["live"][:, :, None]

    move = velocity(1, 3)
    prev = velocity(0, 1)
    n = len(now)
    store = {
        key: np.zeros((n, 5, 4, 6), "f") for key in ["static", "forward", "reverse", "earlier", "gunner", "target"]
    }
    for name, group in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        local, col = np.where(z["live"][group[:, None], z["team"][group]])
        row = group[local]
        actor = z["team"][row, col]
        target = z["j"][row]
        start = eye[row, actor]
        head = eye[row, target]
        chest = body[row, target]
        face = gaze[row, actor]

        def lane(src, end, mid, scene=scene, row=row, face=face):
            hat = clear(scene, src, end)
            shirt = clear(scene, src, mid)
            blocked = obscured(smoke, row, src, mid)
            ok = (hat | shirt) & ~blocked
            a, b = align(src, end, face)
            c, d = align(src, mid, face)
            # Ignore wall and smoke for the heading control.
            wide = np.maximum(a, c)
            active = np.maximum(a * hat, c * shirt) * ~blocked
            tight = np.maximum(b * hat, d * shirt) * ~blocked
            return pack(ok, active, tight, wide, hat | shirt, blocked)

        store["static"][row, col, 0] = lane(start, head, chest)
        for key, motion in [("forward", move), ("reverse", -move), ("earlier", prev)]:
            for h, delta in enumerate(movement(scene, eye[group], body[group], motion[group])):
                shoe = delta[local, actor]
                vest = delta[local, target]
                store[key][row, col, h] = lane(start + shoe, head + vest, chest + vest)
                if key == "forward":
                    store["gunner"][row, col, h] = lane(start + shoe, head, chest)
                    store["target"][row, col, h] = lane(start, head + vest, chest + vest)
        del lane, mesh, scene, tri
    z.update(move=move)
    return store


def inputs(z, path):
    n = len(z["i"])
    ix = np.arange(n)
    idx = ix[:, None]
    i, j, team, valid = [z[k] for k in ["i", "j", "team", "valid"]]
    x = z["x"]
    now, old = x[:, -1], x[:, 1]
    a = degrees(now)
    lag = degrees(old)
    angle = a[idx, team, j[:, None]]
    enemy = a[idx, j[:, None], team]
    before = lag[idx, team, j[:, None]]
    distance = np.linalg.norm(now[idx, team, :3] - now[idx, j[:, None], :3], axis=2)
    near = np.exp(-distance / 900)
    to_i = now[idx, team, :3] - now[idx, i[:, None], :3]
    buddy = np.linalg.norm(to_i, axis=2)
    close = np.exp(-buddy / 600)
    face = np.exp(-angle / 20)
    aim = np.exp(-angle / 5)
    incoming = np.exp(-enemy / 20)
    old_face = np.exp(-before / 20)
    visible = path["static"][:, :, 0]
    free, lined, tight, _, wall, smoke = visible.transpose(2, 0, 1)
    move = z["move"]
    speed = np.linalg.norm(move, axis=2) / 31.25
    ammo = now[:, :, 8]
    ready = (ammo > 0) & (now[:, :, 9] == 0) & (now[:, :, 14] <= 0)
    stance = pack(
        ready,
        ammo.clip(0, 35) / 35,
        ammo <= 1,
        now[:, :, 9],
        now[:, :, 10],
        now[:, :, 11],
        now[:, :, 5] / 100,
        now[:, :, 6] / 100,
        now[:, :, 7] / 5000,
        (now[:, :, 14] > 0),
        speed,
        z["short"] / 5,
        z["nshots"] / 10,
        np.exp(-z["since"] / 32),
        np.exp(-z["steps"] / 32),
        np.exp(-z["hurt"] / 64),
        np.exp(-z["credits"] / 64),
    )
    # Angular separation of I and K as seen by J; both positions are known now.
    v = now[idx, team, :3] - now[idx, j[:, None], :3]
    unit = v / distance[:, :, None].clip(min=1)
    spread = 1 - (unit * unit[ix, i % 5, None]).sum(2)
    closing = ((move[idx, j[:, None]] - move[idx, team]) * unit).sum(2) / 31.25
    delta = (now[idx, team, 3] - old[idx, team, 3] + 180) % 360 - 180
    heading = pack(
        near,
        close,
        face,
        aim,
        incoming,
        np.exp(-enemy / 5),
        old_face,
        spread,
        face * close,
        face * near,
        face * spread,
        closing,
        closing * face,
        np.abs(delta) / 180,
        wall,
        smoke,
        free,
        lined,
        tight,
        free * face,
        free * incoming,
        free * near,
        free * spread,
    )
    static = np.concatenate([stance[idx, team], heading], axis=2)

    def peak(value):
        return np.max(value * valid[:, :, None], axis=1)

    controls = np.column_stack(
        [
            stance[ix, i],
            stance[ix, j],
            heading[ix, i % 5],
            peak(static),
            i < 5,
            z["dmg"] / 100,
            z["frame"].seconds.to_numpy() / 100,
            valid.sum(1),
            z["ally"].sum(1),
            z["live"].sum(1),
            np.sum(lined * valid, 1),
            np.sum(free * valid, 1),
            np.sum(free * (z["ally"] & ~valid), 1),
        ]
    )
    decay = np.array([1, 0.9, 0.75, 0.55])

    def basis(key, peer=False, cross=False, kinematic=False):
        raw = path[key]
        p = raw[idx, shift(valid)] if peer else raw
        sight = p[:, :, :, 0]
        wide = p[:, :, :, 1]
        center = p[:, :, :, 2]
        if kinematic:
            beta = p[:, :, :, 3]
            return pack(beta.max(2), beta.mean(2), beta[:, :, 0], beta[:, :, 3], (beta * decay).max(2))
        opening = (sight * decay).max(2)
        hit = (wide * decay).max(2)
        result = pack(
            opening,
            sight.mean(2),
            hit,
            (center * decay).max(2),
            wide.mean(2),
            opening * face,
            opening * near,
            opening * ready[idx, team],
            hit * ready[idx, team],
            opening * (1 - free),
        )
        if cross:
            # The target can slip one gun yet remain exposed to another.
            blind = 1 - raw[ix, i % 5, :, 0][:, None, :]
            opportunity = blind * sight
            result = np.concatenate(
                [
                    result,
                    pack(
                        (opportunity * decay).max(2),
                        (opportunity * wide * decay).max(2),
                        opportunity.mean(2),
                        opening * spread,
                        opening * close,
                        opening * incoming,
                    ),
                ],
                axis=2,
            )
        return result

    variants = {key: basis(key) for key in ["forward", "reverse", "target", "gunner", "earlier"]}
    variants.update(
        peer=basis("forward", peer=True), cross=basis("forward", cross=True), heading=basis("forward", kinematic=True)
    )
    # Freeze K alone, keeping J and I in motion, or I alone.
    for name, freeze in [("fixed_helper", team != i[:, None]), ("fixed_shooter", team == i[:, None])]:
        variants[name] = np.where(freeze[:, :, None], variants["target"], variants["forward"])
    rank = {"static": static, **{k: np.concatenate([static, v], 2) for k, v in variants.items()}}
    extra = {}
    for name, v in variants.items():
        # Use I projections unchanged for the peer control.
        initial = variants["forward"] if name == "peer" else v
        extra[name] = np.c_[peak(v), initial[ix, i % 5, :5]]
    z.update(free=free, opening=variants["forward"][:, :, 0], aim=aim)
    assert np.isfinite(controls).all()
    return controls, extra, rank


def fit(z, y, ctrl, extra, rank, split):
    strict = split == "strict"
    cv = z["plan"][split]
    valid = z["valid"]
    event = y["shared"].any(1)
    keys = list(extra) if strict else ["forward", "gunner", "reverse", "target", "earlier"]
    folds = tuple(np.stack(a) for a in zip(*cv, strict=True))
    seen, p = forecast(ctrl, {k: extra[k] for k in keys}, dict(shared=event), folds)
    assert seen.all()
    subset = ["replace", "trade", "late"]
    if strict:
        subset.extend(["unanswered", "finish", "safe_trade"])
    _, follow = forecast(ctrl, {"forward": extra["forward"]}, {k: y[k].any(1) for k in subset}, folds)
    p.update(follow)
    for name in p:
        p[name]["static"] = p[name].pop("raw")
    allocation = {}
    for key in ["static", *keys]:
        f = rank[key].astype(float)
        pred = np.zeros_like(valid, float)
        for train, test in cv:
            use = train & event
            beta = conditional(f[use], valid[use], y["shared"][use], penalty=8.0)
            scores = f[test] @ beta
            pred[test] = softmax(np.where(valid[test], scores, -np.inf), axis=1)
        np.testing.assert_allclose(pred.sum(1), 1)
        allocation[key] = pred
    bank = {}
    for task, laws in p.items():
        bank[task] = {k: rate[:, None] * allocation[k] for k, rate in laws.items()}
        if task == "shared":
            bank[task]["rate"] = laws["forward"][:, None] * allocation["static"]
            bank[task]["identity"] = laws["static"][:, None] * allocation["forward"]

        if task in ["trade", "late"]:
            # Test a specialist ranking, never conditioning on future events
            # outside the training side of each split.
            f = rank["forward"].astype(float)
            allocation_new = np.zeros_like(valid, float)
            for train, test in cv:
                use = train & y[task].any(1)
                beta = conditional(f[use], valid[use], y[task][use], penalty=8.0)
                allocation_new[test] = softmax(np.where(valid[test], f[test] @ beta, -np.inf), axis=1)
            bank[task]["refit"] = laws["forward"][:, None] * allocation_new
    return bank, allocation


def evaluate(rows, z, truth, split, bank, assignment):
    valid = z["valid"]
    hidden = ~(valid & (z["free"] > 0)).any(1)
    for task, laws in bank.items():
        y = truth[task]
        active = y.any(1)
        scores = {name: ((p - y) ** 2).sum(1) + (p.sum(1) - active) ** 2 for name, p in laws.items()}
        binary = {name: (p.sum(1) - active) ** 2 for name, p in laws.items()}
        comparisons = [(k, "forward") for k in laws if k != "forward"]
        if "cross" in laws:
            comparisons.append(("static", "cross"))
        if "refit" in laws:
            comparisons.append(("static", "refit"))
        full = np.ones(len(y), bool)
        scopes = [("all", scores, full), ("occurrence", binary, full)]
        if task == "shared":
            conditional_score = {k: ((p - y) ** 2).sum(1) for k, p in assignment.items()}
            scopes.append(("conditional", conditional_score, active))
            if split == "strict":
                scopes.extend(
                    [
                        ("hidden", scores, hidden),
                        ("visible", scores, ~hidden),
                        ("multiple", scores, valid.sum(1) > 1),
                        ("first", scores, np.isin(np.arange(len(y)), first(z, np.ones(len(y)), 0))),
                    ]
                )
        for scope, values, m in scopes:
            pairs = [(a, b) for a, b in comparisons if a in values and b in values]
            if scope not in ["all", "conditional"]:
                pairs = [(a, b) for a, b in pairs if a in ["static", "gunner", "reverse", "target", "peer"]]
            diff = np.column_stack([values[a][m] - values[b][m] for a, b in pairs])
            ci = intervals(z["frame"].iloc[m], np.ones(m.sum()) / m.sum(), diff)
            for j, (a, b) in enumerate(pairs):
                correct = m & active & (laws[b].argmax(1) == y.argmax(1))
                previous = m & active & (laws[a].argmax(1) == y.argmax(1))
                rec = dict(
                    target=task,
                    split=split,
                    scope=scope,
                    reference=a,
                    model=b,
                    n=m.sum(),
                    positive=active[m].sum(),
                    expected=laws[b][m].sum(),
                    base=values[a][m].mean(),
                    brier=values[b][m].mean(),
                    gain=diff[:, j].mean(),
                    correct=correct.sum(),
                    ref_correct=previous.sum(),
                    **{k: v[j] for k, v in ci.items()},
                )
                rows.append(rec)
                if a == "static" and b == "forward" and scope in ["all", "hidden"]:
                    print(
                        "result",
                        task,
                        split,
                        scope,
                        rec["n"],
                        rec["positive"],
                        rec["correct"],
                        rec["ref_correct"],
                        *[round(rec[k], 7) for k in ["base", "brier", "series_low", "series_high"]],
                        flush=True,
                    )


def calls(rows, z, truth, bank):
    for task, laws in bank.items():
        for model in ["static", "forward", "refit"]:
            if model not in laws:
                continue
            p = laws[model]
            power = p.max(1)
            who = p.argmax(1)
            for cut in [0.15, 0.30, 0.5] if task == "shared" else [0.10, 0.20]:
                a = first(z, power, cut)
                if len(a) == 0:
                    continue
                good = truth[task][a, who[a]]
                hit = a[good]
                rows.append(
                    dict(
                        target=task,
                        scope="alert",
                        split="strict",
                        model=model,
                        n=len(a),
                        threshold=cut,
                        positive=len(hit),
                        expected=power[a].sum(),
                        same=truth[task].any(1)[a].sum(),
                        series_n=z["frame"].iloc[a].series.nunique(),
                        lead=np.median(z["when"][hit]) if hit.size else None,
                        half=(z["firing"][hit] >= 32).sum(),
                        full=truth["late"][hit, who[hit]].sum(),
                        hidden=(z["free"][hit, who[hit]] == 0).sum(),
                        **{k: y[hit, who[hit]].sum() for k, y in truth.items() if k != "shared"},
                    )
                )
                if task == "shared" and model == "forward" and cut == 0.15:
                    for key in ["trade", "replace", "unanswered"]:
                        k = hit[truth[key][hit, who[hit]]]
                        gain = power[k] - laws["static"][k, who[k]]
                        rank = (
                            gain
                            + 0.12 * (z["free"][k, who[k]] == 0)
                            + 0.16 * (z["firing"][k] >= 32)
                            + 0.15 * (z["firing"][k] >= 64)
                        )
                        for j in k[np.argsort(-rank)[:3]]:
                            f = z["frame"].iloc[j]
                            print(
                                "case",
                                key,
                                f.demo,
                                f["round"],
                                z["r"][j],
                                z["tick"][j],
                                *[slot(z[v][j]) for v in ["i", "j", "who"]],
                                *[
                                    int(z[v][j])
                                    for v in ["firing", "when", "finish", "resume", "repeat", "return_fire"]
                                ],
                                int(z["free"][j, who[j]]),
                                round(float(z["opening"][j, who[j]]), 2),
                                round(laws["static"][j, who[j]], 3),
                                round(power[j], 3),
                                int(z["death"][j, z["who"][j]]),
                                int(z["won"][j]),
                                flush=True,
                            )


def main():
    z = sample()
    truth = labels(z)
    print("counts", len(z["r"]), z["frame"].series.nunique(), {k: int(y.sum()) for k, y in truth.items()}, flush=True)
    path = project(z)
    ctrl, extra, rank = inputs(z, path)
    rows = []
    for split in z["plan"]:
        bank, assignment = fit(z, truth, ctrl, extra, rank, split)
        evaluate(rows, z, truth, split, bank, assignment)
        if split == "strict":
            calls(rows, z, truth, bank)
    pd.DataFrame(rows).to_csv(OUT / "zunyitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
