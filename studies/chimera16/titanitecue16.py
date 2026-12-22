"""Titanite. Which additional CT will contest a supported C4 approach?

Spectator development study at Deltagrid impact ticks. Preplant fresh
gun damage, unique for that victim and no other gun damage on them
in the preceding 64 ticks. I and J may be on either side. Deltagrid
requires I alive, with a living ally and a surviving ally of J within
1600 units of I. Keep an inventory-confirmed T carrier C outside the
original pair and at least one living T escort within 800 3D units.
The original T may be an escort if still alive. Take CTs except the
one in the wounded pair. No attempt signal or claimed sight or intent.

Primary. Among eligible CTs, name the first exchanging positive opposing
gun damage with C or an escort in ticks 1..320 strictly before a plant.
Direction may be either way. Freeze roster and carrier role at impact.
If no unique first directed link, including short rounds, count none.
Other encounters may happen first. Compare projected Forward lines with
Static opportunities in six-state summed Brier holding clocks constant.
Secondary timings, directions, consequences and alerts exploratory.

Frame is relative to the end of the wound tick. J may be dead.
Carrier names are frozen even if the C4 is later passed or dropped.
There are no inferred starts or aborts from C4-in-hand or zone flags.
Missing plant timestamps mean no plant in the sampled round.
Other T or CT engagements need not involve the objective.

Late requires at least one second before either player of that first
exchange fires or deals or receives opposing gun HP, and before their
mutual hit. Defense requires the CT to hit first. Denial adds no plant
within 15s of impact, including T wins by eliminating CTs. Escort
requires one of the selected escorts to kill the first outside CT from
the exchange tick through +320 before a plant and before that CT damages
the initial carrier. These temporal labels imply no causal prevention.
Touched requires C to be in the first exchange. Drop requires that CT
to kill C before a plant by +320. Trade adds an escort killing the CT
within 128 ticks strictly later by +320. Planted means a plant within
15 seconds of impact on a contest. Carrier is a separate race across all
outside CTs to inflict the first gun HP on C before plant through +320,
irrespective of earlier escort fights. All labels stop at round end.

Static includes current aim, recent motion, HP, fire, movement relative
to the opposing player, closest-site route distance, gear, damage and
smoke, flash and wall estimates. Forward freezes aim, smoke and posture.
Move players horizontally at their most recent quarter-second velocity,
testing wall blockage at the chest and eyes every eight ticks. Probe
potential openings and aim at +8,16,32,64. Reverse flips motion. Short
uses Deltagrid's prior eighth-second velocity and quarter/half-second
forecasts. Defender and Attackers move only the named side. Peer moves
the added geometry to another living eligible CT whenever possible,
leaving team aggregates intact. Shield adds whether a CT can threaten C
while the escorts have little pressure on that CT. Other swaps C with
an escort only in those added projections. No knowledge of perception,
control inputs or future paths. Hidden means no clear line between any
eligible contestants in either direction at the read, allowing for the
estimated smoke screen and observer flash.

Training-only ridge occurrence, standardized with penalty 100, one joint
Newton update for extensions. Rank on fixed scales with ridge 10. Refit
the CT conditional logit on unique contact events within each training
fold, then combine with event odds for every evaluation clock. Narrow
targets refit event odds with contest ranks, except the separate Carrier
race which gets its own ranking. Binary heads are scored separately.
Rate and Name switch only the indicated component to Forward. Strict
holds out event, teams and map. Teams permits map overlap. Maps withholds
only map. All development panels overlap. Clocks get equal weight and
may overlap. Paired intervals resample whole series 10,000 times holding
forecasts fixed. Positive gain reduces Brier. Correct is the number of
top-ranked CTs right on actual events. Conditional rows require observed
events. First is one earliest eligible clock per round.

Alert rows give the first call per round per policy and threshold, naming
the top CT. Events counts hits. Same includes wrong names on actual
events. Lead is median ticks to the target's contest or carrier hit on
correct calls. One_second counts those hits at >=64 ticks, Late counts
the stricter clean lead for that named CT's contest. Additional columns
are observed outcomes for the same CT on correct calls only. Example
times are elapsed ticks relative to impact at 64 Hz. Slots one based.
Selected examples are retrospective. Absent times are 999 or infinity.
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
from reefhelp16 import flash
from reticlepath16 import align, movement
from scheelitecue16 import pack, shift
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from sugilitecue16 import forecast
from tidetail16 import intervals


def sample():
    d = development()[0]
    with np.load(OUT / "deltagrid-local.npz") as f:
        z = {
            k: f[k]
            for k in ["r", "tick", "start", "i", "j", "x", "live", "dmg", "wall", "screen", "line", "emit", "damage"]
        }
    with np.load(OUT / "grovebomb-local.npz") as f:
        for k in ["r", "tick"]:
            np.testing.assert_array_equal(z[k], f[k])
        z.update({k: f[k] for k in ["carry", "path", "zone", "active", "delay"]})
    i, j = z["i"], z["j"]
    c = z["carry"].argmax(1)
    u = np.arange(len(c))
    now = z["x"][:, -1]
    valid = z["live"][:, 5:] & (np.maximum(i, j)[:, None] != 5 + np.arange(5))
    d3 = np.linalg.norm(now[:, :5, :3] - now[u, c, None, :3], axis=2)
    escort = z["live"][:, :5] & (c[:, None] != np.arange(5)) & (d3 < 800)
    keep = z["carry"].any(1) & (i != c) & (j != c) & escort.any(1) & valid.any(1)
    z.update(valid=valid, c=c, escort=escort)
    z = {k: v[keep] for k, v in z.items()}
    f = d.iloc[z["r"]].reset_index(drop=True)
    f["seconds"] = (z["tick"] - z["start"]) / 64
    _, idx, group = np.unique(f.groupby(["series", "demo"]).ngroup(), return_index=True, return_inverse=True)
    demo = z["r"][idx]
    arena = f["map"].to_numpy()[idx]
    plan = dict(
        strict=list(partners(d, demo, 0, "both", True)),
        teams=list(partners(d, demo, 0, "both", False)),
        maps=[(arena != k, arena == k) for k in np.unique(arena)],
    )
    cv = {s: [(a[group], b[group]) for a, b in seq] for s, seq in plan.items()}
    for seq in cv.values():
        assert (np.stack([b for a, b in seq]).sum(0) == 1).all()
    team = z["carry"][:, :5] | z["escort"]
    link = z["valid"][:, :, None] & team[:, None, :]
    assert link.reshape(len(link), -1).any(1).all()
    z.update(
        frame=f,
        cv=cv,
        team=team,
        link=link,
        plant=np.where(np.isfinite(z["delay"]), z["delay"] * 64, np.inf),
        won=f.win.to_numpy(bool),
    )
    return z


def outcomes(z):
    e = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    ix = np.arange(n)
    a, b = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    count = b - a
    row = np.repeat(ix, count)
    k = np.arange(len(row)) + (a + count - count.cumsum())[row]
    dt = e[k, 1] - z["tick"][row]
    use = (dt > 0) & (dt <= 320)
    row, dt = row[use], dt[use]
    src, dst, gun, kind, hp = e[k[use], 2:].T
    valid = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
    before = dt < z["plant"][row]
    hit = valid & (kind == 0) & (hp > 0)
    shot = (src >= 0) & (gun == 1) & (kind == 2)
    dead = valid & (kind == 1)

    def pair(mask):
        t = np.full((n, 10, 10), 999)
        np.minimum.at(t, (row[mask], src[mask], dst[mask]), dt[mask])
        return t

    def actor(mask, key):
        t = np.full((n, 10), 999)
        np.minimum.at(t, (row[mask], key[mask]), dt[mask])
        return t

    harm = pair(hit & before)
    kill = pair(dead)
    fire = actor(shot, src)
    personal = np.minimum(fire, np.minimum(actor(hit, src), actor(hit, dst)))
    out = np.where(z["link"], harm[:, 5:, :5], 999)
    back = np.where(z["link"], harm[:, :5, 5:].transpose(0, 2, 1), 999)
    links = np.stack([out, back], axis=-1).reshape(n, -1)
    first_ix = links.argmin(1)
    when = links.min(1)
    active = (when <= 320) & ((links == when[:, None]).sum(1) == 1)
    b = first_ix // 10 + 5
    t = first_ix // 2 % 5
    ct = first_ix % 2 == 0
    c = z["c"]
    member = active[:, None] & (np.arange(5) == b[:, None] - 5)
    direct = t == c
    lead = np.minimum(personal[ix, b], personal[ix, t])
    late = (lead >= 64) & (when >= 64)
    plant15 = z["plant"] <= 960
    dropped = kill[ix, b, c] < np.minimum(z["plant"], 321)
    # Explicit carrier danger irrespective of earlier fights against escorts.
    exposure = out[ix, :, c]
    direct_tick = exposure.min(1)
    actual = exposure == direct_tick[:, None]
    attack = actual & ((direct_tick <= 320) & (actual.sum(1) == 1))[:, None]
    to_ct = kill[ix, :, b][:, :5]
    answer = np.where(z["escort"], to_ct, 999).min(1)
    answer_by = np.where(z["escort"], to_ct, 999).argmin(1)
    suppress = (answer <= 320) & (answer < z["plant"]) & (answer >= when) & (answer < harm[ix, b, c])
    traded = dropped & (answer > kill[ix, b, c]) & (answer <= kill[ix, b, c] + 128)
    z.update(
        when=when,
        threat=b,
        opponent=t,
        ct=ct,
        lead=lead,
        direct=direct,
        plant15=plant15,
        attack=direct_tick,
        attack_ct=exposure.argmin(1) + 5,
        kill_bomb=kill[ix, b, c],
        escort_fire=answer,
        by=answer_by,
        drop=dropped,
        traded=traded,
        press=harm[ix, b, c],
    )
    assert not (member & ~z["valid"]).any() and not (attack & ~z["valid"]).any()
    return dict(
        contest=member,
        late=member & late[:, None],
        carrier=attack,
        defense=member & ct[:, None],
        denial=member & (ct & ~plant15)[:, None],
        escort=member & suppress[:, None],
        touched=member & direct[:, None],
        drop=member & dropped[:, None],
        trade=member & traded[:, None],
        planted=member & plant15[:, None],
    )


def rays(z):
    # New probes for a simultaneous CT and T move. Clipped at chest and eye height.
    x = z["x"]
    now = x[:, -1]
    eye = now[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * now[:, :, 11]
    body = now[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * now[:, :, 11]
    yaw, pitch = np.deg2rad(now[:, :, 3]), np.deg2rad(now[:, :, 4])
    gaze = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    speed = (now[:, :, :3] - x[:, 3, :, :3]) / 2
    speed[:, :, 2] = 0
    speed *= np.minimum(1, 31.25 / np.linalg.norm(speed, axis=2, keepdims=True).clip(min=1))
    speed *= z["live"][:, :, None]
    smoke = clouds(z["frame"])
    bank = {k: np.zeros((len(x), 5, 5, 4, 4), "f") for k in ["forward", "reverse", "defender", "attackers"]}
    for name, group in z["frame"].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        v, b, t = np.where(z["link"][group])
        r = group[v]
        ct = 5 + b

        def test(db, dt, scene=scene, r=r, ct=ct, t=t):
            ce = eye[r, ct] + db
            te = eye[r, t] + dt
            cb = body[r, ct] + db
            tb = body[r, t] + dt
            head = clear(scene, ce, te)
            chest = clear(scene, ce, tb)
            shoulder = clear(scene, te, cb)
            screen = ~obscured(smoke, r, ce, tb)
            other = ~obscured(smoke, r, te, cb)
            a, b = align(ce, te, gaze[r, ct])
            c, d = align(ce, tb, gaze[r, ct])
            f, g = align(te, ce, gaze[r, t])
            h, j = align(te, cb, gaze[r, t])
            return pack(
                (head | chest) & screen,
                (head | shoulder) & other,
                np.maximum(np.maximum(a, b) * head, np.maximum(c, d) * chest) * screen,
                np.maximum(np.maximum(f, g) * head, np.maximum(h, j) * shoulder) * other,
            )

        for key, vel in [("forward", speed), ("reverse", -speed)]:
            for step, delta in enumerate(movement(scene, eye[group], body[group], vel[group])):
                db, dt = delta[v, ct], delta[v, t]
                bank[key][r, b, t, step] = test(db, dt)
                if key == "forward":
                    bank["defender"][r, b, t, step] = test(db, 0)
                    bank["attackers"][r, b, t, step] = test(0, dt)
        del test, mesh, scene, tri
    z["speed"] = speed
    return bank


def predictors(z, paths):
    n = len(z["r"])
    ix = np.arange(n)
    valid, team, c, link = [z[k] for k in ["valid", "team", "c", "link"]]
    escort = z["escort"]
    carry = z["carry"][:, :5]
    x = z["x"][:, -1]
    blind = flash(z)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & ~blind
    dist = np.linalg.norm(x[:, 5:, None, :3] - x[:, None, :5, :3], axis=3)
    close = np.exp(-dist / 850)
    move = z["speed"]
    velocity = np.linalg.norm(move, axis=2) / 31.25
    toward = ((move[:, 5:, None] - move[:, None, :5]) * (x[:, None, :5, :3] - x[:, 5:, None, :3])).sum(3) / (
        dist.clip(min=1) * 31.25
    )
    now = np.exp(-degrees(x) / 20)
    old = np.exp(-degrees(z["x"][:, 2]) / 20)
    visible = z["wall"][:, 1] & ~z["screen"][:, 1] & ~blind[:, :, None]
    aim = now[:, 5:, :5]
    face = now[:, :5, 5:].transpose(0, 2, 1)
    sight = visible[:, 5:, :5]
    back = visible[:, :5, 5:].transpose(0, 2, 1)
    z["hidden"] = ~(link & (sight | back)).any((1, 2))
    route = z["path"][:, :, 1]
    site = route[ix, :, c].argmin(1)
    near = np.exp(-route[ix, site] / 900)
    progress = ((z["path"][ix, site, 0] - route[ix, site]) / 125).clip(-1, 1)
    arm = pack(
        x[:, :, 5] / 100,
        x[:, :, 7] / 5000,
        x[:, :, 6] / 100,
        ready,
        blind,
        x[:, :, 10],
        x[:, :, 9],
        x[:, :, 8].clip(0, 30) / 30,
        velocity,
        near,
        progress,
        z["emit"][:, 1, :, 0].clip(0, 6) / 6,
        z["emit"][:, 1, :, 1].clip(0, 4) / 4,
        z["damage"][:, 1].sum(2).clip(0, 100) / 100,
        z["damage"][:, 1].sum(1).clip(0, 100) / 100,
    )
    static = pack(
        close,
        close**2,
        aim,
        face,
        aim * face,
        close * aim,
        close * face,
        sight,
        back,
        sight * aim,
        back * face,
        sight * close,
        back * close,
        sight * aim * ready[:, 5:, None],
        back * face * ready[:, None, :5],
        old[:, 5:, :5],
        old[:, :5, 5:].transpose(0, 2, 1),
        z["screen"][:, 1, 5:, :5],
        z["wall"][:, 1, 5:, :5],
        toward,
        close * toward,
        ready[:, None, :5] * face,
        velocity[:, None, :5] * face,
    )

    def aggregate_t(data, m):
        return (data * m[:, None, :, None]).max(2)

    def aggregate_b(values):
        return (values * valid[:, :, None]).max(1)

    def cat(*cols):
        return np.concatenate(cols, axis=2)

    carrier = aggregate_t(static, carry)
    region = aggregate_t(static, team)
    body = cat(arm[:, 5:], region, carrier[:, :, :11])
    t = np.minimum(z["i"], z["j"])
    b = np.maximum(z["i"], z["j"])
    side = z["i"] >= 5
    zone = z["zone"][ix, c]
    active = z["active"][ix, c]
    clock = z["frame"].seconds.to_numpy() / 100
    base = np.column_stack(
        [
            aggregate_b(body),
            arm[ix, c],
            (arm[:, :5] * escort[:, :, None]).max(1),
            clock,
            clock**2,
            np.exp(4 * (clock - 1)).clip(0, 3),
            valid.sum(1),
            escort.sum(1),
            z["live"][:, :5].sum(1),
            z["live"][:, 5:].sum(1),
            zone,
            active,
            side,
            z["dmg"] / 100,
            x[ix, t, 5] / 100,
            x[ix, b, 5] / 100,
            near[ix, t],
            near[ix, b],
            near[ix, c] ** 2,
            progress[ix, c] * near[ix, c],
            (link * sight).sum((1, 2)),
            (link * back).sum((1, 2)),
        ]
    )
    z.update(zone=zone, active=active, near=near[ix, c])

    def summarize(raw):
        weight = np.array([1, 0.9, 0.72, 0.45])
        a, r, p, q = np.moveaxis(raw, 4, 0)
        a = a * (~blind[:, 5:, None, None])
        r = r * (~blind[:, None, :5, None])
        p = p * a
        q = q * r
        return pack(
            (a * weight).max(3),
            (r * weight).max(3),
            a.mean(3),
            r.mean(3),
            (p * weight).max(3),
            (q * weight).max(3),
            p.mean(3),
            q.mean(3),
            (p * weight).max(3) * ready[:, 5:, None],
            (q * weight).max(3) * ready[:, None, :5],
            (a * weight).max(3) * aim,
            (r * weight).max(3) * face,
            (a * weight).max(3) * close,
        )

    def linked(summary, m):
        return cat(aggregate_t(summary, team), aggregate_t(summary, m)[:, :, :6])

    def protection(raw, holder):
        # Track windows to pressure the carrier while the other Ts have
        # little return pressure on this particular defender.
        a, r, p, q = np.moveaxis(raw, 4, 0)
        ray = aggregate_t(a, holder) * ~blind[:, 5:, None]
        outbound = aggregate_t(p, holder) * ready[:, 5:, None]
        cover = team & ~holder
        overlap = aggregate_t(r * ready[:, None, :5, None], cover)
        support = aggregate_t(q * ready[:, None, :5, None], cover)
        first = np.cumsum(overlap, axis=2)
        return pack(
            (ray * (first == 0)).max(2),
            (ray * (1 - overlap)).mean(2),
            (outbound * (1 - support)).max(2),
            (outbound * support).max(2),
            (ray * support).max(2),
            (ray * (1 - support)).mean(2),
            support.max(2),
        )

    point = {k: linked(summarize(v), carry) for k, v in paths.items()}
    base_move = point["forward"]
    alternate = shift(team)[ix, c][:, None] == np.arange(5)
    point["peer"] = base_move[ix[:, None], shift(valid)]
    point["shield"] = cat(base_move, protection(paths["forward"], carry))
    point["other"] = cat(linked(summarize(paths["forward"]), alternate), protection(paths["forward"], alternate))
    # Independent old quarter/half-second projection from the preceding eighth.
    motion = z["line"][:, :2]
    front = motion[:, :, 5:, :5].max(1)
    rear = motion[:, :, :5, 5:].max(1).transpose(0, 2, 1)
    point["short"] = linked(
        pack(
            front,
            rear,
            front * aim,
            rear * face,
            front * close,
            rear * close,
            ready[:, 5:, None] * front,
            ready[:, None, :5] * rear,
        ),
        carry,
    )
    sums = {k: aggregate_b(v) for k, v in point.items()}
    rank = {"static": body, **{k: cat(body, v) for k, v in point.items()}}
    assert np.isfinite(base).all() and all(np.isfinite(a).all() for a in rank.values())
    return base, sums, rank


def assignment(cv, x, v, y):
    active = y.any(1)
    p = np.zeros_like(v, float)
    x = x.astype(float)
    for a, b in cv:
        seen = a & active
        beta = conditional(x[seen], v[seen], y[seen], penalty=10)
        p[b] = softmax(np.where(v[b], x[b] @ beta, -np.inf), axis=1)
    assert np.allclose(p.sum(1), 1)
    return p


def learn(z, y, data, split):
    base, extra, rank = data
    strict = split == "strict"
    cv = z["cv"][split]
    folds = tuple(np.stack(a) for a in zip(*cv, strict=True))
    names = list(extra) if strict else ["forward", "short"]
    main = {k: extra[k] for k in names}
    seen, prob = forecast(base, main, dict(contest=y["contest"].any(1)), folds)
    assert seen.all()
    secondary = ["carrier", "late", "denial"] + (["defense", "escort"] if strict else [])
    labels = {task: y[task].any(1) for task in secondary}
    labels["plant"] = z["plant15"]
    _, more = forecast(base, {"forward": extra["forward"]}, labels, folds)
    prob.update(more)
    for k in prob:
        prob[k]["static"] = prob[k].pop("raw")
    ranks = {k: assignment(cv, rank[k], z["valid"], y["contest"]) for k in prob["contest"]}
    # Candidate reassignment preserves all row-wise maxima, hence event mass.
    if strict:
        np.testing.assert_allclose(prob["contest"]["peer"], prob["contest"]["forward"])
    bank = {}
    for task, models in prob.items():
        if task == "plant":
            continue
        bank[task] = {}
        for tag, p in models.items():
            who = ranks[tag] if task != "carrier" else assignment(cv, rank[tag], z["valid"], y[task])
            bank[task][tag] = who * p[:, None]
        if task == "contest":
            bank[task]["rate"] = ranks["static"] * models["forward"][:, None]
            bank[task]["name"] = ranks["forward"] * models["static"][:, None]
    return bank, ranks, prob["plant"]


def scores(rows, z, y, bank, ranks, plant, split):
    n = len(z["r"])
    all_ = np.ones(n, bool)
    for target, law in bank.items():
        active = y[target].any(1)
        binary = {k: (p.sum(1) - active) ** 2 for k, p in law.items()}
        loss = {k: binary[k] + ((p - y[target]) ** 2).sum(1) for k, p in law.items()}
        pairs = [(k, "forward") for k in law if k != "forward"]
        if "other" in law:
            pairs.append(("other", "shield"))
        scopes = [("all", loss, all_), ("binary", binary, all_)]
        if target == "contest":
            cond = {k: ((p - y[target]) ** 2).sum(1) for k, p in ranks.items()}
            scopes.append(("conditional", cond, active))
            if split == "strict":
                scopes.extend(
                    [
                        ("hidden", loss, z["hidden"]),
                        ("active_c4", loss, z["active"] | z["zone"]),
                        ("near_site", loss, z["near"] > np.exp(-800 / 900)),
                        ("first", loss, np.isin(np.arange(n), first(z, all_, 0))),
                    ]
                )
        for scope, values, m in scopes:
            comparisons = [(a, b) for a, b in pairs if a in values and b in values]
            if scope not in ["all", "conditional"]:
                comparisons = [(a, b) for a, b in comparisons if a in ["static", "short", "reverse"]]
            d = np.column_stack([values[a][m] - values[b][m] for a, b in comparisons])
            ci = intervals(z["frame"].iloc[m], np.ones(m.sum()) / m.sum(), d)
            for j, (a, b) in enumerate(comparisons):
                correct = active & m & (law[b].argmax(1) == y[target].argmax(1))
                old = active & m & (law[a].argmax(1) == y[target].argmax(1))
                rec = dict(
                    split=split,
                    target=target,
                    scope=scope,
                    ref=a,
                    model=b,
                    n=m.sum(),
                    events=active[m].sum(),
                    expected=law[b][m].sum(),
                    base=values[a][m].mean(),
                    brier=values[b][m].mean(),
                    gain=d[:, j].mean(),
                    correct=correct.sum(),
                    ref_correct=old.sum(),
                    **{k: v[j] for k, v in ci.items()},
                )
                rows.append(rec)
                if a == "static" and scope in ["all", "hidden"]:
                    print(
                        "result",
                        target,
                        split,
                        scope,
                        rec["n"],
                        rec["events"],
                        rec["correct"],
                        rec["ref_correct"],
                        *[round(rec[k], 7) for k in ["base", "brier", "series_low", "series_high"]],
                        flush=True,
                    )
    before = (plant["static"] - z["plant15"]) ** 2
    after = (plant["forward"] - z["plant15"]) ** 2
    ci = intervals(z["frame"], np.ones(n) / n, (before - after)[:, None])
    rows.append(
        dict(
            split=split,
            target="plant15",
            scope="binary",
            ref="static",
            model="forward",
            n=n,
            events=z["plant15"].sum(),
            expected=plant["forward"].sum(),
            base=before.mean(),
            brier=after.mean(),
            gain=(before - after).mean(),
            **{k: v[0] for k, v in ci.items()},
        )
    )


def calls(rows, z, y, bank):
    for target, law in bank.items():
        for model in ["static", "forward"]:
            cutoff = [0.3, 0.5] if target == "contest" else [0.15, 0.30]
            for cut in cutoff:
                power = law[model].max(1)
                call = first(z, power, cut)
                if not len(call):
                    continue
                choice = law[model].argmax(1)
                correct = y[target][call, choice[call]]
                hit = call[correct]
                lead = z["attack"] if target == "carrier" else z["when"]
                counts = {k: v[hit, choice[hit]].sum() for k, v in y.items()}
                rows.append(
                    dict(
                        split="strict",
                        target=target,
                        scope="alert",
                        model=model,
                        n=len(call),
                        events=correct.sum(),
                        threshold=cut,
                        expected=power[call].sum(),
                        same=y[target][call].any(1).sum(),
                        lead=np.median(lead[hit]) if hit.size else None,
                        one_second=(lead[hit] >= 64).sum(),
                        hidden=z["hidden"][hit].sum(),
                        series_n=z["frame"].iloc[call].series.nunique(),
                        **counts,
                    )
                )
                if target == "contest" and model == "forward" and cut == 0.30:
                    for kind in ["escort", "drop", "trade", "denial"]:
                        use = hit[y[kind][hit, choice[hit]]]
                        advantage = power[use] - law["static"][use, choice[use]]
                        rank = advantage + 0.2 * (z["lead"][use] >= 64) + 0.10 * z["hidden"][use]
                        for q in use[np.argsort(-rank)[:3]]:
                            rec = z["frame"].iloc[q]
                            print(
                                "case",
                                kind,
                                rec.demo,
                                rec["round"],
                                z["r"][q],
                                z["tick"][q],
                                *[slot(z[k][q]) for k in ["i", "j", "c", "threat", "opponent", "by"]],
                                *[
                                    int(z[k][q])
                                    for k in [
                                        "ct",
                                        "when",
                                        "lead",
                                        "press",
                                        "kill_bomb",
                                        "escort_fire",
                                        "hidden",
                                        "won",
                                    ]
                                ],
                                round(float(z["plant"][q]), 1),
                                round(law["static"][q, choice[q]], 3),
                                round(power[q], 3),
                                flush=True,
                            )


def main():
    z = sample()
    y = outcomes(z)
    print("count", len(z["r"]), z["frame"].series.nunique(), {k: int(v.sum()) for k, v in y.items()}, flush=True)
    data = predictors(z, rays(z))
    rows = []
    for split in z["cv"]:
        bank, roles, plant = learn(z, y, data, split)
        scores(rows, z, y, bank, roles, plant, split)
        if split == "strict":
            calls(rows, z, y, bank)
    pd.DataFrame(rows).to_csv(OUT / "titanitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
