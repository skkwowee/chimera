"""Zinnia. Forecast the opening exchange from reactions to anonymous step reports.

Fixed primary is the summed Brier score for which friendly player deals
the first unique opposing gun HP hit after the update, Joint versus
Motion. At a Yarrowbay pause, the team has not fired for one second, has
no estimated screen contact at three half-second samples, and has a
step report in the last second. Revisit one second later. The team must
remain silent with unchanged friendly HP and all ten players alive.
No later information is used to select clocks. This survivor cohort does
not represent all original cues. Only development games are used.

Anonymous steps and shots are estimated from replay radii and interpolated
poses. Discount bins of 125 ms with a possible friendly emission other
than self. The update uses 1100 units for steps and 2000 for gun reports
at positions interpolated from 0, .25, .5 and 1 second, with last available
sample carried forward if missing. Missing streams give no reports. No
assumption of perception, communication or causal benefit. Static map
probes ignore smoke, scope and flash. The update does not know if an
opponent became visible. No opposing location or identity enters the
player inputs. The initial screen filter accounts for smoke and flash.

Frozen uses original Yarrowbay telemetry and static access to 96 quantiles
of probable step regions. Motion adds friendly movement during the update.
Joint adds current access and changes relative to the original regions.
Turn isolates aiming change with positions held fixed. Walk uses movement
and changing geometry. Actual uses current access without explicit change.
Old, Wrong, Flat and Peer replace the update region with a lagged report
pattern, rotate the report bits, use uniform map cells or rotate the
derived player features. Squad uses the maximum across the five players.
Update adds new acoustic proxies to Motion. Complete adds them to Joint.
Team adds only aggregate reports to Joint. Gun and Step add individual
reports to Team. Oldstep and Wrongstep replace personal steps in Complete
with prior or cyclic peer reports, likewise Oldgun and Wronggun. Paired
adds a player's interaction with other players' inferred coverage. Before
uses their original coverage and Swapcover uses rotated report bits.

Outcomes span +1..256 ticks after update or round end. Give and Take
require the first gun HP exchange to identify one unique opposing pair.
Contact is either. Late also requires no gun HP exchange, friendly shot
or death before +64. Safe requires Give and survival, Initiative and
Exposed require personal gun HP in the indicated direction first. Hold
and Loss require Give or Take plus a respective live-player lead or
deficit at +4 and +6 seconds. Convert requires Give and winning the round.
Trade counts killing the enemy who just killed another ally with guns,
within two seconds of that loss in the four-second window. Signed scores
Give minus Take. Given_contact is a retrospective assessment of direction
at the realized first pair, using smoothed Give versus Take probabilities.

Calls take the first crossing per side-round and the top slot with ties
by lowest ID. Lead is median seconds after update on hits. Second counts
hits at least a second later. Match one pair of originally armed reporters
per clock by original risk, current displacement and prior alignment.
Matched caps displacement differences at 90 units and risk gaps at .05.
Compare higher versus lower turn alignment gain, approach, opening access
or new personal step report, subtracting Frozen risk differences.

Clipped ridge scores exclude both test teams, tournament and map. Slot
scores sum marginal squared errors across teammates. Team refits pool
features by mean and maximum. Positive gains denote error reduction or
pick accuracy improvement. Calls give observed minus forecast rate. Series
bootstrap intervals condition on fitted scores. Secondary tests exploratory.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from groveview16 import clock
from history16 import OUT
from pairpaths16 import graph
from quinceview16 import heading
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from xyliaview16 import norm
from yarrowbayview16 import earliest, hypothesis, prepare, timeline


def sample():
    d, t, blocks = prepare()
    end = timeline(d, t)
    current = end[np.arange(len(end))[:, None], t["team"]]
    mask = (t["own_fire"].min(1) > 64) & (t["death"].min(1) > 64) & (current[:, :, 4] == t["now"][:, :, 5]).all(1)
    assert np.all(t["lag"][mask] > 64)
    t.update(current=current, tick=clock(d)[t["r"]] + 64)
    print("kept", mask.sum(), len(mask), flush=True)
    return d, {k: v[mask] for k, v in t.items()}, {k: v[mask] for k, v in blocks.items()}


def labels(d, t):
    r = t["r"]
    team = t["team"]
    slots = t["dealer"][:, None] == team
    victim = t["victim"][:, None] == team
    first = t["lag"] - 64
    fire = t["own_fire"] - 64
    assert first.min() > 0 and fire.min() > 0
    lead = (t["margin"] > 0).all(1)
    behind = (t["margin"] < 0).all(1)
    n = len(r)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    roots = np.zeros(len(d), int)
    for group in d.groupby(["series", "demo", "round"]).indices.values():
        roots[group] = group.min()
    death = np.full((n, 5), 999)
    hurt = death.copy()
    dealt = death.copy()
    kill = death.copy()
    trade = death.copy()
    for k, q in enumerate(roots[r]):
        a, b = np.searchsorted(raw[:, 0], [q, q + 1])
        events = raw[a:b]
        _, tick, i, j, gun, kind, amount = events.T
        lag = tick - t["tick"][k]
        span = (lag > 0) & (lag <= 256)
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (gun == 1)
        contact = (kind == 0) & opp & (amount > 0) & span
        friendly = i // 5 == t["side"][k]
        own = j // 5 == t["side"][k]
        for result, actor, sel in [
            (death, j, (kind == 1) & own & span),
            (hurt, j, contact & own),
            (dealt, i, contact & friendly),
            (kill, i, (kind == 1) & friendly & opp & span),
        ]:
            np.minimum.at(result[k], actor[sel] % 5, lag[sel])
        for e in np.flatnonzero(span & opp & own & (kind == 1)):
            response = (kind == 1) & opp & friendly & (j == i[e]) & (i != j[e]) & (lag > lag[e]) & (lag <= lag[e] + 128)
            np.minimum.at(trade[k], i[response] % 5, lag[response])
    np.testing.assert_array_equal(np.minimum(dealt.min(1), hurt.min(1)), np.where(first > 256, 999, first))
    alive = death > 256
    clean = (first >= 64) & (fire.min(1) >= 64) & (death.min(1) >= 64)
    actor = slots | victim
    t.update(dealt=dealt, fire=fire, death_at=death, first=first, hurt=hurt, kill=kill, trade=trade)
    return dict(
        give=slots,
        take=victim,
        contact=actor,
        hold=slots & lead[:, None],
        loss=victim & behind[:, None],
        late=actor & clean[:, None],
        safe=slots & alive,
        initiative=dealt < hurt,
        exposed=hurt < dealt,
        fire=fire <= 256,
        frag=kill <= 256,
        dead=~alive,
        trade=trade < 999,
        convert=slots & t["won"][:, None],
    )


def movement(start, end):
    delta = end[:, :, :2] - start[:, :, :2]
    v = heading(end[:, :, 3])
    angle = np.deg2rad(wrap(end[:, :, 3] - start[:, :, 3]))
    gap = norm(end[:, None, :, :3] - end[:, :, None, :3])
    old = norm(start[:, None, :, :3] - start[:, :, None, :3])
    side = v[:, :, 0] * delta[:, :, 1] - v[:, :, 1] * delta[:, :, 0]
    friends = ~np.eye(5, dtype=bool)
    weight = np.exp(-gap / 600) * friends
    alignment = (v[:, None] * v[:, :, None]).sum(3)
    return np.stack(
        [
            norm(delta) / 240,
            (delta * v).sum(2) / 240,
            side / 240,
            abs(side) / 240,
            norm(delta) > 150,
            norm(delta) < 30,
            np.cos(angle),
            np.sin(angle),
            abs(angle) > 0.52,
            abs(angle) > 0.9,
            weight.sum(2),
            weight.max(2),
            (weight * alignment).sum(2),
            (weight * (gap - old)).sum(2) / 240,
            (weight * alignment).max(2),
        ],
        2,
    )


def follow(d, t):
    """Estimate new anonymous cues through the update, removing friendly bins."""
    r = t["r"]
    start = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r, -1, :, :3]
    bank = np.zeros((len(d), 3, 10, 5), np.float32)
    for s, m in d.groupby(["series", "demo"]).indices:
        with np.load(OUT / "bayview_local" / f"{s}_{m}.npz") as f:
            bank[f["r"]] = f["x"]
    pose = bank[r]
    old = start.copy()
    for k in range(3):
        pose[:, k, :, :3] = np.where(pose[:, k, :, 4, None] > 0, pose[:, k, :, :3], old)
        old = pose[:, k, :, :3]
    grid = np.concatenate([start[:, None], pose[:, :, :, :3]], axis=1)
    raw = np.load(OUT / "popfire-local.npz")["events"]
    roots = np.zeros(len(d), int)
    for group in d.groupby(["series", "demo", "round"]).indices.values():
        roots[group] = group.min()
    rows = []
    for k, q in enumerate(roots[r]):
        a, b = np.searchsorted(raw[:, 0], [q, q + 1])
        _, tick, i, _, gun, kind, _ = raw[a:b].T
        dt = tick - t["tick"][k] + 64
        use = (dt > 0) & (dt <= 64) & (i >= 0) & ((kind == 3) | ((kind == 2) & (gun == 1)))
        if use.any():
            rows.append(np.c_[np.full(use.sum(), k), dt[use], i[use], kind[use] == 3])
    idx, dt, actor, step = np.vstack(rows).astype(int).T
    knots = np.array([0, 16, 32, 64])
    hi = np.searchsorted(knots, dt)
    f = ((dt - knots[hi - 1]) / (knots[hi] - knots[hi - 1]))[:, None, None]
    p = f * grid[idx, hi] + (1 - f) * grid[idx, hi - 1]
    row = np.arange(len(actor))
    team = t["team"][idx]
    ev, who = np.where(
        (norm(p[row[:, None], team] - p[row, actor, None]) <= np.where(step, 1100, 2000)[:, None])
        & (actor[:, None] != team)
    )
    pulse = np.zeros((2, len(r), 5, 2, 8), bool)
    friendly = actor // 5 == t["side"][idx]
    pulse[friendly[ev].astype(int), idx[ev], who, step[ev], (64 - dt[ev]) // 8] = True
    bits = pulse[0] & ~pulse[1]
    t.update(bits2=bits, again=bits.any((1, 2, 3)), freshstep=bits[:, :, 1].any(2), half=pose[:, 1])
    count = bits.reshape(len(r), 5, 4, 4).sum(3)
    return np.concatenate([count / 4, count > 0, np.broadcast_to(count.mean(1, keepdims=True), count.shape)], 2)


def probe(scene, points, w, pose):
    q = (np.arange(96) + 0.5) / 96
    cells = points[np.stack([np.searchsorted(v, q) for v in w.cumsum(1)])].copy()
    cells[:, :, 2] += 48
    head = pose[:, :, :3].copy()
    head[:, :, 2] += 62
    src, dst = np.broadcast_arrays(head[:, :, None], cells[:, None])
    vector = dst - src
    radius = norm(vector)
    xy = vector[:, :, :, :2] / norm(vector[:, :, :, :2]).clip(1)[:, :, :, None]
    los = clear(scene, src.reshape(-1, 3), dst.reshape(-1, 3)).reshape(radius.shape)
    return radius, xy, los


def features(scene, points, w, first, last):
    d, v, visible = probe(scene, points, w, first)
    e, u, opened = probe(scene, points, w, last)
    start = heading(first[:, :, 3])
    end = heading(last[:, :, 3])
    align = (v * start[:, :, None]).sum(3)
    current = (u * end[:, :, None]).sum(3)
    turned = (v * end[:, :, None]).sum(3)
    translation = (u * start[:, :, None]).sum(3)

    def block(gap, aim, line):
        active = line & (aim > 0.85)
        return np.stack(
            [
                np.exp(-gap / 550),
                gap < 750,
                aim,
                aim > 0.95,
                line,
                line * aim,
                active,
                active & (gap < 850),
                active & (aim > 0.98),
                (gap == gap.min(1, keepdims=True)),
                active & (active.sum(1, keepdims=True) > 1),
            ],
            3,
        ).mean(2)

    original = block(d, align, visible)
    final = block(e, current, opened)
    close = (d - e) / 245
    direction = turned - align
    delta = np.stack(
        [
            direction,
            direction * visible,
            direction * (d < 900),
            translation - align,
            close,
            close * visible,
            opened & ~visible,
            visible & ~opened,
            (current > 0.85) & (align <= 0.85),
            opened & (current > 0.85) & ~(visible & (align > 0.85)),
            opened & (current > 0.85) & (close > 0.3),
        ],
        3,
    ).mean(2)
    return original, final, delta


def geometry(d, t, blocks):
    r = t["r"]
    n = len(r)
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        keep = np.unique(np.floor(tree.data / [128, 128, 96]), axis=0, return_index=True)[1]
        points = tree.data[keep]
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for lo in range(0, len(ix), 96):
            m = ix[lo : lo + 96]
            age = t["age"][m]
            pose = t["pos"][m]
            report = t["reporters"][m]
            w = hypothesis(points, pose, age, report)
            old = hypothesis(points, pose, age + 8, t["pulse"][m][np.arange(len(m)), :, age + 8])
            wrong = hypothesis(points, pose, age, np.roll(report, 1, axis=1))
            flat = np.full_like(w, 1 / w.shape[1])
            for tag, mass in [("actual", w), ("old", old), ("wrong", wrong), ("flat", flat)]:
                a, b, c = features(scene, points, mass, t["now"][m], t["current"][m])
                for key, value in [(tag + "_start", a), (tag, b), (tag + "_change", c)]:
                    if key not in blocks:
                        blocks[key] = np.zeros((n, 5, value.shape[2]))
                    blocks[key][m] = value
        del mesh, scene, tri


def design(d, t, blocks):
    blocks["move"] = movement(t["now"], t["current"])
    blocks["reports"] = follow(d, t)
    blocks["short"] = movement(t["half"][np.arange(len(t["r"]))[:, None], t["team"]], t["current"])
    geometry(d, t, blocks)
    # Updated acoustic checks. Preserve squad totals in time and role controls.
    report = blocks["reports"]
    blocks["team"] = report[:, :, 8:]
    blocks["gun"] = report[:, :, [0, 1, 4, 5]]
    blocks["step"] = report[:, :, [2, 3, 6, 7]]
    blocks["wrongstep"] = np.roll(blocks["step"], 1, axis=1)
    blocks["wronggun"] = np.roll(blocks["gun"], 1, axis=1)

    def old(data):
        count = data.reshape(len(data), 5, 2, 4).sum(3)
        return np.concatenate([count / 4, count > 0], axis=2)

    blocks["oldgun"] = old(t["bits"])
    blocks["oldstep"] = old(t["pulse"][:, :, :8])

    # Friend-specific coordination in common inferred bearing space.
    def partner(score):
        peer = np.ones((5, 5)) - np.eye(5)

        def average(v):
            return (v @ peer) / 4

        focused = score[:, :, 6]
        me = blocks["actual"][:, :, 6]
        return np.stack(
            [
                average(focused),
                me * average(focused),
                average(score[:, :, 2]),
                me * average(score[:, :, 2]),
                average(score[:, :, 5]),
                me * average(score[:, :, 5]),
                average(score[:, :, 4]),
                average(focused * t["armed"]),
            ],
            axis=2,
        )

    blocks["paired"] = partner(blocks["actual"])
    blocks["before"] = partner(blocks["actual_start"])
    blocks["swapcover"] = partner(blocks["wrong"])
    blocks["peer"] = np.roll(blocks["actual"], 1, axis=1)
    blocks["peer_change"] = np.roll(blocks["actual_change"], 1, axis=1)
    blocks["turn"] = blocks["actual_change"][:, :, :3]
    blocks["walk"] = blocks["actual_change"][:, :, 3:8]
    blocks["squad"] = np.repeat(blocks["actual"].max(1, keepdims=True), 5, axis=1)
    cols = {}
    offset = 0
    for k, v in blocks.items():
        cols[k] = np.arange(offset, offset + v.shape[2])
        offset += v.shape[2]
    frozen = np.r_[cols["base"], cols["shared"], cols["actual_start"]]
    motion = np.r_[frozen, cols["move"], cols["short"]]
    joint = np.r_[motion, cols["actual"], cols["actual_change"]]
    forms = dict(
        frozen=frozen,
        motion=motion,
        joint=joint,
        update=np.r_[motion, cols["reports"]],
        complete=np.r_[joint, cols["reports"]],
        squad=np.r_[motion, cols["squad"]],
    )
    for name in ["wrong", "old", "flat", "peer"]:
        forms[name] = np.r_[motion, cols[name], cols[name + "_change"]]
    for name in ["turn", "walk", "actual"]:
        forms[name] = np.r_[motion, cols[name]]
    team = np.r_[joint, cols["team"]]
    forms.update(team=team, gun=np.r_[team, cols["gun"]], step=np.r_[team, cols["step"]])
    for k in ["wrongstep", "oldstep"]:
        forms[k] = np.r_[forms["gun"], cols[k]]
    for k in ["wronggun", "oldgun"]:
        forms[k] = np.r_[forms["step"], cols[k]]
    for k in ["paired", "before", "swapcover"]:
        forms[k] = np.r_[forms["complete"], cols[k]]
    t.update(
        progress=blocks["actual_change"][:, :, 0],
        closing=blocks["actual_change"][:, :, 4],
        view=blocks["actual"][:, :, 6],
        oldview=blocks["actual_start"][:, :, 6],
        initial=blocks["actual_start"][:, :, 2],
    )
    return np.concatenate(list(blocks.values()), 2).reshape(-1, offset) / 2, forms


def alerts(d, t, y, p, out):
    r = t["r"]
    for task, cuts in dict(
        contact=[0.10, 0.15, 0.20, 0.25],
        give=[0.06, 0.08, 0.10, 0.15],
        fire=[0.2, 0.25, 0.3, 0.4],
        initiative=[0.10, 0.15],
        hold=[0.04, 0.06],
    ).items():
        for model in ["frozen", "motion", "joint", "complete"]:
            prob = p[model][task]
            slot = prob.argmax(1)
            best = prob.max(1)
            for cut in [0.0, *cuts]:
                ix = earliest(t, best >= cut, best)
                if len(ix) < 15:
                    continue
                j = slot[ix]
                ok = y[task][ix, j]
                delay = dict(fire=t["fire"][ix, j], initiative=t["dealt"][ix, j]).get(task, t["first"][ix])
                assert ((delay[ok] > 0) & (delay[ok] <= 256)).all()
                out.append(
                    dict(
                        level="calls",
                        scope="first",
                        model=model,
                        task=task,
                        cut=cut,
                        n=len(ix),
                        events=ok.sum(),
                        rate=ok.mean(),
                        estimate=best[ix].mean(),
                        won=t["won"][ix].mean(),
                        rounds=len(np.unique(t["seq"])),
                        false=(~ok).sum(),
                        team=y[task][ix].any(1).sum(),
                        lead=np.median(delay[ok]) / 64 if ok.any() else np.nan,
                        second=(delay[ok] >= 64).sum(),
                        late=y["late"][ix, j].sum(),
                        give=y["give"][ix, j].sum(),
                        take=y["take"][ix, j].sum(),
                        hold=y["hold"][ix, j].sum(),
                        safe=y["safe"][ix, j].sum(),
                        dead=y["dead"][ix, j].sum(),
                        trade=y["trade"][ix, j].sum(),
                        **bootstrap(d, r[ix])(ok - best[ix]),
                    )
                )
                if task == "give" and cut == 0.08 and model == "complete":
                    for tag, mask in [
                        ("success", ok & y["hold"][ix, j] & (delay >= 64)),
                        ("reverse", y["take"][ix, j]),
                        ("miss", ~y["contact"][ix].any(1)),
                    ]:
                        choices = ix[mask]
                        if not len(choices):
                            continue
                        k = choices[best[choices].argmax()]
                        a = slot[k]
                        print(
                            tag,
                            "r",
                            r[k],
                            "tick",
                            t["tick"][k],
                            "slot",
                            t["team"][k, a],
                            "p",
                            best[k],
                            "motion",
                            p["motion"][task][k, a],
                            "joint",
                            p["joint"][task][k, a],
                            "reported",
                            t["reporters"][k, a],
                            "new",
                            t["freshstep"][k, a],
                            "closes",
                            t["closing"][k, a],
                            "turn",
                            t["progress"][k, a],
                            "first",
                            t["first"][k],
                            "deal",
                            t["dealt"][k, a],
                            "hurt",
                            t["hurt"][k, a],
                            "margin",
                            t["margin"][k],
                            "won",
                            t["won"][k],
                        )
    for scope, ix in dict(all=np.arange(len(r)), first=earliest(t, r >= 0, r * 0.0)).items():
        ci = bootstrap(d, r[ix])
        for task in ["give", "take", "contact", "hold", "fire"]:
            for model, ref in [
                ("joint", "motion"),
                ("complete", "joint"),
                ("complete", "gun"),
                ("complete", "wrongstep"),
                ("complete", "oldstep"),
            ]:
                a = p[model][task][ix].argmax(1)
                b = p[ref][task][ix].argmax(1)
                left = y[task][ix, a]
                right = y[task][ix, b]
                out.append(
                    dict(
                        level="pick",
                        scope=scope,
                        task=task,
                        model=model,
                        ref=ref,
                        n=len(ix),
                        events=left.sum(),
                        other=right.sum(),
                        team=y[task][ix].any(1).sum(),
                        rate=left.mean(),
                        **ci(left.astype(float) - right),
                    )
                )


def matching(d, t, y, p, out):
    # Same-side same-clock, only formerly quiet allies who could hear the
    # same pulse bin. Pair by OLD armed state, displacement and cue proximity.
    r = t["r"]
    available = t["reporters"] & t["armed"]
    a, b = np.triu_indices(5, 1)
    match = available[:, a] & available[:, b]
    distance = norm(t["now"][:, :, :2] - t["current"][:, :, :2])
    gap = abs(distance[:, a] - distance[:, b])
    risk = p["frozen"]["contact"]
    diff = abs(risk[:, a] - risk[:, b])
    cost = gap / 100 + diff / 0.03 + abs(t["initial"][:, a] - t["initial"][:, b])
    u = np.arange(len(r))
    for key, measure, minimum in [
        ("turn", t["progress"], 0.15),
        ("approach", t["closing"], 0.2),
        ("open", t["view"] - t["oldview"], 0.1),
        ("next", t["freshstep"].astype(float), 1),
    ]:
        eligible = match & (abs(measure[:, a] - measure[:, b]) >= minimum)
        for name, m in dict(all=eligible, matched=eligible & (gap <= 90) & (diff <= 0.05)).items():
            k = np.where(m, cost, np.inf).argmin(1)
            ix = np.flatnonzero(m.any(1))
            if len(ix) < 25:
                continue
            pos = measure[u, a[k]] > measure[u, b[k]]
            high = np.where(pos, a[k], b[k])[ix]
            low = np.where(pos, b[k], a[k])[ix]
            ci = bootstrap(d, r[ix])
            for task in ["give", "take", "contact", "hold", "fire", "dead"]:
                left = y[task][ix, high].astype(float)
                right = y[task][ix, low]
                expected = p["frozen"][task][ix, high] - p["frozen"][task][ix, low]
                out.append(
                    dict(
                        level="matched",
                        scope=name,
                        model=key,
                        task=task,
                        n=len(ix),
                        events=left.sum(),
                        other=right.sum(),
                        rate=left.mean(),
                        estimate=expected.mean(),
                        **ci(left - right - expected),
                    )
                )


def predict(d, t, x, forms, y):
    r = t["r"]
    lab = np.stack(list(y.values()), axis=2)
    forecasts = fit(d, r.repeat(5), x, lab.reshape(-1, len(y)), forms)
    p = {k: dict(zip(y, v.reshape(lab.shape).transpose(2, 0, 1), strict=True)) for k, v in forecasts.items()}
    # Team models pool exactly the same inputs and include all eligible rows.
    team = x.reshape(len(r), 5, -1)
    table = np.c_[team.mean(1), team.max(1)]
    ref = {key: np.r_[v, v + x.shape[1]] for key, v in forms.items()}
    tag = {k: v.any(1) for k, v in y.items()}
    tag.update(win=t["won"], advantage=(t["margin"] > 0).all(1), disadvantage=(t["margin"] < 0).all(1))
    teamforms = ["motion", "frozen", "joint", "complete", "update", "wrong", "turn", "walk", "paired", "step", "gun"]
    ref = {k: ref[k] for k in teamforms}
    group = fit(d, r, table, np.column_stack(list(tag.values())), ref)
    return p, tag, {k: dict(zip(tag, v.T, strict=True)) for k, v in group.items()}


def metrics(d, t, y, p, tag, q):
    r = t["r"]
    out = []
    pairs = [
        ("joint", "motion"),
        ("joint", "wrong"),
        ("joint", "old"),
        ("joint", "flat"),
        ("joint", "peer"),
        ("joint", "squad"),
        ("joint", "actual"),
        ("turn", "motion"),
        ("walk", "motion"),
        ("motion", "frozen"),
        ("complete", "joint"),
        ("complete", "update"),
        ("update", "motion"),
    ]
    pairs += [("complete", key) for key in ("team", "step", "gun", "wrongstep", "wronggun", "oldstep", "oldgun")]
    pairs += [("paired", key) for key in ("complete", "before", "swapcover")]
    for scope, m in dict(
        all=np.arange(len(r)),
        first=earliest(t, r >= 0, r * 0.0),
        fresh=np.flatnonzero(t["fresh"]),
        shared=np.flatnonzero(t["multi"]),
        no_more=np.flatnonzero(~t["again"]),
    ).items():
        ci = bootstrap(d, r[m])
        for level, truth, est in [("slot", y, p), ("team", tag, q)]:
            for task, v in truth.items():
                if scope != "all" and task not in ["give", "contact", "win"]:
                    continue
                error = {name: ((vals[task][m] - v[m]) ** 2).reshape(len(m), -1).sum(1) for name, vals in est.items()}
                for model, ref in pairs:
                    if model not in error or ref not in error:
                        continue
                    if (scope != "all" or task not in ["give", "take", "contact", "fire", "win", "hold", "dead"]) and (
                        model,
                        ref,
                    ) not in [("joint", "motion"), ("complete", "joint"), ("motion", "frozen")]:
                        continue
                    out.append(
                        dict(
                            level=level,
                            task=task,
                            scope=scope,
                            model=model,
                            ref=ref,
                            n=len(m),
                            events=v[m].sum(),
                            brier=error[model].mean(),
                            base=error[ref].mean(),
                            **ci(error[ref] - error[model]),
                        )
                    )
    return out


def direction(d, t, y, p, out):
    """Separate who enters from who initiates damage at fixed forecasts."""
    r = t["r"]
    give = y["give"].astype(float)
    sign = give - y["take"]
    for scope, ix in dict(all=np.arange(len(r)), first=earliest(t, r >= 0, r * 0.0)).items():
        ci = bootstrap(d, r[ix])
        c, j = np.where(y["contact"][ix])
        idx = ix[c]
        contact_ci = bootstrap(d, r[idx])
        errors = {}
        conditional = {}
        for name, v in p.items():
            expected = v["give"] - v["take"]
            errors[name] = ((expected[ix] - sign[ix]) ** 2).sum(1)
            # Smooth the ratio in rare regions, where both linear head
            # predictions may be zero. No evaluation outcomes determine it.
            proportion = (v["give"][idx, j] + 0.01) / (v["give"][idx, j] + v["take"][idx, j] + 0.02)
            conditional[name] = (proportion - give[idx, j]) ** 2
        for model, ref in [
            ("joint", "motion"),
            ("joint", "wrong"),
            ("complete", "joint"),
            ("complete", "wrongstep"),
            ("complete", "gun"),
            ("complete", "step"),
        ]:
            for level, a, interval in [("signed", errors, ci), ("given_contact", conditional, contact_ci)]:
                out.append(
                    dict(
                        level=level,
                        scope=scope,
                        task="direction",
                        model=model,
                        ref=ref,
                        n=len(a[model]),
                        events=give[ix].sum(),
                        brier=a[model].mean(),
                        base=a[ref].mean(),
                        **interval(a[ref] - a[model]),
                    )
                )


def run():
    d, t, b = sample()
    y = labels(d, t)
    x, forms = design(d, t, b)
    p, tag, q = predict(d, t, x, forms, y)
    out = metrics(d, t, y, p, tag, q)
    alerts(d, t, y, p, out)
    matching(d, t, y, p, out)
    direction(d, t, y, p, out)
    pd.DataFrame(out).to_csv(OUT / "zinniaview.csv", float_format="%.8f", index=False)


if __name__ == "__main__":
    run()
