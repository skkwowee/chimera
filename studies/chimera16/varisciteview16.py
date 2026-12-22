"""Variscite. Forecast the next friendly shooter after a gun kill.

Development only. At +64 ticks require one opposing gun kill at the
anchor, no intervening death, same roster, both sides and round active,
and at least two living friendly candidates. Either side can qualify.
Require consistent friendly tracks over the preceding second. No filter
on future action, survival or round length.

Clean names the next unique friendly gun discharger within five seconds
provided at least one second elapses before ANY gun shot or opposing gun
HP from the pause. Wait means no such early event, even when the round
ends before one second. Enemy shots after that second may precede the
friendly shot. Shot drops the lead rule. None includes ambiguous friendly
first shooters, absent events and unmet lead. Harm means Clean plus that
shooter deals opposing gun HP in the 64 ticks starting with discharge
including both endpoints before taking any opposing gun HP since pause.
Survive means Clean plus gun HP dealt during that window and no recorded
death by the shooter through its end or earlier round end. Neither target
requires a particular victim. Killshot is an opposing gun kill in that
window. Downstream outcomes and winner are never used as predictors.

Unakite friendly features over two successive half-seconds. Static cover,
smoke, flash, view angle and scope limit estimated screen. Assume friendly
status and reports shareable. Sapphire interpolated positions, 8-tick
bins, player_sound steps within 1100 units and weapon_fire gun discharges
within 2000. Exclude own emissions and suppress any channel with estimated
in-range friendly emission in that bin. No unseen identity or true enemy
location reaches the model. These approximations do not establish player
perception, attribution, communication or a causal benefit.

Primary comparison Actual vs Context for Clean at fixed team rate.
Context adds the locations of friendly report recipients relative to
each candidate, common report bins and facing to Full personal reports,
body and screens. Actual adds approximate angular zones inferred from
others' reports. Sample three distances and three bearings inside each
90-degree quadrant, compare static clearance from the candidate, motion
towards and aim at those samples. Test overlap with the candidate's own
anonymous report in that same bin. Never link by true emitter. Origin
omits overlap. Opposite flips other listeners' reports, Stale substitutes
previous reports, Swap rotates zone features within team. Wrong rotates
personal reports. Screen omits current reports. Count is nondirectional
and Compact also reduces pose dimensions. Shared means compatible zones.
Quiet excludes estimated friendly and reported gunfire for 32 ticks.
Fresh adds no current estimated sight and a recent step report.

Ridge event rate using pooled features, penalty 48, clipped to [0,1].
Clean multiplies Wait and the probability of a unique friendly shooter
given Wait. Direct fits one rate. Conditional actor shares are deviations
from uniform fitted on training positives only, penalty 45, floor .005
and normalize. Any_shooter fits shares on Shot. Models prefixed both_
change both rate and shares, otherwise Context supplies rates. Zones
uses Actual allocation and pooled zones. Chain multiplies Clean by the
candidate conversion rate conditional on shooting (ridge 70).
Exploratory Logit replaces Compact event and role ridge with direct
logistic and within-team softmax fits, five Newton steps and penalty 10.
Logit_stages uses conditional rates, Logit_zones adds Context and zones
to Compact allocation only. Combined uses both. All candidates scored.

Summed Brier includes none. Strict excludes both teams, event and map.
Teams allows map, Maps excludes map alone. Series bootstrap holding
predictions fixed, no multiplicity correction. Gains are reductions vs
ref. For First, gains are observed minus predicted for earliest alert per
round and side. Lead and global_lead are median seconds among correct
calls until named discharge and first discharge respectively. Win_after
compares actual wins among correct calls with a frozen Full team forecast,
by later first damage or hit and survival. Post hoc, no causal estimates.
Ticks at 64 Hz. Printed slots are one-based with zero missing, 999 absent.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load, norm
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap
from salalbank16 import geometry
from sapphireview16 import signals
from sight16 import TriangleMesh, clear, rtcore_scene
from unakiteview16 import design
from zephyrview16 import eye, gaze


def dataset():
    d = development()[0]
    old, raw = load()
    pieces = []
    for k in range(4):
        with np.load(OUT / f"dahliagrid-{k}-local.npz") as f, np.load(OUT / f"camelliacue-{k}-local.npz") as u:
            np.testing.assert_array_equal(f["ix"], u["ix"])
            pieces.append((f["ix"], f["x"][:, 3:12], u["remaining"]))
    order = np.concatenate([x[0] for x in pieces]).argsort()[old["idx"]]
    bank = np.concatenate([x[1] for x in pieces])[order]
    remaining = np.concatenate([x[2] for x in pieces])[order]
    np.testing.assert_array_equal(bank[:, 0], old["x"][:, 1])
    live = old["live"]
    n = np.maximum(live[:, :5].sum(1), live[:, 5:].sum(1))
    deaths = raw[raw[:, 5] == 1]
    l, r = np.searchsorted(deaths[:, 0], [old["r"], old["r"] + 1])
    unique = np.array(
        [
            ((deaths[u:v, 1] >= q) & (deaths[u:v, 1] <= q + 64)).sum() == 1
            for u, v, q in zip(l, r, old["tick"], strict=True)
        ]
    )
    keep = unique & (n >= 2) & (remaining > 64) & (live == (bank[:, -1, :, 5] > 0)).all(1)
    t = {k: old[k][keep] for k in ("r", "tick", "seconds", "i", "j", "live")}
    bank = bank[keep]
    t.update(tick=t["tick"] + 64, seconds=t["seconds"] + 1, age=np.full(keep.sum(), 64))
    print("pauses", keep.sum(), flush=True)
    frames = geometry(d, bank[:, [4, 8]], t["r"], t["seconds"][:, None] + np.array([-0.5, 0]))
    signals(t, raw, bank)
    prior = dict(r=t["r"], tick=t["tick"] - 32, age=t["age"] - 32)
    signals(prior, raw, np.concatenate([bank[:, :4], bank[:, :5]], axis=1))
    # Only ages 0..31 in prior are used. Positions for these come from bank[:,0:5].
    t["earlier"] = prior["notes"][:, :, :, :4]
    np.testing.assert_array_equal(t["earlier"].any(-1), t["notes"][:, :, :, 4:].any(-1))

    a, i = np.where(t["live"])
    p = 2 * a + i // 5
    history = bank[a, :, i]
    bad = (
        (history[:, :, 5] <= 0).any(1)
        | (norm(history[:, :, :3]) < 1).any(1)
        | (norm(np.diff(history[:, :, :3], axis=1)).max(1) > 100)
    )
    ok = (np.bincount(p, bad) == 0) & (np.bincount(p) >= 2)
    pick = ok[p]
    print("bad friendly tracks", bad.sum())
    h, group = np.unique(p[pick], return_inverse=True)
    side = h % 2
    pos = h // 2
    slots = i[pick]
    y = dict(
        r=t["r"][pos],
        tick=t["tick"][pos],
        side=side,
        size=np.bincount(group),
        slots=slots,
        group=group,
        pos=pos,
        kill=t["i"][pos],
        win=d.win.to_numpy(bool)[t["r"][pos]] == (side == 0),
        wait=~t["early_action"][pos],
    )
    y["enemy_size"] = t["live"][pos].sum(1) - y["size"]
    y["early"] = t["next_shot"][pos]
    labels(y, t, raw)
    return d, t, bank, frames, y


def labels(y, t, events):
    l, r = np.searchsorted(events[:, 0], [y["r"], y["r"] + 1])
    n = len(l)
    shot, taken, given, kill, fall = np.full((5, n), 999)
    first = np.full(n, -1)
    tie, foe, ret, lead = np.zeros((4, n), bool)
    for b, (a, d) in enumerate(zip(l, r, strict=True)):
        _, tick, i, j, gun, kind, dmg = events[a:d].T
        dt = tick - y["tick"][b]
        weapon = (gun == 1) & (kind == 2) & (i >= 0)
        window = (dt > 0) & (dt <= 320)
        side = y["side"][b]
        own = window & weapon & (i // 5 == side)
        if not own.any():
            continue
        shot[b] = dt[own].min()
        unique = np.unique(i[own & (dt == shot[b])])
        if len(unique) != 1:
            tie[b] = True
            continue
        u = unique[0]
        first[b] = u
        assert t["live"][y["pos"][b], u]
        foe[b] = (weapon & (i // 5 != side) & (dt > 0) & (dt < shot[b])).any()
        opposed = (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hp = opposed & (kind == 0) & (dmg > 0)
        after = (dt >= shot[b]) & (dt <= shot[b] + 64)
        given[b] = dt[hp & after & (i == u)].min(initial=999)
        taken[b] = dt[hp & (dt > 0) & (dt <= shot[b] + 64) & (j == u)].min(initial=999)
        kill[b] = dt[opposed & (kind == 1) & after & (i == u)].min(initial=999)
        fall[b] = dt[(kind == 1) & (dt > 0) & (dt <= shot[b] + 64) & (j == u)].min(initial=999)
        ret[b] = given[b] < taken[b]
        lead[b] = given[b] < 999 and fall[b] == 999
    clean = (first >= 0) & y["wait"]
    assert np.all(shot[clean] >= 64)
    y.update(
        actor=first,
        tie=tie,
        shoot=shot,
        clean=clean,
        respond=foe,
        hit=given,
        hurt=taken,
        killshot=kill,
        death=fall,
        hit_first=ret,
        hit_survived=lead,
    )
    print(
        "teams, waited, shot, clean, ties, hit first",
        n,
        y["wait"].sum(),
        (first >= 0).sum(),
        clean.sum(),
        tie.sum(),
        (ret & clean).sum(),
        flush=True,
    )


def zones(d, t, bank, y):
    # At no point do we join reports by emitter or use their true positions.
    g, slots, sz = y["group"], y["slots"], y["size"]
    start = sz.cumsum() - sz
    pos = y["pos"][g]
    per = bank[pos, 8, slots]
    prev = bank[pos, 4, slots]
    heads = eye(per)
    u = gaze(per)
    motion = (per[:, :3] - prev[:, :3]) / 115
    maps = d["map"].to_numpy()[y["r"]][g]
    variants = ["actual", "opposite", "stale"]
    summary = {k: np.zeros((len(g), 2, 10)) for k in variants}
    context = np.zeros((len(g), 2, 6))
    for name in np.unique(maps):
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        selected = np.flatnonzero(maps == name)
        for key in variants:
            old = key == "stale"
            notes = t["earlier"] if old else t["notes"][:, :, :, :4]
            row, c, b, k = np.where(notes[pos[selected], slots[selected]])
            listener = selected[row]
            # Project another listener's report onto this teammate.
            report, offset = np.where(np.arange(5) < sz[g[listener], None])
            person = start[g[listener[report]]] + offset
            mask = person != listener[report]
            person, report = person[mask], report[mask]
            listener, c, b, k = listener[report], c[report], b[report], k[report]
            assert np.all(g[listener] == g[person])
            cols = slots[listener]
            a = pos[listener]
            tick = 4 if old else 8
            x = (bank[a, tick - b, cols, :3] + bank[a, tick - b - 1, cols, :3]) / 2
            x[:, 2] += 55
            angle = np.deg2rad(bank[a, tick, cols, 3] + k * 90 + (180 if key == "opposite" else 0))
            radii = np.where(c == 0, 1100, 2000)
            rel = heads[person] - x
            dist = norm(rel)
            also = notes[a, slots[person], c, b]
            matched = also.any(1)
            if key == "actual":
                z = np.exp(-dist / 650)
                face = -(rel * u[person]).sum(1) / np.maximum(dist, 1)
                flags = np.c_[np.ones(len(z)), z, z * face, z * (b < 2), matched, z * matched]
                np.maximum.at(context, (person, c), flags)
            # Grid of plausible horizontal locations at approximate ear height.
            arc = angle[:, None] + np.deg2rad(np.tile([-30, 0, 30], 3))
            length = radii[:, None] * np.repeat([0.30, 0.62, 0.94], 3)
            point = np.broadcast_to(x[:, None, :], (len(x), 9, 3)).copy()
            point[:, :, 0] += length * np.cos(arc)
            point[:, :, 1] += length * np.sin(arc)
            delta = point - heads[person, None]
            reach = norm(delta)
            ray = delta / np.maximum(reach[:, :, None], 1)
            approach = (ray * motion[person, None]).sum(-1).clip(-1, 1)
            aim = np.exp(6 * ((ray * u[person, None]).sum(-1) - 1))
            close = np.exp(-reach / 600)
            line = clear(scene, heads[person].repeat(9, axis=0), point.reshape(-1, 3)).reshape(-1, 9)
            # Check coarse compatibility with the recipient's own reports.
            bearing = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0])) - bank[a, tick, slots[person], 3, None]
            sector = ((bearing + 45) % 360 // 90).astype(int)
            joint = np.take_along_axis(also, sector, axis=1) & (reach <= radii[:, None])
            z = np.stack(
                [
                    close,
                    close * line,
                    close * aim,
                    close * line * aim,
                    close * approach,
                    joint,
                    close * joint,
                    close * joint * line,
                    close * joint * aim,
                    close * joint * approach,
                ],
                axis=-1,
            )
            np.maximum.at(summary[key], (person, c), z.mean(1))
        del mesh, scene, tri
    return context.reshape(len(g), -1), summary


def features(d, t, bank, frames, y):
    rates, actors = design(t, bank, frames, y)
    context, summary = zones(d, t, bank, y)
    g, size = y["group"], y["size"]
    start = size.cumsum() - size
    peer = start[g] + (np.arange(len(g)) - start[g] + 1) % size[g]

    def mean(x):
        return np.add.reduceat(x, start, axis=0) / size[:, None]

    def center(x):
        return x - mean(x)[g]

    def pool(x):
        return np.c_[mean(x), np.maximum.reduceat(x, start, axis=0)]

    def flatten(z):
        return z.reshape(len(g), -1)

    extra = np.c_[y["enemy_size"] / 5, y["size"] > y["enemy_size"]]
    current = summary["actual"]
    y["shared"] = np.maximum.reduceat(current[:, :, 5].max(1), start) > 0
    y["zone"] = current[:, :, 7].max(1)
    extra_pool = {key: np.c_[rates[key], extra] for key in ("screen", "full", "count", "compact")}
    extra_pool["context"] = np.c_[extra_pool["full"], pool(context)]
    extra_pool["zones"] = np.c_[extra_pool["context"], pool(flatten(current))]
    a = {key: actors[key] for key in ("screen", "full", "count", "wrong", "compact")}
    base = np.c_[a["full"], center(context)]
    a["context"] = base
    a["origin"] = np.c_[base, center(flatten(current[:, :, :5]))]
    a["steps"] = np.c_[base, center(current[:, 0])]
    a["guns"] = np.c_[base, center(current[:, 1])]
    for key, z in summary.items():
        a[key] = np.c_[base, center(flatten(z))]
    a["swap"] = np.c_[base, center(flatten(current)[peer])]
    a["angles"] = np.c_[a["compact"], center(context), center(flatten(current))]
    return extra_pool, a


def ridge(x, y, fit, group, folds, penalty, intercept=False):
    # Sum exact sufficient statistics per demo, not predictions.
    count = max(group) + 1
    reg = np.eye(x.shape[1]) * penalty
    if intercept:
        reg[0, 0] = 0
    idx = np.flatnonzero(fit)
    order = idx[np.argsort(group[idx], kind="stable")]
    blocks = np.split(order, np.searchsorted(group[order], np.arange(1, count)))
    xx = np.stack([x[q].T @ x[q] for q in blocks])
    xy = np.stack([x[q].T @ y[q] for q in blocks])
    result = {}
    for key, lst in folds.items():
        values = np.zeros((len(group), y.shape[1]))
        for tr, te in lst:
            w = np.linalg.solve(xx[tr].sum(0) + reg, xy[tr].sum(0))
            mask = te[group]
            values[mask] = x[mask] @ w
        result[key] = values
    return result


def forecast(d, y, rates, actors):
    r, g, i = y["r"], y["group"], y["slots"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, index, b = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[index]]
    folds = dict(
        strict=list(partners(d, r[index], 0, "both", True)),
        teams=list(partners(d, r[index], 0, "both", False)),
        maps=[(arena != m, arena == m) for m in np.unique(arena)],
    )
    for lst in folds.values():
        np.testing.assert_array_equal(sum(te.astype(int) for _, te in lst), np.ones(len(index)))
    clean = y["clean"]
    shot = y["actor"] >= 0
    target = np.c_[y["wait"], clean, shot, clean & y["hit_first"], clean & y["hit_survived"], y["win"]].astype(float)
    hz = {k: {} for k in folds}
    roles = {k: {} for k in folds}
    conversion = {k: {} for k in folds}
    for name, x in rates.items():
        freq = ridge(x, target, r >= 0, b, folds, 48, True)
        delayed = ridge(x, target[:, 1:2], y["wait"], b, folds, 48, True)
        for split in folds:
            hz[split][name] = np.c_[freq[split], delayed[split]].clip(0, 1)
    baseline = 1 / y["size"][g]
    hit = i == y["actor"][g]
    for name, x in actors.items():
        outcome = (hit - baseline)[:, None]
        for task, mask in [
            ("clean", clean),
            ("shot", shot),
            ("harm", clean & y["hit_first"]),
            ("survive", clean & y["hit_survived"]),
        ]:
            if task != "clean" and name not in ("actual", "context", "full", "screen"):
                continue
            fit = ridge(x, outcome, mask[g], b[g], folds, 45)
            for split, estimate in fit.items():
                z = (baseline + estimate[:, 0]).clip(0.005, 1)
                matrix = np.zeros((len(r), 5))
                matrix[g, i % 5] = z / np.bincount(g, z)[g]
                np.testing.assert_allclose(matrix.sum(1), 1)
                roles[split][name, task] = matrix
        if name in ("actual", "full", "context", "screen"):
            # On training positives only, fit whether the projected first
            # shooter succeeds. At test apply to every possible shooter.
            z = np.c_[rates["compact"][g], x]
            target2 = np.c_[y["hit_first"], y["hit_survived"]].astype(float)[g]
            fit = ridge(z, target2, (clean[g] & hit), b[g], folds, 70, True)
            for split, estimate in fit.items():
                p = np.zeros((len(r), 5, 2))
                p[g, i % 5] = estimate.clip(0, 1)
                conversion[split][name] = p
    return hz, roles, conversion, odds(y, b, folds, rates, actors)


def logistic(z, fit, label, test):
    # Binary event probability, no centering. Direct and two-stage fits.
    x = z[fit]
    reg = np.eye(x.shape[1]) * 10
    reg[0, 0] = 0
    w = np.zeros(x.shape[1])
    for _ in range(5):
        p = 1 / (1 + np.exp(-(x @ w).clip(-20, 20)))
        gradient = x.T @ (p - label[fit]) + reg @ w
        h = x.T @ (x * (p * (1 - p))[:, None]) + reg
        w -= np.linalg.solve(h, gradient)
    return 1 / (1 + np.exp(-(z[test] @ w).clip(-20, 20)))


def softmax(x, b, chosen, mask):
    # Multinomial likelihood over the living teammates in each training
    # event. All candidate rows per event are contiguous.
    a = x[mask]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(b[mask]))]
    counts = np.diff(np.r_[start, len(a)])
    reg = np.eye(x.shape[1]) * 10
    w = np.zeros(x.shape[1])
    observed = a[chosen[mask]].sum(0)
    for _ in range(5):
        val = np.exp((a @ w).clip(-20, 20))
        mass = val / np.repeat(np.add.reduceat(val, start), counts)
        weighted = a * mass[:, None]
        mu = np.add.reduceat(weighted, start, axis=0)
        grad = mu.sum(0) - observed + reg @ w
        h = a.T @ weighted - mu.T @ mu + reg
        w -= np.linalg.solve(h, grad)
    return w


def odds(y, b, folds, rates, actors):
    # Parsimonious hazard and allocation sensitivity, same training splits.
    g = y["group"]
    i = y["slots"]
    hit = i == y["actor"][g]
    x = rates["compact"]
    out = {}
    for key, lst in folds.items():
        freq = np.zeros((len(b), 3))
        shares = {k: np.zeros(len(i)) for k in ["compact", "angles"]}
        for train, test in lst:
            tr, te = train[b], test[b]
            freq[te, 0] = logistic(x, tr, y["clean"], te)
            freq[te, 1] = logistic(x, tr, y["wait"], te)
            freq[te, 2] = logistic(x, tr & y["wait"], y["clean"], te)
            for k in shares:
                a = actors[k]
                w = softmax(a, g, hit, (tr & y["clean"])[g])
                shares[k][te[g]] = a[te[g]] @ w
        p = {}
        for k, z in shares.items():
            raw = np.exp(z.clip(-20, 20))
            mat = np.zeros((len(b), 5))
            mat[g, i % 5] = raw / np.bincount(g, raw)[g]
            p[k] = mat
        out[key] = freq, p
    return out


def evaluate(d, y, split, hz, actor, convert, alternate, rows):
    r = y["r"]
    all_rows = r >= 0
    masks = {"all": all_rows}
    if split == "strict":
        masks.update(
            shared=y["shared"],
            quiet=y["quiet"],
            unseen=y["unseen"] & y["quiet"],
            sideT=y["side"] == 0,
            sideCT=y["side"] == 1,
            choice=y["size"] >= 3,
            even=y["enemy_size"] == y["size"],
            fresh=y["quiet"] & y["unseen"] & y["recent"],
        )
    stats = {k: bootstrap(d, r[mask]) for k, mask in masks.items()}
    for name, truth, col in [("wait", y["wait"], 0), ("clean", y["clean"], 1), ("win", y["win"], 5)]:
        for key, v in hz.items():
            ref = dict(full="screen", count="screen", compact="full", context="full", zones="context").get(
                key, "screen"
            )
            loss = (v[:, col] - truth) ** 2
            rows.append(
                dict(
                    split=split,
                    test="rate",
                    task=name,
                    scope="all",
                    model=key,
                    ref=ref,
                    n=len(r),
                    obs=truth.mean(),
                    pred=v[:, col].mean(),
                    loss=loss.mean(),
                    **stats["all"]((hz[ref][:, col] - truth) ** 2 - loss),
                )
            )
    for name, truth, col in [
        ("clean", y["clean"], 1),
        ("shot", y["actor"] >= 0, 2),
        ("harm", y["clean"] & y["hit_first"], 3),
        ("survive", y["clean"] & y["hit_survived"], 4),
    ]:
        target = np.eye(6)[np.where(truth, y["actor"] % 5, 5)]

        def rate(key, task=name, index=col):
            z = hz[key]
            return z[:, 0] * z[:, 6] if task == "clean" else z[:, index]

        estimates = {k: rate("context")[:, None] * p for (k, task), p in actor.items() if task == name}
        for k in ["screen", "full", "zones"]:
            estimates["both_" + k] = rate(k)[:, None] * actor[("actual" if k == "zones" else k), name]
        if name == "clean":
            freq, shares = alternate
            estimates["logit"] = freq[:, 0, None] * shares["compact"]
            estimates["logit_stages"] = (freq[:, 1] * freq[:, 2])[:, None] * shares["compact"]
            estimates["combined"] = (freq[:, 1] * freq[:, 2])[:, None] * shares["angles"]
            estimates["logit_zones"] = freq[:, 0, None] * shares["angles"]
            estimates["logit_share"] = rate("compact")[:, None] * shares["compact"]
            estimates.update(
                both_compact=rate("compact")[:, None] * actor["compact", name],
                direct=hz["context"][:, 1, None] * actor["actual", name],
                any_shooter=rate("context")[:, None] * actor["actual", "shot"],
            )
        if col in (3, 4):
            for k, p in convert.items():
                estimates["chain_" + k] = (
                    (hz["context"][:, 0] * hz["context"][:, 6])[:, None] * actor[k, "clean"] * p[:, :, col - 3]
                )
        losses = {}
        for key, p in estimates.items():
            assert (p >= 0).all() and p.sum(1).max() < 1.000001
            losses[key] = ((target[:, :5] - p) ** 2).sum(1) + (truth - p.sum(1)) ** 2
        for scope, mask in masks.items():
            if scope != "all" and name != "clean":
                continue
            for key, p in estimates.items():
                if scope != "all" and key not in ("actual", "context", "both_zones", "full"):
                    continue
                ref = dict(
                    combined="logit_stages",
                    logit="both_compact",
                    logit_stages="logit",
                    logit_zones="logit",
                    logit_share="both_compact",
                    full="screen",
                    screen="screen",
                    context="full",
                    both_full="both_screen",
                    both_screen="both_screen",
                    both_zones="context",
                    both_compact="both_full",
                    chain_actual="actual",
                    chain_context="context",
                    chain_full="full",
                    chain_screen="screen",
                ).get(key, "context")
                if key == "screen":
                    ref = "context"
                hit = truth & ((p.argmax(1) + 5 * y["side"]) == y["actor"])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        test="allocation",
                        task=name,
                        model=key,
                        ref=ref,
                        n=mask.sum(),
                        count=truth[mask].sum(),
                        hits=hit[mask].sum(),
                        pred=p[mask].max(1).mean(),
                        obs=hit[mask].mean(),
                        loss=losses[key][mask].mean(),
                        **stats[scope]((losses[ref] - losses[key])[mask]),
                    )
                )
            if name == "clean":
                for ref in ["opposite", "stale", "swap", "origin", "full", "any_shooter", "direct"]:
                    if scope != "all" and ref not in ("opposite", "swap"):
                        continue
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            test="delta",
                            task=name,
                            model="actual",
                            ref=ref,
                            n=mask.sum(),
                            **stats[scope]((losses[ref] - losses["actual"])[mask]),
                        )
                    )
        if name == "clean":
            for baseline in ("both_compact", "both_full", "actual", "direct", "logit_zones"):
                rows.append(
                    dict(
                        split=split,
                        scope="all",
                        test="delta",
                        task=name,
                        model="combined",
                        ref=baseline,
                        n=len(r),
                        **stats["all"](losses[baseline] - losses["combined"]),
                    )
                )
        for model in [
            "actual",
            "context",
            "both_zones",
            "chain_actual",
            "both_full",
            "any_shooter",
            "logit",
            "logit_zones",
            "logit_stages",
            "combined",
        ]:
            if model not in estimates:
                continue
            if name != "clean" and split != "strict":
                continue
            p = estimates[model]
            value = p.max(1)
            pred = p.argmax(1) + 5 * y["side"]
            match = pred == y["actor"]
            correct = match & truth
            key = 2 * r + y["side"]
            for cut in [0.1, 0.15, 0.2, 0.25] if name == "clean" else ([0.35, 0.5] if name == "shot" else [0.08, 0.12]):
                ids = first(key, y["tick"], value, value >= cut)
                if len(ids) < 15:
                    continue
                hit = ids[correct[ids]]
                rows.append(
                    dict(
                        split=split,
                        test="first",
                        scope="all",
                        task=name,
                        model=model,
                        cut=cut,
                        n=len(ids),
                        possible=len(np.unique(key)),
                        available=len(np.unique(key[truth])),
                        hits=len(hit),
                        false=len(ids) - len(hit),
                        early=(~y["wait"][ids]).sum(),
                        pred=value[ids].mean(),
                        obs=correct[ids].mean(),
                        lead=np.median(y["shoot"][hit]) / 64 if len(hit) else None,
                        global_lead=np.median(y["early"][hit]) / 64 if len(hit) else None,
                        respond=y["respond"][hit].sum(),
                        outgoing=(y["hit"][hit] < 999).sum(),
                        dealt_first=y["hit_first"][hit].sum(),
                        lethal=(y["killshot"][hit] < 999).sum(),
                        alive_hit=y["hit_survived"][hit].sum(),
                        won=y["win"][hit].sum(),
                        **bootstrap(d, r[ids])(correct[ids] - value[ids]),
                    )
                )
                if split == "strict" and name == "clean" and model in ("actual", "logit_zones") and cut == 0.15:
                    for label, which in [("first", y["hit_first"]), ("survived", y["hit_survived"])]:
                        for group in (True, False):
                            selected = hit[which[hit] == group]
                            rows.append(
                                dict(
                                    split=split,
                                    test="win_after",
                                    scope=label + "_" + str(group),
                                    task=name,
                                    model=model,
                                    cut=cut,
                                    n=len(selected),
                                    won=y["win"][selected].sum(),
                                    obs=y["win"][selected].mean(),
                                    pred=hz["full"][selected, 5].mean(),
                                    **bootstrap(d, r[selected])(y["win"][selected] - hz["full"][selected, 5]),
                                )
                            )
                if split == "strict" and model in ("actual", "combined") and name == "clean" and cut == 0.15:
                    old = estimates["context"].argmax(1) + 5 * y["side"]
                    changed = old != pred
                    for subset in [
                        hit[changed[hit]],
                        ids[(~correct[ids]) & changed[ids]],
                        hit[y["hit_survived"][hit] & y["win"][hit]],
                    ]:
                        for j in subset[np.argsort(-value[subset])[:2]]:
                            m = d.iloc[r[j]]
                            print(
                                "example",
                                model,
                                r[j],
                                m["map"],
                                m["round"],
                                y["tick"][j],
                                old[j] + 1,
                                pred[j] + 1,
                                value[j],
                                "step gun sight fire",
                                y["signals"][j, pred[j]],
                                "truth",
                                y["actor"][j] + 1,
                                y["early"][j],
                                y["shoot"][j],
                                "dealt took kill died win",
                                y["hit"][j],
                                y["hurt"][j],
                                y["killshot"][j],
                                y["death"][j],
                                y["win"][j],
                            )


if __name__ == "__main__":
    d, t, bank, frames, y = dataset()
    m, v = features(d, t, bank, frames, y)
    print("shared", y["shared"].sum(), y["zone"].max(), flush=True)
    forecasts = forecast(d, y, m, v)
    rows = []
    for split in ("strict", "teams", "maps"):
        evaluate(d, y, split, *(p[split] for p in forecasts), rows)
    pd.DataFrame(rows).to_csv(OUT / "varisciteview.csv", index=False, float_format="%.8f")
