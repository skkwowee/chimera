"""Hematite. Can a hurt player reach a corner before another bullet?

Strict development spectator experiment. Exact opposing poses and
static geometry are available here. Never a player-facing forecast.
From Feldspar's fresh, unambiguous preplant gun injuries require a
live teammate and both principals still alive with no new deaths.
At -1, impact and decision the shooter must have at least one open wall ray
to the victim, as must the shooter frozen at -1. No future selection.

Primary fixed before scoring. At +16 ticks, forecast a new break in
the line within one second, confirmed by TWO adjacent sampled poses
before ANY further opposing gun HP or victim death, versus all other
outcomes. Both players must live and the target must be hidden against
both the actual shooter and the shooter frozen at -1 on each sample.
Test strict held Brier of vector vs pocket. Pocket includes movement,
firing, damage sequence, resources, aim, friendly support, previous
line exposure and nearby potential shelter in any direction. Vector
adds whether the shelter is along the victim's most recent path. Each
time fits identical rows across models, including all deaths after
decision and early round endings. Secondary labels include retaining
the clean break without injury or death for two seconds, any death over
two seconds, a teammate beating the next HP or victim death by damaging
the shooter, and victim-side win. These outcomes need not be exclusive.

Cast a fan of waist-clear offsets at 24, 56 and 96 units from the
victim at fixed world headings. Shelter requires loss of all four
head, chest and shoulder rays to both shooter poses. Hold elevation and
posture constant. A point path ignores floors, body width, movement
physics, flash and smoke. It estimates geometric options only. Also
model whether others can hold a sightline to the shooter. Back reverses
recent motion. Side rotates it. Prior uses older victim motion. Wrong
uses the nearest ally's heading. These are separate refits. Union
combines both signs. Lagged freezes the full vector model at impact
on identical decision rows and uses the same later labels.

Exploratory probes after the quarter-second result. Micro adds
both halves of the 16-tick displacement, comparing the latest eight
ticks vs the previous eight, plus current turning and deceleration.
Refine adds angular alignment to the same shelter fan from this
latest movement, including reduced distances of 8 and 16 units.
Shift uses the prior eight ticks. Rewind reflects current movement.
Sideways rotates it. Tiny summarizes the identical short paths with
no heading. A clean break without another injury through the second
sample may still be followed by a rapid death.

A separate helper audit asks if that ally-first event occurs
with subsequent victim survival through two seconds (help_live).
Spacing adds friendly spacing, current line, motion and discharge,
including previous friendly HP to shooter. Aim adds current helper
alignment with that opponent. Swapped cycles friendly orientations
through living helpers. Frozen uses their previous facing. Held
means a maximum body-ray fraction times exp(-angular error/8)
of at least .3, unheld at most .02.

Audit the first live 24-unit crossing after decision within one second
including non-movers as misses. Moving means at least 12 units over
the last 16 ticks. Aligned means a shelter heading within 22.5 degrees
of movement at 24 or 56 units, opposed reverses it. Outcomes and
predicted rates within these groups are descriptive. A victim death
or another hit can preclude reaching a corner. An exposed player may
choose to hold for good reasons. Comparisons do not identify the causal
value of retreat or saving a teammate. Whole-series resampling holds
predictions fixed. Calls keep the first threshold crossing per round
at each landmark with median seconds to confirmation over true calls.
Offsets in examples are from impact, 64 ticks/s and 999 absent.
"""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
from epidotecue16 import angle, dist, norm
from feldsparcue16 import body, build, dataset
from garnetcue16 import annotate, markers, stats
from history16 import OUT
from peonycue16 import slot
from refugeline16 import eye, rays
from sight16 import TriangleMesh, clear, rtcore_scene
from varisciteview16 import ridge

HEADS = np.arange(16) * 22.5
RADII = np.array([24, 56, 96, 8, 16])
UV = np.stack([np.cos(np.deg2rad(HEADS)), np.sin(np.deg2rad(HEADS)), np.zeros(16)], axis=-1).astype("f")


def keys(z, names):
    return pd.MultiIndex.from_arrays([z[k] for k in names])


def prepare(data, t, lines, x):
    idx = keys(data[1], ("r", "tick", "i", "j")).get_indexer(keys(t, ("r", "tick", "k", "v")))
    assert idx.min() >= 0
    pre = lines["off"].searchsorted(-1)
    now = lines["off"].searchsorted(t["age"])
    t["idx"] = idx
    t["shooter"] = x[idx, now, t["k"]]
    t["initial"] = x[idx, pre, t["k"]]
    t["older"] = x[idx, lines["off"].searchsorted(t["age"] - 16), t["k"]]
    t["b"] = x[idx, now, t["v"]]
    h = lines["off"].searchsorted(t["age"] - 8)
    assert lines["off"][h] == t["age"] - 8
    t["mid"] = x[idx, h, t["v"]]
    assert (t["mid"][:, 5] > 0).all()
    t["history"] = np.column_stack([lines[k][idx, : now + 1] for k in ("forward", "body", "gun", "back")]) / 4
    t["use"] = (
        lines["valid"][idx, pre]
        & lines["valid"][idx, now]
        & (lines["forward"][idx, pre] > 0)
        & (lines["body"][idx, now] > 0)
        & (lines["forward"][idx, now] > 0)
    )
    at = lines["off"].searchsorted(0)
    t["use"] &= lines["valid"][idx, at] & (lines["forward"][idx, at] > 0) & (lines["body"][idx, at] > 0)
    t["exposure"] = lines["forward"][idx, now]
    np.testing.assert_allclose(t["injured"][t["use"], -1], t["b"][t["use"]])
    cutoff = np.minimum(t["again"], t["fatal"])
    clean = t["vanish"] < cutoff
    t["targets"] = dict(
        break_first=clean,
        lasting=clean & t["outcomes"]["quiet"],
        death=t["outcomes"]["death"],
        help=t["outcomes"]["aid"],
        help_live=t["outcomes"]["aid"] & (t["fatal"] == 999),
        win=t["win"],
    )
    future = np.flatnonzero((lines["off"] > t["age"]) & (lines["off"] <= t["age"] + 64))
    traj = lines["victim"][idx][:, future]
    dx = traj[:, :, :2] - t["b"][:, None, :2]
    step = np.where((norm(dx) >= 24) & (traj[:, :, 2] > 0), lines["off"][future], 999).min(1)
    valid = step < 999
    point = (step[:, None] == lines["off"][future]).argmax(1)
    yaw = angle(dx[np.arange(len(idx)), point])
    t.update(cross=step, cross_yaw=yaw, crossed=valid)


@cache
def mesh_for(arena):
    tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{arena}.tri", dtype="<f4").reshape(-1, 3, 3)
    scene = rtcore_scene.EmbreeScene()
    return scene, TriangleMesh(scene, tri), tri


def fan(t):
    v = t["b"]
    a = t["shooter"]
    old = t["initial"]
    g = t["g"]
    ally = t["track"][:, -1]
    maps = t["frame"]["map"].to_numpy()
    n = len(v)
    path = np.zeros((n, len(RADII), 16), bool)
    loss = np.zeros_like(path)
    fraction = np.zeros_like(path, dtype="f")
    link = np.zeros(len(g))
    for arena in np.unique(maps):
        scene, mesh, tri = mesh_for(arena)
        idx = np.where((maps == arena) & t["use"])[0]
        who = np.where((maps[g] == arena) & t["use"][g])[0]
        link[who] = rays(scene, ally[who], a[g[who]]) / 4
        row = np.repeat(idx, len(HEADS))
        off = np.tile(UV, (len(idx), 1))
        waist = v[row, :3].copy()
        waist[:, 2] += 32
        for j, r in enumerate(RADII):
            drift = r * off
            free = clear(scene, waist, waist + drift)
            q = row[free]
            target = v[q].copy()
            target[:, :3] += drift[free]
            shots = np.maximum(rays(scene, a[q], target), rays(scene, old[q], target))
            visible = np.full(len(row), 4)
            visible[free] = shots
            path[idx, j] = free.reshape(-1, 16)
            loss[idx, j] = visible.reshape(-1, 16) == 0
            fraction[idx, j] = 1 - visible.reshape(-1, 16) / 4
        del mesh, scene, tri
    return path[:, :3], loss[:, :3], fraction[:, :3], link, (path, loss, fraction)


def features(t):
    path, loss, fraction, link, full = fan(t)
    v = t["b"]
    a = t["shooter"]
    older = t["older"]
    inj = t["injured"]
    g = t["g"]
    ally = t["track"][:, -1]
    prev = t["track"][:, -2]
    start = t["begin"]
    aa = eye(v) - eye(a)
    va = -aa
    separation = norm(aa)

    def facing(x, gap):
        az = dist(x[:, 3], angle(gap))
        el = x[:, 4] + np.rad2deg(np.arctan2(gap[:, 2], norm(gap[:, :2])))
        err = np.hypot(az, el)
        return np.c_[np.exp(-err / 2), np.exp(-err / 8), np.exp(-err / 24), np.minimum(err, 90) / 90]

    y = facing(a, aa)
    z = facing(v, va)
    delta = v[:, :2] - inj[:, -2, :2]
    stale = inj[:, -2, :2] - inj[:, -3, :2]
    recent = angle(delta)
    pace = norm(delta)
    hp = v[:, 5] / 100
    look = angle(va)
    pressure = t["exposure"] / 4
    fired = t["vnow"][:, 6]
    size = t["size"]
    core = np.c_[
        np.ones(len(v)),
        t["clock"] / 100,
        t["side"],
        size / 4,
        t["other"] / 5,
        np.sign(size + 1 - t["other"]),
        size + 1 == t["other"],
        size == 1,
        t["other"] == 1,
        t["damage"],
        body(v, inj[:, -2], t["vnow"]),
        body(a, older, np.zeros((len(v), 0))),
        y,
        z,
        np.exp(-separation / 500),
        np.exp(-separation / 1400),
        np.abs(aa[:, 2]) / 300,
        pressure,
        pressure * hp,
        t["exposure"] == 4,
        t["exposure"] == 1,
        pace / 40,
        norm(stale) / 40,
        pace >= 12,
        pace >= 32,
        norm(delta - stale) / 48,
        dist(angle(stale), recent) / 180,
        dist(look, recent) / 180,
        dist(v[:, 3], recent) / 180,
        t["history"],
        t["history"] == 0,
        y[:, :2] * pressure[:, None],
        y[:, :2] * hp[:, None],
        z[:, :2] * fired[:, None],
    ]
    gap = eye(a)[g] - eye(ally)
    near = np.exp(-norm(eye(v)[g] - eye(ally)) / 500)
    facing_ally = facing(ally, gap)
    lean = ally[:, :2] - prev[:, :2]
    ready = link * facing_ally[:, 1]
    support = np.c_[
        link,
        ready,
        ready * t["now"][:, 6],
        link * near,
        near,
        near * t["now"][:, 6],
        norm(lean) / 40 * link,
        link * dist(angle(gap), angle(lean)) / 180,
        link * facing_ally[:, 0],
        facing_ally[:, 1],
        t["now"][:, 6],
    ]
    aid = np.maximum.reduceat(support, start, axis=0)
    t["support"] = aid[:, 1]
    support = np.c_[aid, np.add.reduceat(support, start, axis=0) / size[:, None], t["early"]]
    best = loss.any(-1)
    exposed = np.c_[path.mean(-1), fraction.mean(-1), fraction.max(-1), best, loss.mean(-1), loss.sum(-1) >= 3]
    available = best[:, :2].any(1)
    room = np.c_[exposed, hp * available, fired * available, pressure * available, (pace / 40) * available]
    pocket = np.c_[core, support, room]
    nearest = np.maximum.reduceat(near, start)
    candidate = np.minimum.reduceat(np.where(near == nearest[g], np.arange(len(g)), len(g)), start)
    cols = dict(vector=recent, prior=angle(stale), back=recent + 180, side=recent + 90, wrong=angle(lean[candidate]))
    t.update(available=available, pace=pace, recent=recent)
    output = dict(plain=core, static=np.c_[core, support], pocket=pocket)

    def directed(yaw, label):
        gap = dist(yaw[:, None], HEADS)
        aligned = gap <= 22.5
        direct = (loss & aligned[:, None, :]).any(-1)
        yes = direct[:, :2].any(1)
        unit = np.exp(-gap / 30)
        proxy = (fraction * unit[:, None, :]).max(-1)
        blocked = (path & aligned[:, None, :]).any(-1)
        t[label + "_flag"] = yes
        if label in ("vector", "back"):
            t[label] = yes
        return np.c_[
            direct,
            proxy,
            blocked,
            yes * hp,
            yes * fired,
            yes * (pace / 40),
            yes * pressure,
            yes * (pace > 12),
            yes * (pace > 32),
        ]

    extras = {}
    for label, yaw in cols.items():
        extras[label] = directed(yaw, label)
        output[label] = np.c_[pocket, extras[label]]
    output["union"] = np.c_[pocket, extras["vector"], extras["back"]]
    output["nohelp"] = np.c_[core, room, extras["vector"]]
    mid = t["mid"]
    step = v[:, :2] - mid[:, :2]
    lag = mid[:, :2] - inj[:, -2, :2]
    vel = norm(step)
    middle = norm(lag)
    micro = np.c_[
        output["vector"],
        vel / 24,
        middle / 24,
        vel >= 5,
        vel >= 12,
        dist(angle(step), angle(lag)) / 180,
        norm(step - lag) / 24,
        mid[:, 5] / 100,
        dist(mid[:, 3], v[:, 3]) / 45,
        dist(mid[:, 3], inj[:, -2, 3]) / 45,
        vel * fired / 24,
        vel * pressure / 24,
        vel * available / 24,
        vel * hp / 24,
    ]
    track, cover, opacity = full
    output["micro"] = micro
    nearest = cover[:, 3:].any(-1)
    tiny = np.c_[
        micro,
        track[:, 3:].mean(-1),
        opacity[:, 3:].mean(-1),
        opacity[:, 3:].max(-1),
        nearest,
        cover[:, 3:].mean(-1),
        nearest * vel[:, None] / 24,
        nearest * pressure[:, None],
        nearest * hp[:, None],
    ]
    output["tiny"] = tiny
    short = dict(refine=angle(step), shift=angle(lag), rewind=angle(step) + 180, sideways=angle(step) + 90)
    for key, deg in short.items():
        similarity = np.exp(-dist(deg[:, None], HEADS) / 25)
        soft = (opacity * similarity[:, None, :]).max(-1)
        hard = (cover * similarity[:, None, :]).max(-1)
        output[key] = np.c_[
            tiny,
            soft,
            hard,
            hard * (vel / 24)[:, None],
            hard * ((1 - pressure) * vel / 24)[:, None],
            hard * fired[:, None],
        ]
    baseline = np.c_[
        link,
        link * near,
        near,
        near * t["now"][:, 6],
        link * t["now"][:, 6],
        norm(lean) / 40 * link,
        link * dist(angle(gap), angle(lean)) / 180,
        t["now"][:, 6],
    ]
    spacing = np.c_[
        core,
        np.maximum.reduceat(baseline, start, axis=0),
        np.add.reduceat(baseline, start, axis=0) / size[:, None],
        t["early"],
    ]
    output["spacing"] = spacing
    for code, h in [("aim", ally), ("swapped", ally[t["wrong"]]), ("frozen", prev)]:
        q = facing(h, gap)
        items = np.c_[link * q[:, 1], link * q[:, 0], link * q[:, 1] * t["now"][:, 6], q[:, 1]]
        output[code] = np.c_[
            spacing, np.maximum.reduceat(items, start, axis=0), np.add.reduceat(items, start, axis=0) / size[:, None]
        ]
    return output


def fit(t, table):
    targets = np.column_stack(list(t["targets"].values())).astype(float)
    bank = {}
    for name, x in table.items():
        assert np.isfinite(x[t["use"]]).all()
        output = ridge(x, targets, t["use"], t["group"], t["folds"], 55, True)
        for panel, p in output.items():
            bank[panel, name] = p.clip(0, 1)
    return bank


def classify(t, b, out):
    m = t["use"]
    moving = t["pace"] >= 12
    along = moving & t["vector"] & ~t["back"]
    against = moving & t["back"] & ~t["vector"]
    turned = dist(t["recent"], t["cross_yaw"])
    follow = t["crossed"] & (turned <= 45)
    retreat = t["crossed"] & (turned >= 135)
    cut = t["support"]
    still = t["vnow"][:, 0] == 0
    groups = dict(
        all=m,
        aligned_only=along,
        opposed_only=against,
        other=moving & t["available"] & ~t["vector"] & ~t["back"],
        ahead_or_behind=along | against,
        moving_none=moving & ~t["available"],
        moving_both=moving & t["vector"] & t["back"],
        still=(~moving) & t["available"],
        no_room=(~moving) & ~t["available"],
        held=cut >= 0.3,
        unheld=cut <= 0.02,
        shooting=~still,
        passive=still,
    )
    for group, sub in groups.items():
        use = sub & m
        if not use.any():
            continue
        for j, (task, y) in enumerate(t["targets"].items()):
            pred = b["strict", "vector"][:, j]
            old = b["strict", "pocket"][:, j]
            residual = (y - old)[use]
            out.append(
                dict(
                    age=t["age"],
                    scope=group,
                    task=task,
                    model="audit",
                    split="strict",
                    n=use.sum(),
                    events=y[use].sum(),
                    expected=pred[use].sum(),
                    control=old[use].sum(),
                    forward=follow[use].sum(),
                    reverse=retreat[use].sum(),
                    continued=(follow & y)[use].sum(),
                    reversed_event=(retreat & y)[use].sum(),
                    no_cross=(~t["crossed"] & y)[use].sum(),
                    residual=residual.mean(),
                    **stats(t["frame"].iloc[use], residual),
                )
            )
    return groups


def alarms(t, out, p, y, label, task):
    threshold = {"break_first": [0.2, 0.4, 0.6], "death": [0.65, 0.8], "lasting": [0.2, 0.4]}
    if task not in threshold:
        return
    for cut in threshold[task]:
        order = np.lexsort((-p, t["tick"], t["r"]))
        rows = order[(p[order] >= cut) & t["use"][order]]
        rows = rows[np.unique(t["r"][rows], return_index=True)[1]]
        if not len(rows):
            continue
        index = rows[y[rows]]
        times = t["fatal" if task == "death" else "vanish"]
        out.append(
            dict(
                age=t["age"],
                split="strict",
                scope="alert",
                model=label,
                task=task,
                n=len(rows),
                events=len(index),
                expected=p[rows].sum(),
                cut=cut,
                lead=np.median(times[index] - t["age"]) / 64 if len(index) else np.nan,
                second=(times[index] - t["age"] >= 64).sum(),
                win=t["win"][rows].sum(),
            )
        )


def score(t, bank, out):
    groups = classify(t, bank, out)
    for j, (task, y) in enumerate(t["targets"].items()):
        for s in t["folds"]:
            checks = [
                ("vector", "pocket"),
                ("pocket", "static"),
                ("vector", "static"),
                ("static", "plain"),
                ("vector", "nohelp"),
                ("vector", "prior"),
                ("vector", "back"),
                ("vector", "side"),
                ("vector", "wrong"),
                ("union", "vector"),
            ]
            if t["age"]:
                checks.append(("vector", "lagged"))
            if task in ("help", "help_live", "death", "win"):
                checks.extend([("aim", "spacing"), ("aim", "swapped"), ("aim", "frozen")])
            if task in ("break_first", "lasting", "death"):
                checks.extend(
                    [
                        ("micro", "vector"),
                        ("tiny", "micro"),
                        ("refine", "tiny"),
                        ("refine", "vector"),
                        ("refine", "shift"),
                        ("refine", "rewind"),
                        ("refine", "sideways"),
                    ]
                )
            if s == "strict":
                for model in ("vector", "pocket", "static", "refine"):
                    alarms(t, out, bank[s, model][:, j], y, model, task)
            for label, ref in checks:
                a = bank[s, label][:, j]
                b = bank[s, ref][:, j]
                active = ["all"]
                if label == "vector" and ref == "pocket" and s == "strict" and task in ("break_first", "death"):
                    active += ["aligned_only", "opposed_only", "ahead_or_behind", "passive", "shooting"]
                for scope in active:
                    m = groups[scope] & t["use"]
                    old = (b[m] - y[m]) ** 2
                    new = (a[m] - y[m]) ** 2
                    gain = old - new
                    out.append(
                        dict(
                            age=t["age"],
                            split=s,
                            scope=scope,
                            task=task,
                            model=label,
                            ref=ref,
                            n=m.sum(),
                            events=y[m].sum(),
                            expected=a[m].sum(),
                            old=old.mean(),
                            score=new.mean(),
                            gain=gain.mean(),
                            **stats(t["frame"].iloc[m], gain),
                        )
                    )
    y = t["targets"]["break_first"]
    p = bank["strict", "vector"][:, 0]
    baseline = bank["strict", "pocket"][:, 0]
    print(
        "strict",
        t["age"],
        t["use"].sum(),
        y[t["use"]].sum(),
        {
            k: round(((bank["strict", k][t["use"], 0] - y[t["use"]]) ** 2).mean(), 6)
            for k in ("static", "pocket", "vector", "back", "prior", "wrong")
        },
        flush=True,
    )
    if t["age"] != 16:
        return
    print("refine", np.mean((bank["strict", "refine"][t["use"], 0] - y[t["use"]]) ** 2))
    for label, subset, weight in (
        ("aligned", groups["aligned_only"] & y, p),
        ("opposed", groups["opposed_only"] & y, baseline - p),
        ("miss", groups["aligned_only"] & ~y & t["targets"]["death"], p),
        ("surprise", groups["opposed_only"] & y & (t["cross"] < 999), baseline),
    ):
        subset = t["use"] & subset
        candidates = np.where(subset)[0]
        if not len(candidates):
            continue
        r = candidates[weight[candidates].argmax()]
        row = t["frame"].iloc[r]
        print(
            label,
            row.demo,
            row["round"],
            t["r"][r],
            t["tick"][r],
            slot(t["v"][r]),
            slot(t["k"][r]),
            "refine",
            round(bank["strict", "refine"][r, 0], 4),
            "hp",
            t["b"][r, 5],
            "rays",
            t["exposure"][r],
            "pocket,vector",
            round(baseline[r], 4),
            round(p[r], 4),
            "next,help,death,cover,cross",
            [int(t[key][r]) for key in ("again", "first", "fatal", "vanish", "cross")],
            "won",
            t["win"][r],
            flush=True,
        )


def main():
    data = dataset()
    lines = markers()
    with np.load(OUT / "refugegrid-local.npz") as f:
        x = f["x"]
    out = []
    for age in (0, 16, 32):
        t = build(data, age)
        annotate(t, data, lines)
        prepare(data, t, lines, x)
        f = features(t)
        if not age:
            origin = f["vector"]
            seen = t["use"]
            lookup = pd.Index(t["idx"])
        else:
            pos = lookup.get_indexer(t["idx"])
            assert pos.min() >= 0 and seen[pos[t["use"]]].all()
            f["lagged"] = origin[pos]
        b = fit(t, f)
        score(t, b, out)
    pd.DataFrame(out).to_csv(OUT / "hematitecue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
