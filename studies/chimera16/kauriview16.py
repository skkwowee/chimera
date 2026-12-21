"""Friendly cover forecasts of sustained man advantage at preplant development pauses.

Primary set before scoring. Projected role-specific cover (cover) versus
same context and static geometry (state) Brier for hold. Require the
player dealing the first unique opposing firearm HP exchange 64..320
ticks from pause with no personal activity in ticks 1..63. Their side
must lead in survivors at ticks 320 and 448, using round-end counts if
the round ended sooner. The two checkpoints need not imply an uninterrupted
lead. Other players can have acted. No future filters.

At regular pauses in development demos use Iroko inclusion criteria:
all alive, focal HP 100, no own firearm discharge since freeze, no HP
loss or sampled potential sight of any rival in the last second. Assume
shared friendly telemetry, no unseen enemy locations or identities.
Steps are anonymous demo messages in estimated radius in bins of 125ms
without matching teammate emissions. Neither perception nor intent
is observed. Two demos lack step messages and receive zeros. Activity
for the 1s lead check is own gunfire, opposing HP damage either way,
kill or death. First damage refers to the next opposing gun HP exchange
after the pause. Exact ties between distinct pairs fail. Give and take
identify the player dealing or taking this hit with lead. Hold adds
the two survivor advantages to give, fall requires a sustained deficit
after take. Convert adds eventual round win to hold, keep requires focal
survival, silence requires no gunshot by anyone before 1s. Lead and won
are full side outcomes independent of personal contact.

Direct models start with Iroko personal including own projected openings,
friendly gear, motion, proximity and anonymous pulse counts. State adds
angular access to nine hypothetical positions centered on current aim,
three depths times three offsets. Include intersections of focal and
ally map rays, gun and proximity summaries, and ally facing. Cover adds
whether the same ally with a clear ray aims at these positions. Cover
flag uses a response kernel exp(10*(cos(angle)-1)) above .75. Require
a nonempty clip, approximate firearm class, no reload and no effective
flash flag on that ally. Static geometry ignores smoke, transient holes
and exact ballistics. Wrong cycles allied headings, past uses each
ally's heading 0.5s earlier at identical current positions. Eligibility
uses Northview sight estimates with smoke and flash.

Exploratory compact models retain own state, map exposure, friendly
equipment, firing, proximity and team step totals. Own adds personal
step counts, peer substitutes a cyclic teammate, lag uses personal
reports 1s older. Help adds angular cover to own. Conditional refits use
only training examples of the specified event. Given contact (give or
take), fit initiative P(give). Given give, fit P(hold). Given take,
fit P(fall). Factor multiplies direct give or take by retention. Path
multiplies clipped sum of direct give and take by initiative (or its
complement), then retention. Log replaces the contact gate with logistic
regression, keeping conditional factors fixed from own. All other fits
use clipped ridge. Hold out both teams, map and event together. The
allocation audit uses all eight combinations of two fixed models' three
stage forecasts. Report each stage's average Brier gain across six orders
of replacement. These are model comparisons, not interventions.

Positive direct, conditional, compare, pool and weighted gains indicate
lower Brier. Pool sums mutually exclusive probabilities over eligible
teammates then clips. Rank compares top pick accuracy among teammates
sharing a side and pause. Multiple requires at least two eligible, five
requires all. Possible is the number of clocks with an eligible hit. All
clocks including misses are scored. Action and alert take earliest
crossing per round across both sides, team_alert uses per-side first.
Break ties by highest score then lowest slot. Gain is observed minus
predicted frequency. Lead is median seconds to first damage among hits,
seconds2 counts hits with at least 2s, still counts hits with no global
shot before 1s. Early includes prior activity or exchange before 1s.
First in alert counts pauses with any first gun damage by 5s. Possible
in alert counts rounds with a true target for any eligible clock.
Contrast weights mixed-report side-clocks equally and subtracts predicted
from observed gap between those with and without potential steps.
Observed describes the later outcomes of actual first dealers or victims.
Gain there is event-side advantage minus reversal (deficit for dealers,
advantage for victims), first counts +5s initial state and changed counts
loss of that state by +7s. Full requires both checkpoints before or at
round end. Omit gives the range after dropping individual groups without
refits. Weighted gives each round equal influence. Series resampling
intervals condition on held predictions without multiplicity correction.
Illustrations printed locally use Northview row index first.
"""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from coveview16 import identities
from defuseaudit16 import round_limits
from groveview16 import clock
from history16 import OUT, development
from irokoview16 import build
from northview16 import first_call
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene


def outcomes(d, t, u):
    r, j = t["r"], t["j"]
    log = np.load(OUT / "popfire-local.npz")["events"]
    start = np.zeros(len(d), int)
    for ix in d.groupby(["series", "demo", "round"]).indices.values():
        start[ix] = ix.min()
    ticks = clock(d)
    idx = np.unique(r)
    hits = np.full((len(d), 2), -1)
    lag = np.full(len(d), 999)
    tie = np.zeros(len(d), bool)
    margin = np.zeros((len(d), 2), int)
    dead = np.zeros((len(d), 10), bool)
    firstshot = np.full(len(d), 999)
    for z in idx:
        a, b = np.searchsorted(log[:, 0], [start[z], start[z] + 1])
        ev = log[a:b]
        dt = ev[:, 1] - ticks[z]
        src, dst, gun, kind, hp = ev[:, 2:].T
        valid = (dt > 0) & (dt <= 320)
        fire = valid & (gun == 1) & (kind == 2)
        firstshot[z] = dt[fire].min(initial=999)
        hit = valid & (kind == 0) & (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (hp > 0)
        lag[z] = dt[hit].min(initial=999)
        ids = np.unique(ev[hit & (dt == lag[z]), 2:4], axis=0)
        if len(ids) == 1:
            hits[z] = ids[0]
        if len(ids) > 1:
            tie[z] = True
        for k, limit in enumerate((320, 448)):
            out = dst[(dt > 0) & (dt <= limit) & (kind == 1)]
            assert (out >= 0).all() and len(np.unique(out)) == len(out)
            margin[z, k] = (out >= 5).sum() - (out < 5).sum()
            if k == 1:
                dead[z, out] = True
    signed = margin[r] * np.where(j < 5, 1, -1)[:, None]
    left = (lag[r] >= 64) & (u["allfirst"] >= 64)
    own = left & (hits[r, 0] == j)
    hurt = left & (hits[r, 1] == j)
    np.testing.assert_array_equal(lag[r][own], u["outgoing"][own])
    np.testing.assert_array_equal(lag[r][hurt], u["lag"][hurt])
    hold = (signed > 0).all(1)
    lose = (signed < 0).all(1)
    won = d.win.to_numpy(int)[r] == (j < 5)
    t.update(
        lag=lag[r],
        fire=firstshot[r],
        tie=tie[r],
        full=round_limits(d)[r] >= 448,
        first=hits[r],
        margin=signed,
        dead=dead[r, j],
    )
    return dict(
        hold=own & hold,
        give=own,
        take=hurt,
        fall=hurt & lose,
        convert=own & hold & won,
        keep=own & hold & ~t["dead"],
        silence=own & hold & (firstshot[r] >= 64),
        lead=hold,
        won=won,
    )


def probe(d, r, eyes, unit, side):
    # Hypothetical points at current aim and +/-12 degrees, no actual
    # opponent geometry. Static map LOS masks; no smoke shot inference.
    offset = np.deg2rad([-12, 0, 12])
    ray = unit[:, None] * np.cos(offset)[None, :, None] + side[:, None] * np.sin(offset)[None, :, None]
    xyz = eyes[:, 0, None, None, :] + ray[:, :, None, :] * np.array([300, 700, 1200])[None, None, :, None]
    xyz = xyz.reshape(len(r), 9, 3).astype("f")
    file = OUT / "kauriview-rays-local.npz"
    digest = hashlib.sha256(eyes.tobytes() + xyz.tobytes()).hexdigest()
    if file.exists():
        with np.load(file) as z:
            assert z["digest"].item() == digest
            np.testing.assert_array_equal(z["r"], r)
            return xyz, z["open"]
    opened = np.zeros((len(r), 5, 9), bool)
    for name, index in d.iloc[r].groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for l in range(5):
            rays = clear(scene, np.repeat(eyes[index, l], 9, 0), xyz[index].reshape(-1, 3))
            opened[index, l] = rays.reshape(-1, 9)
        del scene, mesh, tri
    np.savez_compressed(file, r=r, digest=digest, open=opened)
    return xyz, opened


def forward(x):
    yaw = np.deg2rad(x[..., 3])
    pitch = np.deg2rad(x[..., 4])
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=-1)


def design(d, h, t, x, f):
    r, j = t["r"], t["j"]
    team = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    s = h[r[:, None], -1, team]
    old = h[r[:, None], -2, team]
    eye = s[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * s[:, :, 11]
    aim = forward(s)
    yaw = np.deg2rad(s[:, 0, 3])
    side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros(len(yaw))], 1)
    xyz, opened = probe(d, r, eye, aim[:, 0], side)
    tool = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, team]
    flash = np.load(OUT / "pastview-local.npz")["flash"][r[:, None], -1, team]
    ready = (tool[:, :, 0] >= 4) & (tool[:, :, 1] > 0) & (tool[:, :, 2] == 0) & (flash <= 0)
    gear = s[:, :, 7] / 5000
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].sum(1)[r[:, None], team]
    gap = np.linalg.norm(eye[:, 1:] - eye[:, :1], axis=-1)
    close = np.exp(-gap / 600)
    mov = np.linalg.norm(s[:, 1:, :2] - old[:, 1:, :2], axis=-1) / 125
    ready_peer = ready[:, 1:]
    same = (aim[:, 1:] * aim[:, :1]).sum(2)
    common = opened[:, 1:] & opened[:, :1]
    relative = xyz[:, None] - eye[:, 1:, None]
    distance = np.linalg.norm(relative, axis=-1)
    bearing = relative / distance.clip(min=1)[:, :, :, None]
    aligned = (bearing * aim[:, 0, None, None, :]).sum(3)
    cross = 1 - abs(aligned)
    mask = common & ready_peer[:, :, None]
    axis = np.exp(-distance / 1200)
    state = np.c_[
        opened[:, 0].reshape(-1, 3, 3).sum(1),
        opened[:, 0, 3:6],
        common.sum(2).max(1) / 9,
        common.sum((1, 2)) / 9,
        common.any(1).sum(1) / 9,
        mask.sum((1, 2)) / 9,
        (mask * cross).sum((1, 2)) / 9,
        (mask * axis).sum((1, 2)) / 9,
        (close * ready_peer).max(1),
        (close * mov).sum(1),
        (close * gear[:, 1:]).sum(1),
        (close * (fire[:, 1:] > 0)).sum(1),
        (close * same).sum(1),
        (same > 0.85).sum(1),
        same.max(1),
    ]

    def cover(direction):
        cosine = (bearing * direction[:, :, None, :]).sum(3).clip(-1, 1)
        weight = np.exp(10 * (cosine - 1)) * mask
        best = weight.max(1)
        return np.c_[
            best.mean(1),
            best.max(1),
            (weight > 0.75).any((1, 2)),
            ((weight > 0.75).any(2)).sum(1),
            weight.sum((1, 2)) / 9,
            (weight * axis).max((1, 2)),
            (weight * cross).max((1, 2)),
            (weight * (mov < 0.2)[:, :, None]).max((1, 2)),
            best.mean(1) * t["step"],
            best.mean(1) * ready[:, 0],
        ]

    block = dict(
        personal=x[:, f["personal"]] * 2,
        state=state,
        cover=cover(aim[:, 1:]),
        wrong=cover(np.roll(aim[:, 1:], 1, axis=1)),
        past=cover(forward(old[:, 1:])),
    )
    forms = {}
    m = 0
    for key, a in block.items():
        c = np.arange(m, m + a.shape[1])
        m += a.shape[1]
        if key == "personal":
            forms[key] = c
        else:
            forms[key] = np.r_[forms["personal" if key == "state" else "state"], c]
    z = np.column_stack(list(block.values())).astype(float) / 2
    assert np.isfinite(z).all()
    t.update(cover=block["cover"][:, 2] > 0, open=opened[:, 0].any(1))
    return z, forms


def evaluate(d, t, u, y, p, rows):
    r = t["r"]
    for scope, ok in dict(all=r >= 0, step=t["step"], coverage=t["cover"], clear=t["open"], full=t["full"]).items():
        ci = bootstrap(d, r[ok])
        for k, (task, label) in enumerate(y.items()):
            if scope != "all" and task not in ("hold", "fall"):
                continue
            loss = {name: (v[ok, k] - label[ok]) ** 2 for name, v in p.items()}
            for name, ref in [("state", "personal"), ("cover", "state"), ("cover", "wrong"), ("cover", "past")]:
                rows.append(
                    dict(
                        test="direct",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=ok.sum(),
                        events=label[ok].sum(),
                        rate=label[ok].mean(),
                        estimate=p[name][ok, k].mean(),
                        loss=loss[name].mean(),
                        baseline=loss[ref].mean(),
                        **ci(loss[ref] - loss[name]),
                    )
                )


def compact(h, t):
    r, j = t["r"], t["j"]
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(5)) % 5
    z = h[r[:, None], -1, mates]
    v = z[:, 0, :2] - h[r, -2, j, :2]
    speed = np.linalg.norm(v, axis=1)
    along = (v * forward(z[:, 0])[:, :2]).sum(1)
    item = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j]
    shot = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].sum(1)[r[:, None], mates].sum(1)
    with np.load(OUT / "marshview-rhythm-local.npz") as a:
        lookup = np.full((len(h), 10), -1)
        lookup[a["r"], a["j"]] = np.arange(len(a["r"]))
        idx = lookup[r[:, None], mates]
        assert np.all(idx >= 0)
        pulses = a["bits"][idx].sum(3)
    np.testing.assert_array_equal(pulses[:, 0, 0], t["bins"])
    np.testing.assert_array_equal(pulses[:, 0, 1], t["old_bins"])
    with np.load(OUT / "mapopen-local.npz") as a:
        loc = np.full((len(h), 10), -1)
        loc[a["r"], a["j"]] = np.arange(len(a["r"]))
        assert np.all(loc[r, j] >= 0)
        area = a["x"][loc[r, j]].astype(float)
    sec = t["seconds"]
    team = pulses[:, :, :2].sum(1) / 5
    late = sec > 35
    common = np.c_[
        np.ones(len(r)),
        j < 5,
        sec / 100,
        sec < 20,
        late,
        z[:, 0, 7] / 5000,
        z[:, 0, 6] / 100,
        z[:, :, 7].mean(1) / 5000,
        z[:, :, 5].min(1) / 100,
        t["armed"],
        item[:, 0] == 4,
        item[:, 0] == 5,
        t["loud"],
        shot > 0,
        np.log1p(shot),
        speed / 100,
        speed < 10,
        along / 100,
        t["turn"] > 30,
        area[:, 1] / 10,
        area[:, 1] == 0,
        area[:, 5] / 10,
        area[:, 5] > 0,
        t["open"],
        np.exp(-t["gap"] / 500),
        team,
        team.sum(1) > 0,
    ]

    def individual(values):
        head, tail = values.T
        return np.c_[head, tail, (head + tail) > 0, (head + tail) >= 4]

    return common, dict(
        own=individual(pulses[:, 0, :2]), lag=individual(pulses[:, 0, 2:]), peer=individual(pulses[:, 1, :2])
    )


def allocation(d, t, y, raw, win, hold, fall, rows):
    r = t["r"]
    ci = bootstrap(d, r)
    for ref in ("team", "peer", "lag"):
        for target in ("hold", "fall"):
            label = y[target].astype(float)
            parts = []
            for name in (ref, "own"):
                g, b = raw[name][:, 1:3].T
                parts.append(
                    np.column_stack(
                        [
                            (g + b).clip(0, 1),
                            win[name] if target == "hold" else 1 - win[name],
                            hold[name] if target == "hold" else fall[name],
                        ]
                    )
                )
            losses = []
            for mask in range(8):
                pred = np.where((mask & (1 << np.arange(3))) != 0, parts[1], parts[0]).prod(1)
                losses.append((pred - label) ** 2)
            total = 0
            for stage, name in enumerate(("contact", "initiative", "retain")):
                gain = np.zeros(len(label))
                for mask in range(8):
                    if mask & (1 << stage):
                        continue
                    gain += (losses[mask] - losses[mask | (1 << stage)]) / (6 if mask.bit_count() == 1 else 3)
                total += gain
                rows.append(
                    dict(
                        test="allocation",
                        scope=name,
                        task=target,
                        model="own",
                        ref=ref,
                        n=len(r),
                        events=label.sum(),
                        rate=label.mean(),
                        **ci(gain),
                    )
                )
            np.testing.assert_allclose(total, losses[0] - losses[7], atol=1e-12)
    # First alert within a round. Contrast objective outcomes on fixed
    # role alerts, never select an alert with knowledge of the outcome.
    idx = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    answered = y["give"] | y["take"]
    for model in ("team", "own", "lag", "peer"):
        v = raw[model]
        prob = (v[:, 1] + v[:, 2]).clip(0, 1)
        for cut in (0.06, 0.1, 0.15):
            z = first_call(t, idx, prob >= cut, prob)
            if len(z) < 10:
                continue
            hits = z[answered[z]]
            delay = t["lag"][hits]
            rows.append(
                dict(
                    test="action",
                    scope="round",
                    task="contact",
                    model=model,
                    n=len(z),
                    cut=cut,
                    events=len(hits),
                    rate=answered[z].mean(),
                    estimate=prob[z].mean(),
                    false=len(z) - len(hits),
                    lead=np.median(delay) / 64 if len(hits) else np.nan,
                    seconds2=(delay >= 128).sum(),
                    still=(t["fire"][hits] >= 64).sum(),
                    give=y["give"][z].sum(),
                    take=y["take"][z].sum(),
                    ahead=y["hold"][z].sum(),
                    behind=y["fall"][z].sum(),
                    win=y["won"][z].mean(),
                    **bootstrap(d, r[z])(answered[z] - prob[z]),
                )
            )


def conversion(d, h, t, y, z, forms, rows):
    r = t["r"]
    common, individual = compact(h, t)
    # Clip ridge factors learned strictly inside each training split.
    stack = np.column_stack([common, *individual.values()])
    compact_forms = {"team": np.arange(common.shape[1])}
    for k, key in enumerate(individual):
        compact_forms[key] = np.r_[compact_forms["team"], common.shape[1] + np.arange(4) + 4 * k]
    compact_forms["help"] = np.r_[compact_forms["own"], stack.shape[1] + np.arange(10)]
    support = z[:, np.setdiff1d(forms["cover"], forms["state"])] * 2
    design = np.c_[stack, support] / 2
    labels = np.column_stack(list(y.values()))
    raw = fit(d, r, design, labels, compact_forms)

    def gate(target, mask):
        p = identities(d, r, design, compact_forms, y[target].astype(float), mask)
        ci = bootstrap(d, r[mask])
        for k, v in p.items():
            p[k] = v.clip(0, 1)
        for name, ref in [("own", "team"), ("own", "peer"), ("own", "lag"), ("help", "own")]:
            outcome = y[target][mask]
            err = (p[name][mask] - outcome) ** 2
            alt = (p[ref][mask] - outcome) ** 2
            rows.append(
                dict(
                    test="conditional",
                    scope="observed",
                    task=target,
                    model=name,
                    ref=ref,
                    n=mask.sum(),
                    events=outcome.sum(),
                    rate=outcome.mean(),
                    estimate=p[name][mask].mean(),
                    loss=err.mean(),
                    baseline=alt.mean(),
                    **ci(alt - err),
                )
            )
        return p

    win = gate("give", y["give"] | y["take"])
    hold = gate("hold", y["give"])
    fall = gate("fall", y["take"])
    allocation(d, t, y, raw, win, hold, fall, rows)
    pred = {}
    for name, values in raw.items():
        g = values[:, list(y).index("give")]
        b = values[:, list(y).index("take")]
        pred[name] = values
        joint = values.copy()
        joint[:, 0] = g * hold[name]
        joint[:, 3] = b * fall[name]
        pred["factor_" + name] = joint
        via = joint.copy()
        via[:, 1] = (g + b).clip(0, 1) * win[name]
        via[:, 2] = (g + b).clip(0, 1) * (1 - win[name])
        via[:, 0] = via[:, 1] * hold[name]
        via[:, 3] = via[:, 2] * fall[name]
        pred["path_" + name] = via
        if name == "own":
            pred["cond_own"] = np.c_[win[name] * hold[name], win[name], 1 - win[name], (1 - win[name]) * fall[name]]
    return pred, common, individual


def logistic(d, r, common, individual, y, pred):
    """Damped penalized Newton, with training-only choice of intercept."""
    from exactbridge16 import partners
    from scipy.special import expit

    # Compact, scaled design. Predict rare first exchange directly and
    # multiply by training-only estimates of side and conversion.
    z = common[:, [0, 1, 2, 3, 4, 5, 9, 12, 13, 15, 16, 17, 19, 21, 22, 23, 24, 25, 26]].copy()
    z[:, -2:] /= 2
    label = (y["give"] | y["take"]).astype(float)

    def solve(x, a):
        beta = np.zeros(x.shape[1])
        rate = a.mean()
        beta[0] = np.log(rate / (1 - rate))
        penalty = np.eye(x.shape[1]) * 12
        penalty[0, 0] = 0
        for _ in range(10):
            f = expit(x @ beta)
            w = f * (1 - f)
            grad = x.T @ (f - a) + penalty @ beta
            info = x.T @ (x * w[:, None]) + penalty
            step = np.linalg.solve(info, grad)
            bound = max(1, np.max(abs(x @ step)) / 2)
            beta -= step / bound
            if np.max(abs(step)) < 1e-6:
                break
        return beta

    group = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(group, return_index=True, return_inverse=True)
    splits = list(partners(d, r[idx], 0, "both", True))
    # Keep conditional factors even where the original gate predicted zero.
    for name, var in [
        ("own", individual["own"]),
        ("team", None),
        ("peer", individual["peer"]),
        ("lag", individual["lag"]),
    ]:
        mat = z if var is None else np.c_[z, var / 2]
        prop = np.zeros(len(r))
        for train, test in splits:
            tr, te = train[g], test[g]
            w = solve(mat[tr], label[tr])
            prop[te] = expit(mat[te] @ w)
        assert (prop > 0).all()
        stage = pred["path_own"].copy()
        stage[:, :4] = pred["cond_own"]
        stage[:, :4] *= prop[:, None]
        pred["log_" + name] = stage
    del pred["cond_own"]


def strength(d, t, u, y, p, rows):
    r, j = t["r"], t["j"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    side = 2 * r + j // 5
    quiet = np.bincount(side)[side] == 5
    for scope, ix in dict(all=r >= 0, quiet=quiet).items():
        ci = bootstrap(d, r[ix])
        for k, (task, label) in enumerate(y.items()):
            err = {name: (v[ix, k] - label[ix]) ** 2 for name, v in p.items()}
            for name, ref in [
                ("own", "team"),
                ("own", "peer"),
                ("own", "lag"),
                ("help", "own"),
                ("own", "state"),
                ("factor_own", "own"),
                ("path_own", "own"),
                ("path_own", "path_team"),
                ("path_own", "path_peer"),
                ("path_own", "path_lag"),
                ("path_help", "path_own"),
                ("log_own", "log_team"),
                ("log_own", "log_lag"),
                ("log_own", "log_peer"),
                ("log_own", "path_own"),
                ("log_own", "state"),
            ]:
                if name.startswith("factor") and task not in ("hold", "fall"):
                    continue
                if name.startswith(("path", "log")) and task not in ("hold", "fall", "take", "give"):
                    continue
                if scope != "all" and task not in ("hold", "fall"):
                    continue
                rows.append(
                    dict(
                        test="compare",
                        scope=scope,
                        task=task,
                        model=name,
                        ref=ref,
                        n=ix.sum(),
                        events=label[ix].sum(),
                        rate=label[ix].mean(),
                        estimate=p[name][ix, k].mean(),
                        loss=err[name].mean(),
                        baseline=err[ref].mean(),
                        **ci(err[ref] - err[name]),
                    )
                )
    for k, (task, label) in enumerate(y.items()):
        if task not in ("hold", "fall", "give", "take"):
            continue
        cuts = [0.015, 0.025, 0.04] if k in (0, 3) else [0.03, 0.05, 0.08]
        for name in ["state", "cover", "own", "path_own", "path_team", "log_own"]:
            q = p[name][:, k]
            for cut in cuts:
                ix = first_call(t, seq, q >= cut, q)
                if len(ix) < 12:
                    continue
                hit = ix[label[ix]]
                rows.append(
                    dict(
                        test="alert",
                        scope="round",
                        task=task,
                        model=name,
                        cut=cut,
                        n=len(ix),
                        events=len(hit),
                        rate=label[ix].mean(),
                        estimate=q[ix].mean(),
                        false=len(ix) - len(hit),
                        early=((u["allfirst"][ix] < 64) | (t["lag"][ix] < 64)).sum(),
                        first=(t["lag"][ix] <= 320).sum(),
                        lead=np.median(t["lag"][hit]) / 64 if len(hit) else np.nan,
                        still=(t["fire"][hit] >= 64).sum(),
                        seconds2=(t["lag"][hit] >= 128).sum(),
                        rounds=len(np.unique(seq)),
                        possible=len(np.unique(seq[label])),
                        win=y["won"][ix].mean(),
                        give=y["give"][ix].sum(),
                        take=y["take"][ix].sum(),
                        **bootstrap(d, r[ix])(label[ix] - q[ix]),
                    )
                )
                if name == "path_own" and task == "hold" and cut == 0.025:
                    for good in [True, False]:
                        chosen = ix[label[ix] == good]
                        if not len(chosen):
                            continue
                        i = chosen[np.argmax(q[chosen])]
                        print(
                            t["idx"][i],
                            r[i],
                            j[i],
                            q[i],
                            t["bins"][i],
                            t["old_bins"][i],
                            t["lag"][i],
                            t["first"][i],
                            t["margin"][i],
                            t["dead"][i],
                            y["won"][i],
                        )


def audit(d, t, y, p, rows):
    r, j = t["r"], t["j"]
    seq = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    key = 2 * r + j // 5
    _, ix, g = np.unique(key, return_index=True, return_inverse=True)
    n = np.bincount(g)
    group = seq[ix] * 2 + j[ix] // 5
    for k, task in enumerate(("hold", "give", "take", "fall")):
        y0 = y[task]
        total = np.bincount(g, y0)
        assert np.all(total <= 1)
        for scope, mask in [("multiple", n >= 2), ("five", n == 5)]:
            ci = bootstrap(d, r[ix[mask]])

            def pick(name, k=k, mask=mask):
                score = p[name][:, k]
                return first_call(t, key, mask[g], score)

            ref = pick("path_team")
            for name in ["state", "cover", "path_team", "path_own", "path_peer", "path_lag", "log_own"]:
                chosen = pick(name)
                assert np.array_equal(g[chosen], g[ref])
                rows.append(
                    dict(
                        test="rank",
                        scope=scope,
                        task=task,
                        model=name,
                        ref="path_team",
                        n=len(chosen),
                        events=y0[chosen].sum(),
                        possible=total[mask].sum(),
                        rate=y0[chosen].mean(),
                        estimate=p[name][chosen, k].mean(),
                        baseline=y0[ref].mean(),
                        differ=(chosen != ref).sum(),
                        **ci(y0[chosen] * 1.0 - y0[ref]),
                    )
                )
        for name in ["state", "path_own", "path_team", "log_own"]:
            estimate = np.bincount(g, p[name][:, k]).clip(0, 1)
            ref = np.bincount(g, p["path_team"][:, k]).clip(0, 1)
            err = (estimate - total) ** 2
            base = (ref - total) ** 2
            rows.append(
                dict(
                    test="pool",
                    scope="all",
                    task=task,
                    model=name,
                    ref="path_team",
                    n=len(ix),
                    events=total.sum(),
                    rate=total.mean(),
                    estimate=estimate.mean(),
                    loss=err.mean(),
                    baseline=base.mean(),
                    **bootstrap(d, r[ix])(base - err),
                )
            )
            for threshold in [0.04, 0.08] if k in (0, 3) else [0.08, 0.16]:
                choose = first_call(dict(r=r[ix], j=j[ix]), group, estimate >= threshold, estimate)
                if len(choose) < 20:
                    continue
                truth = total[choose]
                delays = t["lag"][ix[choose[truth > 0]]]
                rows.append(
                    dict(
                        test="team_alert",
                        scope="team_round",
                        task=task,
                        model=name,
                        cut=threshold,
                        n=len(choose),
                        events=truth.sum(),
                        rate=truth.mean(),
                        estimate=estimate[choose].mean(),
                        false=(truth == 0).sum(),
                        lead=np.median(delays) / 64 if len(delays) else np.nan,
                        seconds2=(delays >= 128).sum(),
                        win=y["won"][ix[choose]].mean(),
                        **bootstrap(d, r[ix[choose]])(truth - estimate[choose]),
                    )
                )
    # Matched same side and clock. No selection by later exchange.
    pulse = t["bins"] + t["old_bins"] > 0
    hear = np.bincount(g, pulse)
    mixed = (hear > 0) & (hear < n)
    ci = bootstrap(d, r[ix[mixed]])

    def contrast(values):
        return (
            np.bincount(g, values * pulse)[mixed] / hear[mixed],
            np.bincount(g, values * ~pulse)[mixed] / (n[mixed] - hear[mixed]),
        )

    for k, task in enumerate(("hold", "give", "take", "fall")):
        a, b = contrast(y[task])
        for name in ["path_team", "path_own"]:
            l, m = contrast(p[name][:, k])
            rows.append(
                dict(
                    test="contrast",
                    scope="mixed",
                    task=task,
                    model=name,
                    n=len(a),
                    rate=a.mean(),
                    baseline=b.mean(),
                    estimate=(l - m).mean(),
                    **ci(a - b - l + m),
                )
            )
    # Outcomes, no future features. Cases without both snapshots are
    # separately audited to quantify persistence versus follow-up.
    for task, label in [("give", y["give"]), ("take", y["take"])]:
        for scope, mask in {
            "all": label,
            "full": label & t["full"],
            "step": label & pulse,
            "quiet": label & ~pulse,
            "lane": label & t["cover"],
            "other": label & ~t["cover"],
        }.items():
            advantage = (t["margin"] if task == "give" else -t["margin"])[mask]
            has = (advantage > 0).all(1)
            lost = (advantage < 0).all(1)
            won = y["won"][mask]
            rows.append(
                dict(
                    test="observed",
                    scope=scope,
                    task=task,
                    n=mask.sum(),
                    events=has.sum(),
                    rate=has.mean(),
                    baseline=lost.mean(),
                    lead=np.median(t["lag"][mask]) / 64,
                    win=won.mean(),
                    dead=t["dead"][mask].mean(),
                    first=(advantage[:, 0] > 0).sum(),
                    changed=((advantage[:, 0] > 0) & (advantage[:, 1] <= 0)).sum(),
                    **bootstrap(d, r[mask])(has * 1.0 - lost),
                )
            )
    # Sensitivity of primary and own vs shared under alternative weighting.
    for name, ref in [("cover", "state"), ("path_own", "path_team")]:
        for k, task in enumerate(("hold", "give")):
            err = (p[ref][:, k] - y[task]) ** 2 - (p[name][:, k] - y[task]) ** 2
            for clan, code in [("series", d.series.to_numpy()[r]), ("map", d["map"].to_numpy()[r])]:
                _, code = np.unique(code, return_inverse=True)
                omit = (err.sum() - np.bincount(code, err)) / (len(err) - np.bincount(code))
                rows.append(
                    dict(
                        test="omit",
                        scope=clan,
                        task=task,
                        model=name,
                        ref=ref,
                        n=len(omit),
                        gain=err.mean(),
                        low=omit.min(),
                        high=omit.max(),
                        improved=(omit > 0).sum(),
                    )
                )
            _, first, code = np.unique(seq, return_index=True, return_inverse=True)
            avg = np.bincount(code, err) / np.bincount(code)
            rows.append(
                dict(
                    test="weighted",
                    scope="round",
                    task=task,
                    model=name,
                    ref=ref,
                    n=len(avg),
                    **bootstrap(d, r[first])(avg),
                )
            )


def run():
    d, h = development()[:2]
    t, u, x, f, _ = build(d, h)
    y = outcomes(d, t, u)
    print("support", {k: v.sum() for k, v in y.items()})
    z, forms = design(d, h, t, x, f)
    rows = []
    p = fit(d, t["r"], z, np.column_stack(list(y.values())), forms)
    evaluate(d, t, u, y, p, rows)
    pred, common, individual = conversion(d, h, t, y, z, forms, rows)
    logistic(d, t["r"], common, individual, y, pred)
    strength(d, t, u, y, {**p, **pred}, rows)
    audit(d, t, y, {**p, **pred}, rows)
    pd.DataFrame(rows).to_csv(OUT / "kauriview.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    run()
