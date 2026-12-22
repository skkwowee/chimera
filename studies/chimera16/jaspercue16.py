"""Jasper. Can a team recognize when its potential helpers are threatened?

Development only. Forecast at tick +16 on Ilmenite's nonlethal preplant
injuries. Keep every live helper where two or more remain and no one
has died since the injury through decision. Do not select by future or
by which helper looks best to a spectator. Full histories from friendly
players are assumed shared. A cue is an approximate anonymous screen
flag or sound report. No enemy identity, coordinates, direction of
enemy gaze, event credit for damage dealt, or match identifiers enter
friendly models. The cue simulator uses historical demo poses only
through decision. It cannot establish perception, intent or causation.

Primary fixed before scoring. On each eligible helper predict exposure
to a DIFFERENT opponent from the original shooter at decision. Use
Ilmenite's spectator label, maximum enemy pressure weight above .1.
This proxy discounts angular error, range, adverse readiness, obstructions,
smoke and flashes. It is not a record of actual targeting. Compare
strict helper Brier of Cues vs Motion. No test helper is chosen by
spectator pressure. Other tests are exploratory. Equal vote per eligible
helper on pressure and one per injury on team events. Strict refits exclude
teams, event and map. Teams excludes teams and event. Map holds out a map.
Intervals resample series with fixed predictions. Panels overlap.

Motion includes only friendly poses, resources, HP changes, gun and step
events, time, public counts and Feldspar's 40 static probes on the wound
player's original yaw. Cues adds current and prior anonymous observations.
Salal and Garnet estimate potential screens by wall, approximate smoke,
flash, scope and field of view. Use a flag that any opposing player could
be on screen. Assume anonymous step or gun sectors up to 1100 or 2000
units, masked by nearby teammate activity in the same channel in each
8-tick bin. No actual sound level, walls or communications are known.
Never use which person was on screen. Shift rotates helper reports among
living teammates. Old repeats earlier reports and freezes screen at
impact. Sight omits sound, Sound omits sight, Gun and Step omit the
other sound channel. Timing retains sound incidence only. Rotate turns
sectors one quadrant. Preserve the victim's own reports in Shift.

An exploratory check after the primary test uses the same potential
screen, reduced to five anonymous angular strips (yaw boundaries
-25,-7,7,25 degrees) and a multiple-contact flag. Strips uses count,
centrality and turn interactions. Sectors also checks whether any of
the 40 hypothetical points is consistent with the helper and victim's
occupied strips, without opponent matching. Mirrored reverses left and
right for that consistency test. No sound enters these three models.

Team forecasts cover the NEXT 128 ticks through earlier round end.
Rescue is an ally killing the attacker by gun with both rescuer and
victim surviving. Trade is the shooter killing the victim by gun,
then a surviving helper killing the shooter by gun. Double is a victim
and helper both lost to enemy guns with the shooter surviving. Other
contains everything else. Joint is the summed Brier over these four.
All models marginalize three possible outcomes for the victim (live,
gun death by shooter, any other death). Role labels are used only on
training clocks. Auxiliary outcomes use Ilmenite labels. Help_live is
an ally dealing gun HP to the shooter before another incoming gun hit
or death for the victim, with that victim surviving. Outside requires
victim and helper gun deaths, the latter to another opponent.

The nominated ally is chosen from the friendly probe scores and own
activity only. The pressure transfer model uses supervised probabilities
of a helper being aligned on the shooter, exposed to that shooter or
a second enemy, or both aligned and exposed. Learn these for each
hypothetical victim outcome using only its training examples. Include
the actual flags in training team regressions, then replace these flags
with predicted rates BEFORE clipping the held linear forecasts. Oracle
reveals the current flags at test for a spectator diagnostic only. Peer
moves inferred roles among allies. All estimates include every eligible
clock, including simultaneous attempts and short rounds. First alert per
round at each threshold. The current pressure task has no lead. Loss
on pressure calls counts the alerted helper killed by a different enemy
gun in the next two seconds. Any_loss includes kills by the original
shooter. Lead on these audit rows is to that different enemy's kill.
Screen and hidden groups use the current anonymous on-screen flag.
Helper score Loss covers opposing gun deaths, Outside only those from
an opponent other than the shooter. First denotes no personal gunfire
during the previous 32 ticks. Unhurt means no HP taken in 16 ticks.
Times in examples are offsets from impact.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, dist, norm
from feldsparcue16 import BEARING, REACH
from garnetcue16 import stats
from history16 import OUT
from ilmenitecue16 import joint, load, state
from peonycue16 import slot
from varisciteview16 import ridge

VARIANTS = (
    "motion",
    "cues",
    "sight",
    "sound",
    "shift",
    "old",
    "gun",
    "step",
    "timing",
    "rotate",
    "sectors",
    "mirrored",
    "strips",
)


def bucket(yaw):
    return np.searchsorted([-25, -7, 7, 25], yaw)


def render(t, z):
    # Anonymous visual strips. Only locations passing the nominal
    # scope, flash, wall and smoke test may contribute.
    x = t["state"][:, :, -1]
    visible = t["geo"][:, -1, :5, 5:, 3].astype(bool)
    np.testing.assert_array_equal(visible.any(2), z["screen"])
    row, i, j = np.where(visible)
    diff = x[row, j + 5, :2] - x[row, i, :2]
    yaw = (angle(diff) - x[row, i, 3] + 180) % 360 - 180
    b = np.zeros((len(x), 5, 6), bool)
    b[row, i, bucket(yaw)] = True
    b[:, :, 5] = visible.sum(2) >= 2
    return b


def read():
    t = load()
    # All arrays outside this explicit list provide NO predictor inputs.
    z = {}
    for file, fields in (
        ("garnetbank", ["team", "actor", "panels", "profile", "peer", "live"]),
        ("garnetsense", ["notes", "screen"]),
        ("hematitebank", ["history"]),
    ):
        with np.load(OUT / f"{file}-local.npz") as f:
            ix = np.where(f["age"] == 16)[0] if "age" in f else slice(None)
            for key in ("r", "tick", "v"):
                np.testing.assert_array_equal(t[key], f[key][ix])
            for key in fields:
                z[key] = f[key][ix]
    np.testing.assert_array_equal(z["live"], t["ok"])
    z["bands"] = render(t, z)
    z["past"] = z.pop("history")[:, :, :2]
    z["damage"] = t["damage"]
    z["x"] = t["state"][:, :5].copy()
    z["v"] = t["v"] % 5
    z["fire"] = t["now"][:, 6]
    z["incoming"] = t["now"][:, 4]
    # Spectator targets isolated from inputs, including the strongest
    # off-duel threat for each helper and its own view of the source.
    measured = state(t, 5)
    earlier = state(t, 3)
    idx = np.where(t["ok"])
    np.testing.assert_array_equal(idx[0], t["g"])
    np.testing.assert_array_equal(idx[1], t["person"] % 5)
    t["idx"] = idx
    ready = measured["weight"][idx] > 0.25
    marked = measured["pressure"][idx] > 0.1
    main = measured["back"][idx] > 0.1
    other = earlier["pressure"][idx] > 0.1
    hit = t["assist"][idx] < 999
    t["truth"] = dict(
        marked=marked,
        ready=ready,
        source=main,
        pinned=marked & ready,
        free=ready & ~marked,
        new=marked & ~other,
        hit=hit,
    )
    helper_killer = t["killer_by"][idx[0], t["person"]]
    t["truth"].update(outside=(helper_killer >= 0) & (helper_killer != t["k"][idx[0]]), loss=helper_killer >= 0)
    t["rival"] = measured["rival"][idx].argmax(1) + 5 * (t["k"][idx[0]] // 5)
    t["valid"] = t["use"][idx[0]]
    print("helpers", t["valid"].sum(), {k: v[t["valid"]].sum().item() for k, v in t["truth"].items()}, flush=True)
    return t, z


def common(z):
    g, slot_id = np.where(z["live"])
    row = np.arange(len(z["live"]))
    team = z["team"].astype(float)
    actor = z["actor"][g, slot_id].astype(float)
    start = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    x = z["x"][g, slot_id]
    pre, inj, mid, now = x[:, 1], x[:, 3], x[:, 4], x[:, 5]
    v = z["x"][row, z["v"], -1]
    theta = angle(v[g, :3] - now[:, :3])
    turn = dist(now[:, 3], inj[:, 3])
    d1 = norm(now[:, :2] - mid[:, :2])
    d0 = norm(mid[:, :2] - inj[:, :2])
    near = np.exp(-norm(now[:, :3] - v[g, :3]) / 550)
    # Aim overlap with the injured actor in 40 hypothetical sectors.
    probes = z["panels"][g, slot_id]
    joint = probes[:, :, 4]
    ally = joint * z["profile"][g, :, 1]
    line = joint.max(1)
    co = ally.max(1)
    concordance = np.c_[
        joint.mean(1),
        line,
        co,
        probes[:, :, 3].mean(1),
        ally.mean(1),
        near * line,
        (probes[:, :, 9].clip(min=0) * z["profile"][g, :, 1]).max(1),
    ]
    delta = np.c_[
        d0 / 20,
        d1 / 20,
        (d0 - d1) / 20,
        dist(now[:, 3], mid[:, 3]) / 45,
        turn / 60,
        dist(inj[:, 3], pre[:, 3]) / 60,
        (inj[:, 5] - now[:, 5]) / 75,
        (mid[:, 5] - now[:, 5]) / 75,
    ]
    own = np.c_[actor, concordance, delta]
    # No eligibility by cue or hidden score. Rank before injecting cues.
    score = 0.4 * co + 0.3 * line + 0.2 * near + 0.1 * z["fire"]
    best = np.minimum.reduceat(
        np.where(score == np.maximum.reduceat(score, start)[g], np.arange(len(g)), len(g)), start
    )
    return dict(
        g=g,
        slot=slot_id,
        peer=z["peer"][g, slot_id],
        first=start,
        best=best,
        common=np.c_[team, z["damage"]],
        own=own,
        co=co,
        line=line,
        near=near,
        turn=turn,
        fire=z["fire"],
        hurt=z["incoming"] > 0,
        theta=theta,
    )


def sectors(z, h, key, screen):
    g = h["g"]
    j = h["slot"]
    n = len(z["v"])
    row = np.arange(n)
    v = z["v"]
    b = z["bands"]
    observe = b[g, j]
    central = observe[:, 2]
    features = np.c_[
        central,
        observe[:, 5],
        observe[:, 1] | observe[:, 3],
        central * h["co"],
        central * h["fire"],
        central * h["near"],
        central * h["turn"] / 60,
    ]
    victim = np.c_[b[row, v, 2], b[row, v, 5], b[row, v, 1] | b[row, v, 3]]
    if key == "strips":
        return features, victim
    impact = z["x"][row, v, 3]
    radians = np.deg2rad(impact[:, 3, None] + BEARING)
    points = impact[:, None, :2] + np.stack((np.cos(radians), np.sin(radians)), axis=-1) * REACH[None, :, None]

    def match(pose, guess, bag):
        sector = bucket((angle(guess - pose[:, None, :2]) - pose[:, 3, None] + 180) % 360 - 180)
        if key == "mirrored":
            sector = 4 - sector
        return bag[np.arange(len(bag))[:, None], sector]

    peer = match(z["x"][g, j, -1], points[g], observe)
    own = match(z["x"][row, v, -1], points, b[row, v])
    potential = z["panels"][g, j, :, 2] * z["profile"][g, :, 0]
    lines = peer * potential
    shared = lines * own[g]
    look = z["profile"][g, :, 1]
    core = shared.max(1)
    features = np.c_[
        features,
        core,
        shared.mean(1),
        lines.max(1),
        lines.mean(1),
        (lines * look).max(1),
        (lines * look).mean(1),
        core * h["fire"],
        core * h["near"],
        screen[:, 2] * (1 - lines.max(1)),
        screen[:, 2] * z["screen"][g, v[g]] * (1 - core),
    ]
    return features, victim


def sensor(z, h, key):
    g, j = h["g"], h["slot"]
    ids = np.arange(len(z["v"]))
    if key == "motion":
        return np.empty((len(g), 0)), np.empty((len(ids), 0))
    notes = z["notes"].copy()
    on = np.concatenate([z["past"], z["screen"][:, :, None]], axis=-1).astype(float)
    if key == "old":
        notes[:] = notes[:, :, :, [2, 3, 2, 3]]
        on[:] = on[:, :, :1]
    if key == "shift":
        notes[g, j] = notes[g, h["peer"]]
        on[g, j] = on[g, h["peer"]]
    if key in ("sight", "gun"):
        notes[:, :, 0] = False
    if key in ("sight", "step"):
        notes[:, :, 1] = False
    if key == "sound":
        on[:] = 0
    if key == "rotate":
        notes = np.roll(notes, 1, axis=-1)
    # Safety check. All sectors are anonymous and no identities from
    # the event history or screen-proxy builder are retained.
    heard = notes.any(-1).reshape(len(ids), 5, -1)
    screen = on[g, j]
    current = screen[:, 2]
    a = np.c_[
        screen,
        current * (1 - screen[:, 0]),
        screen[:, 0] * (1 - current),
        screen[:, 1] * current,
        current * h["co"],
        current * h["near"],
        current * h["fire"],
        current * h["hurt"],
        current * h["line"],
        current * h["turn"] / 60,
    ]
    b = np.c_[on[ids, z["v"]]]
    if key == "sight":
        return a, b
    if key in ("strips", "sectors", "mirrored"):
        extra, v = sectors(z, h, key, screen)
        return np.c_[a, extra], np.c_[b, v]
    # Compare signed turn since start of a bin to a reported sector.
    # Noise disagreement around a second listener can be informative
    # even if a pair of reports did not correspond to the same sound.
    reports = notes[g, j]
    a = np.c_[a, heard[g, j]]
    b = np.c_[b, heard[ids, z["v"]]]
    if key == "timing":
        return a, b
    latest = z["x"][g, j, -1, 3]
    yaw = z["x"][g, j][:, [4, 3, 2, 1], 3, None]
    head = yaw + np.arange(4) * 90
    aligned = np.exp(-dist(head, latest[:, None, None]) / 45)
    other = dist(head, h["theta"][:, None, None]) > 85
    for k in (0, 1):
        live = reports[:, k]
        aimed = (aligned * live).max((1, 2))
        back = live[:, :, 1:].any((1, 2))
        far = (other & live).any((1, 2))
        varied = live.any(1).sum(1) >= 2
        swing = ((aligned - 1.0 * (np.arange(4) == 0)) * live).max((1, 2))
        earlier = live[:, 2:].any((1, 2))
        fresh = live[:, :2].any((1, 2))
        a = np.c_[
            a,
            aimed,
            back,
            far,
            varied,
            swing,
            fresh * ~earlier,
            current * aimed,
            current * back,
            current * far,
            current * varied,
            h["co"] * back,
            h["co"] * varied,
            h["fire"] * back,
        ]
    return a, b


def formulas(z, h, key):
    g = h["g"]
    extra, victim = sensor(z, h, key)
    team = np.c_[h["common"], victim]
    personal = np.c_[h["own"], extra]
    start = h["first"]
    # Compact mean extras for all helpers, in addition to the leading
    # person and channelwise maxima. Fixed slices do not use outcomes.
    peak = np.maximum.reduceat(personal, start, axis=0)
    mean = np.add.reduceat(personal[:, :22], start, axis=0) / z["live"].sum(1)[:, None]
    lead = personal[h["best"]]
    chosen = np.c_[personal, team[g]]
    return np.c_[np.ones(len(g)), chosen], np.c_[team, lead, peak, mean]


def regular(t, features, y, m, actors=False):
    group = t["group"][t["g"]] if actors else t["group"]
    assert np.isfinite(features).all()
    return ridge(features, y, m, group, t["folds"], 60, True)


def point(t, h, cue, rows, name):
    g = t["g"]
    chosen = np.zeros(len(g), bool)
    chosen[h["best"]] = True
    truth = t["truth"]
    y = np.column_stack(list(truth.values())).astype(float)
    for s in t["folds"]:
        for model, ref in [
            ("cues", "motion"),
            ("cues", "shift"),
            ("cues", "old"),
            ("cues", "sight"),
            ("cues", "sound"),
            ("cues", "gun"),
            ("cues", "step"),
            ("cues", "timing"),
            ("cues", "rotate"),
            ("sound", "motion"),
            ("sight", "motion"),
            ("gun", "sight"),
            ("sectors", "motion"),
            ("sectors", "sight"),
            ("sectors", "strips"),
            ("sectors", "mirrored"),
        ]:
            if model not in cue or ref not in cue:
                continue
            for j, task in enumerate(truth):
                if task not in ("marked", "ready", "pinned", "new", "hit", "loss", "outside") or (
                    s != "strict" and task != "marked"
                ):
                    continue
                a = cue[model][s][:, j]
                b = cue[ref][s][:, j]
                scopes = {"all": t["valid"]}
                if task == "marked" and ref in ("motion", "sight", "shift") and s == "strict":
                    scopes.update(
                        lead=t["valid"] & chosen,
                        unhurt=t["valid"] & ~h["hurt"],
                        unseen=t["valid"] & ~name,
                        first=t["valid"] & ~(h["fire"] > 0),
                    )
                old = (y[:, j] - b) ** 2
                loss = (y[:, j] - a) ** 2
                for tag, mask in scopes.items():
                    gain = (old - loss)[mask]
                    rows.append(
                        dict(
                            unit="helper",
                            scope=tag,
                            task=task,
                            split=s,
                            model=model,
                            ref=ref,
                            n=mask.sum(),
                            events=y[mask, j].sum(),
                            expected=a[mask].sum(),
                            gain=gain.mean(),
                            score=loss[mask].mean(),
                            old=old[mask].mean(),
                            **stats(t["frame"].iloc[g[mask]], gain),
                        )
                    )
    risk = cue["cues"]["strict"][:, 0]
    for cutoff in (0.1, 0.2, 0.4, 0.6):
        order = np.lexsort((-risk, t["tick"][g], t["r"][g]))
        q = order[t["valid"][order] & (risk[order] >= cutoff)]
        q = q[np.unique(t["r"][g[q]], return_index=True)[1]]
        if not len(q):
            continue
        rows.append(
            dict(
                unit="helper",
                scope="call",
                task="marked",
                split="strict",
                model="cues",
                cut=cutoff,
                n=len(q),
                events=truth["marked"][q].sum(),
                expected=risk[q].sum(),
                unseen=(~name[q]).sum(),
                unseen_events=truth["marked"][q[~name[q]]].sum(),
                unhurt=(~h["hurt"][q]).sum(),
                unhurt_events=truth["marked"][q[~h["hurt"][q]]].sum(),
            )
        )


def compress(t, h, roles):
    # Only affine functions of the selected latent actor flags. Do not
    # turn a noisy orientation estimate into an exact enemy prediction.
    first = h["first"]
    leader = h["best"]
    a = roles[:, :5]
    return np.c_[
        a[leader],
        np.add.reduceat(a, first, axis=0),
        np.add.reduceat(a * h["co"][:, None], first, axis=0),
        np.add.reduceat(a * h["fire"][:, None], first, axis=0),
        np.add.reduceat(a * h["near"][:, None], first, axis=0),
    ]


def alternatives(t, h, x, actor, y, flags, m):
    # Held estimates of pressure and alignment under each possible
    # branch. Fit flag models using only those branch examples inside
    # the training partition. Oracle is explicitly spectator-only.
    group = t["group"]
    estimate = regular(t, actor, flags, m[t["g"]], True)
    actual = compress(t, h, flags)
    d = x.shape[1]
    block = np.c_[x, actual]
    dim = block.shape[1]
    train = np.flatnonzero(m)
    train = train[np.argsort(group[train], kind="stable")]
    pieces = np.split(train, np.searchsorted(group[train], np.arange(1, group.max() + 1)))
    xx = np.stack([block[q].T @ block[q] for q in pieces])
    xy = np.stack([block[q].T @ y[q] for q in pieces])
    penalty = np.eye(dim) * 60
    penalty[0, 0] = 0
    output = {}
    for s, f in t["folds"].items():
        post = estimate[s].clip(0, 1)
        latent = dict(transfer=compress(t, h, post), peer=compress(t, h, post[t["wrong"]]), oracle=actual)
        out = {label: np.zeros_like(y) for label in latent}
        for tr, te in f:
            weight = np.linalg.solve(xx[tr].sum(0) + penalty, xy[tr].sum(0))
            k = te[group]
            core = x[k] @ weight[:d]
            for name, z in latent.items():
                out[name][k] = core + z[k] @ weight[d:]
        output[s] = out
    return output


def simplex(z):
    a = z.clip(0, 1)
    a[:, :3] /= a[:, :3].sum(1, keepdims=True).clip(min=1)
    return a


def forecasts(t, z, h):
    truth = np.column_stack(list(t["truth"].values())).astype(float)
    y = np.column_stack(list(t["target"].values())).astype(float)
    stages = np.eye(3)[t["stage"]]
    records = {}
    pressure = {}
    for key in VARIANTS:
        actor, team = formulas(z, h, key)
        estimate = regular(t, actor, truth, t["valid"], True)
        pressure[key] = {s: p.clip(0, 1) for s, p in estimate.items()}
        if key not in ("cues", "motion", "sight", "shift", "old", "sound", "sectors", "strips", "mirrored"):
            continue
        # Start from probabilities of each possible future victim role.
        mass = regular(t, team, stages, t["use"])
        predictions = {}
        for s, p in mass.items():
            p = p.clip(0.0001, 1)
            mass[s] = p / p.sum(1, keepdims=True)
        for slot_id in range(3):
            m = t["use"] & (t["stage"] == slot_id)
            pricing = regular(t, team, y, m)
            if key == "cues":
                variants = alternatives(t, h, team, actor, y, truth[:, :5], m)
            for s in t["folds"]:
                laws = {key: pricing[s]}
                if key == "cues":
                    laws.update(variants[s])
                for model, q in laws.items():
                    if (s, model) not in predictions:
                        predictions[s, model] = np.zeros_like(y)
                    predictions[s, model] += mass[s][:, slot_id, None] * simplex(q)
        records.update(predictions)
        print(
            key,
            actor.shape,
            team.shape,
            "strict joint",
            np.round(((joint(predictions["strict", key]) - joint(y))[t["use"]] ** 2).sum(1).mean(), 6),
            flush=True,
        )
    return records, pressure


def team_scores(t, b, rows):
    names = list(t["target"])
    y = np.column_stack(list(t["target"].values())).astype(float)
    m = t["use"]
    checks = [
        ("cues", "motion"),
        ("cues", "sight"),
        ("cues", "sound"),
        ("cues", "old"),
        ("cues", "shift"),
        ("transfer", "cues"),
        ("transfer", "motion"),
        ("transfer", "peer"),
        ("oracle", "transfer"),
        ("oracle", "cues"),
        ("sight", "motion"),
        ("sectors", "motion"),
        ("sectors", "sight"),
        ("sectors", "mirrored"),
        ("sectors", "strips"),
    ]
    for s in t["folds"]:
        for a, c in checks:
            p = b[s, a]
            q = b[s, c]
            for j, task in enumerate([*names, "joint"]):
                if task == "joint":
                    old = ((joint(y) - joint(q)) ** 2).sum(1)
                    loss = ((joint(y) - joint(p)) ** 2).sum(1)
                    target = y[:, :3].sum(1)
                    forecast = p[:, :3].sum(1)
                else:
                    old = (y[:, j] - q[:, j]) ** 2
                    loss = (y[:, j] - p[:, j]) ** 2
                    target = y[:, j]
                    forecast = p[:, j]
                gain = (old - loss)[m]
                rows.append(
                    dict(
                        unit="team",
                        scope="all",
                        split=s,
                        task=task,
                        model=a,
                        ref=c,
                        n=m.sum(),
                        events=target[m].sum(),
                        expected=forecast[m].sum(),
                        gain=gain.mean(),
                        old=old[m].mean(),
                        score=loss[m].mean(),
                        **stats(t["frame"].iloc[m], gain),
                    )
                )
        if s == "strict":
            for name in ("cues", "motion", "transfer", "sight", "sectors"):
                for j, task in enumerate(names[:3]):
                    pred = b[s, name][:, j]
                    for cut in (0.10, 0.2, 0.35):
                        order = np.lexsort((-pred, t["tick"], t["r"]))
                        chosen = order[m[order] & (pred[order] >= cut)]
                        q = chosen[np.unique(t["r"][chosen], return_index=True)[1]]
                        if not len(q):
                            continue
                        hit = q[t["target"][task][q]]
                        lag = t["lead"][task][hit] - 16
                        rows.append(
                            dict(
                                unit="team",
                                scope="call",
                                split=s,
                                task=task,
                                model=name,
                                cut=cut,
                                n=len(q),
                                events=len(hit),
                                expected=pred[q].sum(),
                                lead=np.median(lag) / 64 if len(lag) else np.nan,
                                delayed=(lag >= 64).sum(),
                            )
                        )


def costs(t, marks, h, on, rows):
    g = t["g"]
    suspect = t["person"]
    fall = t["kills_by"][g, suspect]
    source = t["killer_by"][g, suspect]
    outside = (source >= 0) & (source != t["k"][g])
    lead = fall - 16
    assert (lead[outside] > 0).all()
    for key in ("motion", "sight", "cues", "sectors"):
        p = marks[key]["strict"][:, 0]
        for cut in (0.1, 0.2, 0.4):
            order = np.lexsort((-p, t["tick"][g], t["r"][g]))
            q = order[t["valid"][order] & (p[order] >= cut)]
            k = q[np.unique(t["r"][g[q]], return_index=True)[1]]
            if not len(k):
                continue
            hits = k[outside[k]]
            rows.append(
                dict(
                    unit="audit",
                    scope="risk_call",
                    task="marked",
                    model=key,
                    split="strict",
                    cut=cut,
                    n=len(k),
                    events=t["truth"]["marked"][k].sum(),
                    expected=p[k].sum(),
                    unhurt=(~h["hurt"][k]).sum(),
                    unseen=(~on[k]).sum(),
                    loss=len(hits),
                    lead=np.median(lead[hits]) / 64 if len(hits) else np.nan,
                    delayed=(lead[hits] >= 64).sum(),
                    any_loss=(fall[k] < 999).sum(),
                    double=t["target"]["double"][g[k]].sum(),
                    save=t["target"]["rescue"][g[k]].sum(),
                    trade=t["target"]["trade"][g[k]].sum(),
                )
            )
        for scope, a in [("screen", on), ("hidden", ~on)]:
            mask = t["valid"] & a
            y = t["truth"]["marked"][mask]
            rows.append(
                dict(
                    unit="audit",
                    scope=scope,
                    task="marked",
                    model=key,
                    split="strict",
                    n=mask.sum(),
                    events=y.sum(),
                    expected=p[mask].sum(),
                    unhurt=(~h["hurt"][mask]).sum(),
                    loss=outside[mask].sum(),
                    score=((p[mask] - y) ** 2).mean(),
                    any_loss=(fall[mask] < 999).sum(),
                )
            )


def examples(t, z, h, b, marks):
    g, j = t["idx"]
    p = marks["cues"]["strict"][:, 0]
    known = t["truth"]["marked"]
    predicted = b["strict", "transfer"]
    active = t["valid"]
    for key, condition, priority in [
        ("found", known & ~h["hurt"] & t["target"]["double"][g], p),
        ("miss", ~known, p),
        ("blind", known & ~z["screen"][g, j] & t["target"]["double"][g], -p),
        ("rescue", t["target"]["rescue"][g] & (t["person"] == t["helper_id"][g]), predicted[g, 0]),
    ]:
        ok = np.flatnonzero(condition & active)
        if not len(ok):
            continue
        u = ok[priority[ok].argmax()]
        i = g[u]
        frame = t["frame"].iloc[i]
        print(
            key,
            frame.demo,
            frame["round"],
            t["r"][i],
            t["tick"][i],
            "victim shooter ally rival",
            slot(t["v"][i]),
            slot(t["k"][i]),
            slot(t["person"][u]),
            slot(t["rival"][u]) if known[u] else "-",
            "screen hurt",
            int(z["screen"][i, j[u]]),
            int(h["hurt"][u]),
            "pred pressure",
            round(p[u], 4),
            "sector",
            round(marks["sectors"]["strict"][u, 0], 4),
            "rescue trade double",
            predicted[i, :3].round(4),
            "death helped allyloss",
            t["fatal"][i],
            t["helper"][i],
            t["loss"][i],
            flush=True,
        )


def main():
    t, z = read()
    h = common(z)
    b, marks = forecasts(t, z, h)
    rows = []
    point(t, h, marks, rows, z["screen"][t["idx"]])
    team_scores(t, b, rows)
    costs(t, marks, h, z["screen"][t["idx"]], rows)
    examples(t, z, h, b, marks)
    pd.DataFrame(rows).to_csv(OUT / "jaspercue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
