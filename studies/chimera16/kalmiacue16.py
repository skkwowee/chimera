"""Kalmia. Who takes first T gun damage after the defuse starts?

Development only. At the end of each plant's first live defuse-flag
tick with at least one T alive, predict first opposing T firearm HP
damage over the next 128 ticks. Three outcomes: the player who started
defusing, another CT, or neither (including cross-role ties). Retain
early releases, short holds, later deaths and round endings. A covering
CT here means any other living CT, regardless of what they intended.
No event from the future chooses a candidate or enters a forecast.

Primary is strict summed three-state Brier, Full versus Cues, at those
starts. Learn from starts plus regular two-second postplant pauses prior
to any defuse with a CT within 450 units. At these extra training pauses
the focal CT is nearest the bomb. Always retain the onset indicator.
At each test exclude the same event, both teams and map. Fit whether
any role wins the first hit, then which, with the focal role certain
given a hit if no other CT lives. Training-only standardization and
ridge logistic fits. Series intervals hold forecasts fixed. Positive gain
reduces loss. Secondary tests are exploratory, especially small splits.

Cues uses counts, HP, spacing, time, movement and recent footsteps,
gunfire and damage. Full adds actual sight estimates, aim and projected
exposure for all living Ts versus both defender roles. Probe 125-unit
yaw sidesteps both ways and half-second continuation of the last quarter
second of XY motion, stopping at head or torso collisions. Freeze CTs,
stance, aim and contemporary smoke centers. Assess whether a CT already
faces the same hypothetical peek from which a T can hit the defuser.
Old uses pose and matching smoke from a second earlier. Back substitutes
reverse motion for continuation. Open removes smoke only. Net uses
geometry without the firearm or step terms. Delayed shifts cues back one
second. Swap permutes extra covering sight among live T players.
The full-tick poses have no exact flash, scope or ammo state. Estimated
rays, discharges and emitted steps do not establish who heard what,
why a flag ended, or that a movement was possible in play.

During includes damage if the defuse flag was set continuously through
the preceding tick, including a hit on the first unflagged tick. Hold
is at most 129 sampled ticks here. Released means the defuser is alive
at first flag-off by +128 without completing defuse. Death uses logged
death ticks, never mere flag changes. No harm during the attempt does
not imply safety after the release. Hit estimates and examples concern
spectator replays only. The secondary release fit uses first starts
only. The contrast table compares starts without a static line to the
defuser, grouped by whether a projected line opens. Score and prior_score
there are subgroup means, gain is a raw rate difference, and residuals
subtract held Cues estimates. Before_shot covers release strictly before
any post-onset T discharge, including no such shot in the window.
Posture rows are retrospective. Through +128 or the tick immediately
before first defuser damage, count openings from actual poses vs moving
only one endpoint with onset smoke fixed. Hits counts any visible line,
during restricts to before release, shooter is an observed later damaging
T with a line and same_actor credits the original projected T. Lead there
means seconds since onset to the first estimated line. Reaction_gap
is time from first such line observed on the eventual named shooter
to damage. Unique records only one T with a projected opportunity.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from exactbridge16 import partners
from fuseclock16 import rounds
from history16 import OUT, development
from quincecue16 import odds
from reticlepath16 import movement
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats


def anchors(d):
    with np.load(OUT / "fusekit-local.npz") as f:
        clocks = dict(zip(f["r"], f["clock"], strict=True))
    with np.load(OUT / "fusecover-events-local.npz") as f:
        assert len(f["done"]) == 83
        log = f["events"]
    samples = []
    for r, plant, bomb, x, e in rounds(d):
        gaps = np.flatnonzero((x == 0).all((1, 2)))
        assert (gaps > 0).all() and (np.diff(gaps) > 1).all()
        x[gaps] = x[gaps - 1]
        live = x[:, :, 0] > 0
        flag = live[:, 5:] & (x[:, 5:, 1] > 0)
        start = np.flatnonzero(flag.any(1)).min(initial=len(x))
        near = np.where(live[:, 5:], np.linalg.norm(x[:, 5:, 2:5] - bomb, axis=-1), np.inf)
        clocks_before = np.arange(128, start, 128)
        clocks_before = clocks_before[(near[clocks_before].min(1) <= 450) & live[clocks_before, :5].any(1)]
        if start < len(x) and live[start, :5].any():
            clocks_before = np.r_[clocks_before, start]
        if not len(clocks_before):
            continue
        at, i, j, gun, kind = log[log[:, 0] == r, 1:].T
        hit = (kind == 0) & (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hurt = np.zeros((len(x), 10), bool)
        hurt[at[hit], j[hit]] = True
        cue = np.stack([e[:, :, 4], e[:, :, 6], hurt], 2)
        for t in clocks_before:
            assert t >= 128
            onset = t == start
            ct = 5 + (flag[t].argmax() if onset else near[t].argmin())
            hold = int(np.cumprod(flag[t : t + 129, ct - 5]).sum()) if onset else 0
            released = bool(
                onset
                and hold <= 128
                and t + hold < len(x)
                and live[t + hold, ct]
                and not e[t : t + hold + 1, ct, 2].any()
            )
            dt = at - t
            future = (dt > 0) & (dt <= 128)

            def soon(test, dt=dt, future=future):
                return dt[test & future].min(initial=999)

            direct = hit & (i < 5) & (j == ct)
            side = hit & (i < 5) & (j != ct)
            danger = hit & (i >= 5) & (i != ct)
            focal = soon(direct)
            other = soon(side)
            first = min(focal, other)
            cut = soon(danger)
            role = 0 if other == focal else (1 if focal < other else 2)
            state = cue[t - 127 : t + 1].reshape(2, 64, 10, 3).any(1)
            links = np.zeros((2, 5, 5))
            for col, hi in enumerate((-64, 0)):
                used = hit & (dt > hi - 64) & (dt <= hi)
                links[col, np.minimum(i[used], j[used]), np.maximum(i[used], j[used]) - 5] = 1
            death = soon((kind == 1) & (j == ct))
            loss = soon((kind == 1) & (j == ct) & (i >= 0) & (i < 5) & (gun == 1))
            stopped = soon((kind == 1) & (i >= 5) & (i != ct) & (j < 5) & (j >= 0) & (gun == 1))
            who = np.unique(i[(dt == first) & (direct | side) & future])
            target = np.unique(j[(dt == first) & (direct | side) & future])
            shots = np.flatnonzero(e[t + 1 : t + 129, :5, 4].any(1))
            samples.append(
                dict(
                    r=r,
                    plant=plant,
                    t=t,
                    tick=plant + t,
                    clock=clocks[r] + t / 64,
                    onset=onset,
                    ct=ct,
                    bomb=bomb,
                    pose=x[t - np.array([80, 64, 16, 0])],
                    signal=state,
                    links=links,
                    first=first,
                    focal=focal,
                    other=other,
                    role=role,
                    intercept=cut,
                    cover_kill=stopped,
                    death=death,
                    loss=loss,
                    shooter=who[0] if len(who) == 1 else -1,
                    target=target[0] if len(target) == 1 else -1,
                    hold=hold,
                    released=released,
                    shot=shots.min(initial=998) + 1,
                    ct_win=1 - int(d.win.iloc[r]),
                )
            )
    z = {key: np.stack([v[key] for v in samples]) for key in samples[0]}
    q = z["onset"]
    assert q.sum() == len(np.unique(z["r"][q])) == 103
    with np.load(OUT / "fuseclock-local.npz") as f:
        k = np.searchsorted(f["r"], z["r"][q])
        np.testing.assert_array_equal(f["wait"][k], z["t"][q])
        np.testing.assert_array_equal(f["ct"][k], z["ct"][q])
    print("clocks", len(q), q.sum(), np.bincount(z["role"][q]), np.bincount(z["role"][~q]), flush=True)
    return z


def face(pos):
    yaw, pitch = np.deg2rad(pos[..., 5]), np.deg2rad(pos[..., 6])
    return np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], axis=-1)


def views(d, z):
    n = len(z["r"])
    sample = d.iloc[z["r"]].reset_index(drop=True)
    bank = [clouds(sample.assign(seconds=z["clock"] - lag)) for lag in (1, 0)]
    out = np.zeros((n, 2, 5, 5, 5, 4), float)
    live = z["pose"][:, -1, :, 0] > 0
    for name, k in sample.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        row, i, j = np.where(live[k, :5, None] & live[k, None, 5:])
        key = k[row]
        for t, frame in enumerate((1, 3)):
            now = z["pose"][k, frame]
            eye = now[..., 2:5].copy()
            torso = eye.copy()
            eye[..., 2] += 64 - 18 * now[..., 7]
            torso[..., 2] += 45 - 14 * now[..., 7]
            yaw = np.deg2rad(now[:, :5, 5])
            side = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=-1) * 31.25
            speed = (now[:, :5, 2:5] - z["pose"][k, frame - 1, :5, 2:5]) * 0.5
            speed[..., 2] = 0
            speed *= np.minimum(1, 31.25 / np.linalg.norm(speed, axis=-1, keepdims=True).clip(min=1))
            heading = face(now)
            for col, v in enumerate((np.zeros_like(speed), speed, -speed, side, -side)):
                v = v * live[k, :5, None]
                delta = list(movement(scene, eye[:, :5], torso[:, :5], v))[2][row, i] if col else 0
                a = eye[row, i] + delta
                b = eye[row, j + 5]
                midpoint = torso[row, j + 5]
                wall = clear(scene, a, b) | clear(scene, a, midpoint)
                cloud = obscured(bank[t], key, a, midpoint) & wall
                unit = b - a
                unit /= np.linalg.norm(unit, axis=-1, keepdims=True).clip(min=1)

                def quality(f, unit=unit):
                    return np.exp(-np.rad2deg(np.arccos((unit * f).sum(-1).clip(-1, 1))) / 18)

                out[key, t, col, i, j] = np.column_stack(
                    [wall, cloud, quality(heading[row, i]), quality(-heading[row, j + 5])]
                )
        del mesh, scene, tri
    return out


def feature_sets(z, g):
    n = len(z["r"])
    x = z["pose"][:, -1]
    lag = z["pose"][:, -2]
    living = x[:, :, 0] > 0
    ts = living[:, :5]
    cs = living[:, 5:]
    r = np.arange(n)
    actor = z["ct"]
    focus = np.arange(5) == actor[:, None] - 5
    assert (cs & focus).sum() == n
    aux = cs & ~focus
    good = ts[:, :, None] & cs[:, None]
    primary = good & focus[:, None]
    side = good & aux[:, None]

    def pool(v):
        return np.column_stack([(v * mask).max((1, 2)) for mask in (primary, side)])

    def group(v):
        return np.column_stack([(v[:, :5] * ts).max(1), v[r, actor], (v[:, 5:] * aux).max(1)])

    def distance(p):
        return np.linalg.norm(p[:, :5, None, 2:5] - p[:, None, 5:, 2:5], axis=3)

    gap = distance(x)
    approach = (distance(lag) - gap).clip(-125, 125)
    dist = np.linalg.norm(z["bomb"][:, None] - x[:, :, 2:5], axis=2)
    prox = np.exp(-gap / 500)
    speed = np.linalg.norm(x[..., 2:4] - lag[..., 2:4], axis=2)
    base = np.c_[
        z["onset"],
        z["t"] / 64,
        ts.sum(1),
        cs.sum(1),
        group(x[:, :, 0]),
        group(speed),
        group(np.exp(-dist / 400)),
        pool(prox),
        pool(approach + 125),
    ]

    def sounds(k):
        return np.c_[*[group(z["signal"][:, k, :, j]) for j in range(3)], pool(z["links"][:, k])]

    cues = sounds(1)
    old = sounds(0)

    def probes(t=1, smoke=True, reverse=False, swap=False):
        line = g[:, t, :, :, :, 0] > 0
        veil = g[:, t, :, :, :, 1] > 0
        free = (line & ~veil) if smoke else line
        pressure = free * g[:, t, :, :, :, 2]
        ret = free * g[:, t, :, :, :, 3]
        still = np.c_[pool(line[:, 0]), pool(free[:, 0]), pool(pressure[:, 0]), pool(ret[:, 0])]
        f = 2 if reverse else 1
        moving = np.c_[pool(free[:, f]), pool(pressure[:, f]), pool(ret[:, f])]
        lateral = np.c_[pool(free[:, 3:].any(1)), pool(pressure[:, 3:].max(1)), pool(ret[:, 3:].max(1))]
        # Does a second CT already face the exact line opened by this T?
        choose = np.array([0, f, 3, 4])
        focal = (free[:, choose] & primary[:, None]).any(3)
        guard = (ret[:, choose] * side[:, None]).max(3)
        if swap:
            active = np.sort(np.where(ts, np.arange(5), 5), 1)
            peer = active[r[:, None], ts.cumsum(1) % ts.sum(1, keepdims=True)]
            guard = np.take_along_axis(guard, peer[:, None], axis=2)
        defended = guard * focal
        spread = np.c_[defended[:, 0].max(1), defended.max((1, 2)), (focal * (1 - guard)).max((1, 2))]
        return still, moving, lateral, spread

    still, moving, lateral, shared = probes()
    both = np.c_[base, cues]
    choices = dict(
        full=np.c_[both, still, moving, lateral, shared],
        cues=both,
        near=base,
        static=np.c_[both, still],
        net=np.c_[base, still, moving, lateral, shared],
        delayed=np.c_[base, old, still, moving, lateral, shared],
        old=np.c_[both, *probes(t=0)],
        open=np.c_[both, *probes(smoke=False)],
        back=np.c_[both, *probes(reverse=True)],
        swap=np.c_[both, *probes(swap=True)],
        unlinked=np.c_[both, still, moving, lateral],
        focus=np.c_[both, still[:, ::2], moving[:, ::2], lateral[:, ::2]],
    )
    wall = g[:, 1, 0, :, :, 0] > 0
    veil = g[:, 1, 0, :, :, 1] > 0
    clean = wall & ~veil
    clear_d = (clean & primary).any((1, 2))
    clear_c = (clean & side).any((1, 2))
    anywhere = (
        (g[:, 1, :, :, :, 0][:, [0, 1, 3, 4]] > 0) & (g[:, 1, :, :, :, 1][:, [0, 1, 3, 4]] == 0) & primary[:, None]
    ).any((1, 2, 3))
    blocked = ((wall & veil) & primary).any((1, 2)) & ~clear_d
    sound = z["signal"][:, 1, :, 0] & living
    flags = dict(
        all=np.ones(n, bool),
        cover=aux.any(1),
        alone=~aux.any(1),
        clear_d=clear_d,
        only_d=clear_d & ~clear_c,
        only_c=~clear_d & clear_c,
        both=clear_d & clear_c,
        hidden=~clear_d & ~clear_c,
        smoke=blocked,
        stone=~clear_d & ~blocked,
        reachable=anywhere & ~clear_d,
        shut=~anywhere,
        screened=anywhere & (shared[:, 1] >= np.exp(-1)),
        exposed=anywhere & (shared[:, 1] < np.exp(-1)) & aux.any(1),
        shot=sound.any(1),
        quiet=~sound.any(1),
        stepped=z["signal"][r, 1, actor, 1],
        several=ts.sum(1) > 1,
    )
    return choices, flags


def train(d, z, fields, flags, split="strict"):
    # Prediction at first onset only. All regular clocks are training data.
    n = len(z["r"])
    target = z["role"]
    test = z["onset"]
    names = list(fields) if split == "strict" else ["full", "cues", "near", "static"]
    bank = {name: np.zeros((n, 3)) for name in names}
    mortality = {name: np.zeros(n) for name in names}
    folds = partners(d, z["r"], 0, "both", split != "teams_event")
    done = np.zeros(n, bool)
    for train, te in folds:
        te &= test
        if not te.any():
            continue
        assert not done[te].any()
        done |= te
        if split == "off":
            train = train & ~test
        if split == "onset":
            train = train & test
        direction = train & (target > 0) & flags["cover"]
        for name in names:
            data = fields[name]

            def model(fit, y, data=data, te=te):
                if fit.sum() < 2 or len(np.unique(y[fit])) < 2:
                    return np.full(te.sum(), (y[fit].sum() + 1) / (fit.sum() + 2))
                return odds(data, fit, te, y, penalty=60)

            any_hit = model(train, target > 0)
            whom = np.where(flags["cover"][te], model(direction, target == 1), 1)
            bank[name][te] = np.c_[1 - any_hit, any_hit * whom, any_hit * (1 - whom)]
            mortality[name][te] = model(train, z["death"] < 999)
    np.testing.assert_array_equal(done, test)
    return bank, mortality


def outcomes(z, flags, rows):
    hold = z["hold"]
    for tag, subset in flags.items():
        q = subset & z["onset"]
        if not q.any():
            continue
        direct = z["focal"] < 999
        other = z["other"] < 999
        alive = z["death"] == 999
        active = direct & (z["focal"] <= hold)
        rows.append(
            dict(
                task="audit",
                scope=tag,
                n=q.sum(),
                defuser=(z["role"][q] == 1).sum(),
                other=(z["role"][q] == 2).sum(),
                neither=(z["role"][q] == 0).sum(),
                tied=(direct[q] & (z["focal"][q] == z["other"][q])).sum(),
                shots=(z["shot"][q] < 999).sum(),
                hits=direct[q].sum(),
                cover_hits=other[q].sum(),
                held_hit=active[q].sum(),
                afterward=(direct[q] & ~active[q]).sum(),
                held_death=(z["death"][q] <= hold[q]).sum(),
                death=(~alive[q]).sum(),
                killed=(z["loss"][q] < 999).sum(),
                released=z["released"][q].sum(),
                two=(hold[q] > 128).sum(),
                release_after_hit=(z["released"][q] & active[q]).sum(),
                before_shot=(z["released"][q] & (hold[q] < z["shot"][q])).sum(),
                with_shot=(z["released"][q] & (hold[q] == z["shot"][q])).sum(),
                after_shot=(z["released"][q] & (hold[q] > z["shot"][q])).sum(),
                before_hurt=(z["released"][q] & (hold[q] < z["focal"][q]) & direct[q]).sum(),
                retake=z["ct_win"][q].sum(),
                intercept=(z["intercept"][q] < z["first"][q]).sum(),
                cover_kill=(z["cover_kill"][q] < 999).sum(),
                hold=np.median(hold[q]) / 64,
                lead=np.median(z["focal"][q & direct]) / 64 if (q & direct).any() else np.nan,
            )
        )


def evaluate(d, z, split, bank, dead, flags, rows):
    roles = np.eye(3)[z["role"]]
    tests = [
        ("three", roles, bank),
        ("defuser", roles[:, 1], {k: v[:, 1] for k, v in bank.items()}),
        ("other", roles[:, 2], {k: v[:, 2] for k, v in bank.items()}),
        ("death", (z["death"] < 999).astype(float), dead),
    ]
    for task, target, pred in tests:
        for key, ref in [("full", k) for k in pred if k != "full"] + [("static", "cues"), ("cues", "near")]:
            for tag, sample in flags.items():
                if tag != "all" and not (split == "strict" and task == "three" and key == "full" and ref == "cues"):
                    continue
                q = sample & z["onset"]
                if not q.any():
                    continue

                def loss(k, q=q, pred=pred, target=target):
                    return ((pred[k][q] - target[q]) ** 2).reshape(q.sum(), -1).sum(1)

                current = loss(key)
                prior = loss(ref)
                gain = prior - current
                rows.append(
                    dict(
                        task=task,
                        scope=tag,
                        split=split,
                        model=key,
                        ref=ref,
                        n=q.sum(),
                        score=current.mean(),
                        prior_score=prior.mean(),
                        gain=gain.mean(),
                        **stats(d.iloc[z["r"][q]], gain),
                    )
                )
                if task == "three" and tag == "all":
                    print(
                        split,
                        task,
                        key,
                        ref,
                        len(current),
                        round(prior.mean(), 5),
                        round(current.mean(), 5),
                        round(gain.mean(), 5),
                        round(rows[-1]["series_low"], 5),
                        round(rows[-1]["series_high"], 5),
                        flush=True,
                    )


def alerts(d, z, bank, mortality, flags, rows):
    for name in ("full", "cues", "static"):
        p = bank[name]
        for task, score, y, timing in [
            ("defuser", p[:, 1], z["role"] == 1, z["focal"]),
            ("other", p[:, 2], z["role"] == 2, z["other"]),
            ("death", mortality[name], z["death"] < 999, z["death"]),
        ]:
            for level in (0, 0.1, 0.2, 0.3, 0.4):
                q = z["onset"] & (score >= level)
                if not q.any():
                    continue
                good = q & y
                lag = timing[good] / 64
                rows.append(
                    dict(
                        task=task + "_alert",
                        model=name,
                        scope="first",
                        threshold=level,
                        n=q.sum(),
                        hits=good.sum(),
                        forecast=score[q].mean(),
                        rate=y[q].mean(),
                        lead=np.median(lag) if len(lag) else np.nan,
                        half=(lag >= 0.5).sum(),
                        second=(lag >= 1).sum(),
                        during=(timing[good] <= z["hold"][good]).sum(),
                        false=(q & ~y).sum(),
                    )
                )
    for mode, ok in dict(
        first=z["role"] == 1,
        other=z["role"] == 2,
        dead=z["death"] < 999,
        miss=z["role"] == 0,
        smoke=flags["smoke"] & (z["role"] > 0),
    ).items():
        col = 2 if mode == "other" else 1
        score = bank["full"][:, col]
        cand = np.flatnonzero(z["onset"] & ok)
        for k in cand[np.argsort(-score[cand])[:2]]:
            meta = d.iloc[z["r"][k]]
            print(
                "case",
                mode,
                z["r"][k],
                meta.demo,
                meta["round"],
                z["tick"][k],
                "D",
                z["ct"][k],
                "state",
                np.round(bank["full"][k], 3),
                round(mortality["full"][k], 3),
                "contact",
                z["shooter"][k],
                z["target"][k],
                z["first"][k],
                "hold",
                z["hold"][k],
                "death",
                z["death"][k],
                "win",
                z["ct_win"][k],
                flush=True,
            )


def release_audit(d, z, bank, flags, fields, rows):
    """Exploratory release timing and risk, conditional on first onset only."""
    q = z["onset"]
    y = z["released"].astype(float)
    prediction = {name: np.zeros(len(q)) for name in ("cues", "static", "full", "old", "back", "open")}
    for train, test in partners(d, z["r"], 0, "both", True):
        fit = train & q
        test = test & q
        if not test.any():
            continue
        assert len(np.unique(y[fit])) == 2
        for name, p in prediction.items():
            p[test] = odds(fields[name], fit, test, y, penalty=60)
    for name, p in prediction.items():
        if name == "full":
            continue
        current = (prediction["full"][q] - y[q]) ** 2
        prior = (p[q] - y[q]) ** 2
        gain = prior - current
        rows.append(
            dict(
                task="release",
                scope="all",
                split="strict",
                model="full",
                ref=name,
                n=q.sum(),
                score=current.mean(),
                prior_score=prior.mean(),
                gain=gain.mean(),
                **stats(d.iloc[z["r"][q]], gain),
            )
        )
    # No view of D at onset. Contrast reachable with shut, resampling entire
    # series while retaining the numbers of starts each contains. Recenter
    # outcomes on held Cues for a sensitivity to already-known distance etc.
    sel = q & ~flags["clear_d"]
    series, idx = np.unique(d.iloc[z["r"][sel]].series, return_inverse=True)
    n = len(series)
    rng = np.random.default_rng(143)
    draw = rng.multinomial(n, np.ones(n) / n, size=4000)
    open_d = flags["reachable"][sel]
    assert np.array_equal(~open_d, flags["shut"][sel])
    vals = dict(
        direct=z["role"] == 1,
        release=z["released"],
        release_before_shot=z["released"] & (z["shot"] > z["hold"]),
        release_before_hit=z["released"] & (z["focal"] < 999) & (z["hold"] < z["focal"]),
        residual_hit=(z["role"] == 1) - bank["cues"][:, 1],
        residual_release=y - prediction["cues"],
    )
    for key, v in vals.items():
        val = v[sel]
        gap = val[open_d].mean() - val[~open_d].mean()
        values = []
        for mask in (open_d, ~open_d):
            count = draw @ np.bincount(idx, mask, minlength=n)
            total = draw @ np.bincount(idx, val * mask, minlength=n)
            values.append(total / np.where(count > 0, count, np.nan))
        ci = np.nanpercentile(values[0] - values[1], [2.5, 97.5])
        rows.append(
            dict(
                task="contrast",
                scope=key,
                split="strict",
                model="reachable",
                ref="shut",
                n=sel.sum(),
                score=val[open_d].mean(),
                prior_score=val[~open_d].mean(),
                gain=gap,
                series_n=n,
                series_low=ci[0],
                series_high=ci[1],
            )
        )
        print("contrast", key, round(gap, 3), ci.round(3))
    for k in np.flatnonzero(q & flags["reachable"]):
        meta = d.iloc[z["r"][k]]
        print(
            "reachable",
            z["r"][k],
            meta.demo,
            meta["round"],
            z["tick"][k],
            "D",
            z["ct"][k],
            "counts",
            (z["pose"][k, -1, :5, 0] > 0).sum(),
            (z["pose"][k, -1, 5:, 0] > 0).sum(),
            "first",
            z["shooter"][k],
            z["target"][k],
            z["first"][k],
            "release",
            z["hold"][k],
            "shot",
            z["shot"][k],
            "death",
            z["death"][k],
            "win",
            z["ct_win"][k],
            "probs",
            bank["full"][k].round(3),
            round(prediction["full"][k], 3),
        )


def hindsight(d, z, g, flags, rows):
    """After scoring, separate changes at the T and CT ends, holding smoke fixed."""
    q = np.flatnonzero(z["onset"])
    key = {z["r"][k]: c for c, k in enumerate(q)}
    tracks = np.zeros((len(q), 129, 10, 8), dtype=np.float32)
    for r, plant, _, x, _ in rounds(d):
        if r not in key:
            continue
        c = key[r]
        a = z["tick"][q[c]] - plant
        block = x[a : a + 129]
        # Only observed living pairs. Do not fill missing ticks here.
        tracks[c, : len(block)] = block
    sample = d.iloc[z["r"][q]].reset_index(drop=True)
    bank = clouds(sample.assign(seconds=z["clock"][q]))
    ct = z["ct"][q]
    live = tracks[..., 0] > 0
    valid = live[:, :, :5] & live[np.arange(len(q)), :, ct][:, :, None]
    eligible = np.arange(129)[None, :, None] < z["focal"][q, None, None]
    valid &= eligible
    valid[:, 0] = False
    sight = {}
    for mode in ("joint", "only_t", "only_ct"):
        sight[mode] = np.full((len(q), 5), 999)
    for name, k in sample.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        c, t, a = np.where(valid[k])
        b = k[c]
        for mode, out in sight.items():
            first = tracks[b, 0 if mode == "only_ct" else t, a]
            second = tracks[b, 0 if mode == "only_t" else t, ct[b]]
            eye = first[:, 2:5].copy()
            eye[:, 2] += 64 - 18 * first[:, 7]
            head = second[:, 2:5].copy()
            head[:, 2] += 64 - 18 * second[:, 7]
            body = second[:, 2:5].copy()
            body[:, 2] += 45 - 14 * second[:, 7]
            seen = (clear(scene, eye, head) | clear(scene, eye, body)) & ~obscured(bank, b, eye, body)
            np.minimum.at(out, (b[seen], a[seen]), t[seen])
        del mesh, scene, tri
    estimate = g[q, 1, :, :, ct - 5, :]
    reaches = ((estimate[..., 0] > 0) & (estimate[..., 1] == 0))[:, [1, 3, 4]].any(1)
    ss = z["shooter"][q]
    direct = z["role"][q] == 1
    right = (ss >= 0) & direct & reaches[np.arange(len(q)), ss]
    identified = reaches.sum(1) == 1
    np.testing.assert_array_equal(reaches.any(1) & ~flags["clear_d"][q], flags["reachable"][q])
    for tag in ("reachable", "shut"):
        sel = flags[tag][q]
        for stage, scope in [("all", sel), ("hit", sel & direct)]:
            for mode, ticks in sight.items():
                first = ticks.min(1)
                actual = (ss >= 0) & direct & (ticks[np.arange(len(q)), ss] < 999)
                paired = scope & (first < 999)
                clock = (z["focal"][q] - ticks[np.arange(len(q)), ss])[scope & actual] / 64
                rows.append(
                    dict(
                        task="posture_" + stage,
                        scope=tag,
                        model=mode,
                        n=scope.sum(),
                        hits=paired.sum(),
                        during=(scope & (first < z["hold"][q])).sum(),
                        shooter=(scope & actual).sum(),
                        same_actor=(scope & right).sum(),
                        unique=(scope & identified).sum(),
                        unique_right=(scope & right & identified).sum(),
                        released_then_visible=(paired & z["released"][q] & (first > z["hold"][q])).sum(),
                        reaction_gap=np.median(clock) if clock.size else np.nan,
                        lead=(np.median(first[paired]) / 64 if paired.any() else np.nan),
                    )
                )
                print(
                    "posture",
                    tag,
                    stage,
                    mode,
                    scope.sum(),
                    paired.sum(),
                    rows[-1]["during"],
                    rows[-1]["shooter"],
                    rows[-1]["same_actor"],
                )
    for c in np.flatnonzero(flags["reachable"][q] & direct):
        print(
            "changes",
            z["r"][q[c]],
            "projected",
            np.flatnonzero(reaches[c]),
            "true",
            ss[c],
            "joint t ct",
            *[ticks[c, ss[c]] for ticks in sight.values()],
        )


def main():
    d = development()[0]
    z = anchors(d)
    g = views(d, z)
    fields, flags = feature_sets(z, g)
    rows = []
    outcomes(z, flags, rows)
    print(
        pd.DataFrame(rows)[
            ["scope", "n", "defuser", "other", "held_hit", "death", "released", "two", "retake"]
        ].to_string(index=False),
        flush=True,
    )
    for split in ("strict", "teams_event", "off", "onset"):
        p, m = train(d, z, fields, flags, split)
        evaluate(d, z, split, p, m, flags, rows)
        if split == "strict":
            alerts(d, z, p, m, flags, rows)
            release_audit(d, z, p, flags, fields, rows)
    hindsight(d, z, g, flags, rows)
    pd.DataFrame(rows).to_csv(OUT / "kalmiacue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
