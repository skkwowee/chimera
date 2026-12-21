"""A quiet teammate 375 ms after the first damage to a nearby ally.

Development replay landmarks only. Keep every preplant firearm injury
after a full second without opposing firearm damage to the victim. The
shooter is unique and discharged a gun on the injury tick. At +24 ticks require a living
shooter, a live round, and a living teammate of the victim within 1300
units of the shooter, quiet from -32 through +24 with no firearm
discharge or opposing firearm damage exchange with that shooter. The victim
may have been killed already. Clocks may overlap. Forecast from the
end of +24 with no further survival condition. Include short rounds.

Outcome windows stop at round end. Reply means the helper deals first
gun damage in the helper/shooter pair in ticks 25..152. Risk reverses
the direction. Tied or absent first hits are neither. Frag means a
surviving helper kills the shooter with a gun in this window. Trade
requires the shooter to kill the original victim with a gun and the
helper to kill that shooter strictly later within 128 ticks of the
victim death and by tick 152. A helper killed on the kill tick does
not count. Naming a trade requires forecasting both deaths when the
victim is still alive. Exchange sequences are not evidence of intent.

Direct includes state, aim, readiness, static geometry, smoke, flash
report, step and gunfire activity and recent speed. A step indicator
uses the shooter's recorded step message at -32..0 and impact distance
up to 1100 units, not verified sound transmission. Detail adds radial
probes at 65 and 140 units, earlier lines and closing direction.
Response adds fixed-bearing aim and travel after impact. Rotated cycles
those responses among eligible teammates and trend uses pre-impact
behavior. Recent adds joint forward rays projected 0.25, 0.5 and
0.875 s ahead from the latest eighth-second displacement. Eye rays
limit movement through walls but are not physics. Wrong rotates the
helper direction, earlier uses heading at impact, reverse flips it,
fixed holds the shooter, stationary holds the helper. Matched requires
movement by all three heading donors. Sound adds cue interactions.
Timed adds 8-tick turns. Clock_wrong reassigns these among helpers.

Blocked means no static eye-to-body ray at impact or +24. Screen also
checks +8 and +16. Isolated means no earlier shooter discharge and no
other player fired in the full -32..24 interval. Lone requires no
followup either. Fixed impact bearings distinguish turns toward the
shooter and the wounded teammate. The pretrend spans -32..0 scaled
to 24 ticks. Positive turn is smaller yaw error in degrees. Per-window
movement is descriptive and conditioned on survival and helper silence
through +24. Sight, step and discharge do not prove perception.

Hold out both teams, tournament and map together. Positive Brier gain
favors the second model. Intervals resample whole clusters with held
predictions fixed. Named counts identify a responder when the model
must pick one per eligible injury, irrespective of confidence. Alerts
pick the highest score at the first crossing per round. Late requires
at least one further second before the named event. Exploratory only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from focalcover16 import cast, estimate, norm
from history16 import OUT, development
from refugegrid16 import read
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured


def sequence(z):
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    fired = np.zeros((n, 10, 3), int)
    earlier = np.zeros((n, 10), bool)
    steps = np.zeros((n, 10, 2), bool)
    outgoing = np.full((n, 10), 999, int)
    incoming = np.full_like(outgoing, 999)
    dead = np.full_like(outgoing, 999)
    killer = np.full_like(outgoing, -1)
    for q, (r, t, attacker, victim) in enumerate(zip(z["r"], z["tick"], z["i"], z["j"], strict=True)):
        a, b = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, src, dst, gun, kind, amount = log[a:b].T
        dt = tick - t
        past = (dt >= -32) & (dt <= 24)
        future = (dt > 24) & (dt <= 152)
        event = (dt >= 0) & (dt <= 152)
        fire = past & (kind == 2) & (gun == 1) & (src >= 0)
        np.add.at(fired[q], (src[fire], (dt[fire] >= 0).astype(int) + (dt[fire] > 0)), 1)
        step = past & (kind == 3) & (src >= 0)
        steps[q, src[step], (dt[step] > 0).astype(int)] = True
        hit = (kind == 0) & (gun == 1) & (amount > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
        assert (hit & (dt == 0) & (src == attacker) & (dst == victim)).any()
        earlier[q, dst[hit & past & (src == attacker)]] = True
        earlier[q, src[hit & past & (dst == attacker)]] = True
        m = hit & future & (src == attacker)
        np.minimum.at(incoming[q], dst[m], dt[m])
        m = hit & future & (dst == attacker)
        np.minimum.at(outgoing[q], src[m], dt[m])
        m = (kind == 1) & event & (dst >= 0)
        assert len(np.unique(dst[m])) == m.sum()
        dead[q, dst[m]] = dt[m]
        killer[q, dst[m]] = np.where(gun[m] == 1, src[m], -1)
    return fired, earlier, steps, outgoing, incoming, dead, killer


def select(z):
    fired, earlier, steps, outgoing, incoming, dead, killer = sequence(z)
    pos = {t: z["x"][:, ix] for ix, t in enumerate(z["off"]) if t <= 24}
    u = np.arange(len(z["r"]))
    i, j = z["i"], z["j"]
    own = np.arange(10) // 5 == j[:, None] // 5
    now = pos[24]
    live = now[:, :, 5] > 0
    ready = live[u, i] & (z["remaining"] >= 24)
    dist = norm(now[:, :, :3] - now[u, i, None, :3])
    allowed = live & own & (np.arange(10) != j[:, None]) & ready[:, None] & (dist <= 1300)
    allowed &= fired[u, i, None, 1] > 0
    allowed &= ~earlier & ~fired.any(2)
    for clock in (-32, -8, -1, 0, 8, 16):
        alive = pos[clock][:, :, 5] > 0
        allowed &= alive & alive[u, i, None]
    q, k = np.where(allowed)
    a, v = i[q], j[q]
    r = z["r"][q]
    death = dead[q, v]
    end = dead[q, a]
    assert (dead[q, k] > 24).all() and (end > 24).all()
    assert ((death <= 24) == ~live[q, v]).all()
    frag = (killer[q, a] == k) & (dead[q, k] > end)
    trade = frag & (killer[q, v] == a) & (end > death) & (end <= death + 128)
    reply = outgoing[q, k] < incoming[q, k]
    risk = incoming[q, k] < outgoing[q, k]
    n = np.arange(len(q))
    ix = np.where(q == np.roll(q, -1), n + 1, pd.Series(n).groupby(q).transform("min").to_numpy())
    assert np.array_equal(q[ix], q)
    truth = dict(reply=reply, risk=risk, frag=frag, trade=trade)
    extras = dict(
        late=reply & (outgoing[q, k] >= 88),
        late_trade=trade & (end >= 88),
        both=reply & (incoming[q, k] < 999),
        death=dead[q, k] < 999,
        save=frag & (death > 152),
    )
    shots = fired[q, a]
    onset = (shots[:, 0] == 0) & (shots[:, 1] >= 1)
    sub = dict(
        all=np.ones(len(q), bool),
        multiple=ix != n,
        onset=onset,
        burst=shots[:, 0] > 0,
        early_loss=(death <= 24) & (killer[q, v] == a),
        still_live=death > 24,
        step=steps[q, a, 0],
        shooter_quiet=shots[:, 2] == 0,
    )
    sub["isolated"] = onset & (fired[q].sum((1, 2)) == shots.sum(1))
    sub["lone"] = sub["isolated"] & sub["shooter_quiet"]
    sub["dry_onset"] = sub["isolated"] & ~sub["step"]
    print("cases", len(q), "impacts", len(np.unique(q)), {label: val.sum() for label, val in truth.items()}, flush=True)
    print({scope: [m.sum(), *[x[m].sum() for x in truth.values()]] for scope, m in sub.items()}, flush=True)
    return pos, r, q, a, v, k, ix, fired, steps, truth, extras, sub


def cosine(x, y):
    return (x * y).sum(1) / (norm(x) * norm(y)).clip(min=1e-7)


def features(d, z, pos, r, q, a, v, k, ix, fired, steps, sub):
    src = pos[24][q, k]
    tgt = pos[24][q, a]
    old = pos[0][q, k]
    before = pos[-32][q, k]
    mark = pos[-1][q, v]
    diff = tgt[:, :3] - src[:, :3]
    length = norm(diff)
    point = pos[0][q, a, :3] - old[:, :3]
    base_clock = z["tick"] + 24
    frame = d.iloc[z["r"]].reset_index(drop=True)
    frame["seconds"] = (base_clock - z["start"]) / 64
    bank = clouds(frame)

    def eyes(u):
        x = u[:, :3].copy()
        x[:, 2] += 64 - 18 * u[:, 11]
        return x

    end = eyes(tgt)
    end[:, 2] -= 19 - 4 * tgt[:, 11]
    smoke = obscured(bank, q, eyes(src), end)
    now = src[:, :3] - pos[16][q, k, :3]
    pre = old[:, :3] - pos[-8][q, k, :3]
    rival = tgt[:, :3] - pos[16][q, a, :3]

    def align(heading):
        out = now.copy()
        out[:, :2] = heading[:, :2] * (norm(now[:, :2]) / norm(heading[:, :2]).clip(min=1))[:, None]
        return out

    motion = dict(recent=now, earlier=align(pre), wrong=align(now[ix]), reverse=align(-now))
    path = {key: np.zeros((len(r), 3), float) for key in motion}
    halo = np.zeros((len(r), 4))
    path["fixed"] = np.zeros_like(path["recent"])
    path["stationary"] = np.zeros_like(path["recent"])
    intermediate = np.zeros(len(r), bool)
    baseline = np.zeros((len(r), 4), float)
    for name, idx in d.iloc[r].groupby("map").indices.items():
        scene = rtcore_scene.EmbreeScene()
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        mesh = TriangleMesh(scene, tri)
        h = src[idx]
        e = tgt[idx]
        for offset in (8, 16):
            intermediate[idx] |= cast(scene, pos[offset][q[idx], k[idx]], pos[offset][q[idx], a[idx]]).any(1)
        baseline[idx, 0] = cast(scene, h, e).mean(1)
        baseline[idx, 1] = cast(scene, e, h).mean(1)
        baseline[idx, 2] = cast(scene, old[idx], pos[0][q[idx], a[idx]]).mean(1)
        baseline[idx, 3] = cast(scene, old[idx], e).mean(1)

        def advance(pose, vec, scene=scene):
            step = norm(vec) > 0
            start = eyes(pose)
            step[step] = clear(scene, start[step], (start + vec)[step])
            shifted = pose.copy()
            shifted[:, :3] += step[:, None] * vec
            return shifted

        for idx2, scale in enumerate((65, 140)):
            for alpha in np.arange(8) * np.pi / 4:
                move = np.tile(np.array([np.cos(alpha), np.sin(alpha), 0], dtype="f") * scale, (len(idx), 1))
                halo[idx, idx2] += cast(scene, advance(h, move), e).any(1) / 8
                halo[idx, idx2 + 2] += cast(scene, h, advance(e, move)).any(1) / 8
        for col, scale in enumerate([2, 4, 7]):
            enemy = advance(e, rival[idx] * scale)
            path["fixed"][idx, col] = cast(scene, advance(h, now[idx] * scale), e).mean(1)
            path["stationary"][idx, col] = cast(scene, h, enemy).mean(1)
            for role, vec in motion.items():
                move = advance(h, vec[idx] * scale)
                path[role][idx, col] = cast(scene, move, enemy).mean(1)
        del mesh, scene, tri, advance
    sub["blocked"] = (baseline[:, 0] == 0) & (baseline[:, 2] == 0)
    sub["screen"] = sub["blocked"] & ~intermediate
    sub["fresh"] = (baseline[:, 0] > 0) & (baseline[:, 2] == 0)
    sub["simple"] = sub["blocked"] & sub["onset"]
    sub["matched"] = sub["multiple"] & (norm(now[:, :2]) > 2) & (norm(now[ix, :2]) > 2) & (norm(pre[:, :2]) > 2)
    sub["projected"] = sub["blocked"] & (path["recent"].max(1) > 0)
    sub["wrong_only"] = sub["matched"] & sub["blocked"] & (path["wrong"].max(1) > 0) & ~sub["projected"]
    sub["real_only"] = sub["matched"] & sub["projected"] & (path["wrong"].max(1) == 0)
    angle = degrees(pos[24])
    helper = angle[q, k, a]
    enemy = angle[q, a, k]
    fire = fired[q, a]
    helper_live = pos[24][q, :, 5] > 0
    own = k[:, None] // 5 == np.arange(10) // 5
    press = (angles := baseline[:, 0] > 0) & ~smoke
    aim = np.exp(-helper / 10)
    ready = (src[:, 8] > 0) & (src[:, 9] == 0)
    # Estimated sound proximity flags, using the position at impact.
    # The event archive includes no listener-specific receipts.
    step = steps[q, a, 0] & (norm(point) <= 1100)
    base = np.column_stack(
        [
            k < 5,
            frame.seconds.to_numpy()[q],
            (own & helper_live).sum(1),
            (~own & helper_live).sum(1),
            src[:, 5],
            src[:, 7],
            src[:, 8].clip(0, 30),
            ready,
            src[:, 10],
            src[:, 11],
            src[:, 14] > 0,
            tgt[:, 5],
            tgt[:, 7],
            tgt[:, 8].clip(0, 30),
            tgt[:, 9],
            tgt[:, 14] > 0,
            pos[24][q, v, 5],
            sub["still_live"],
            sub["early_loss"],
            z["dmg"][q],
            length,
            np.log1p(length),
            norm(src[:, :3] - mark[:, :3]),
            cosine(-diff, mark[:, :3] - tgt[:, :3]),
            helper,
            aim,
            np.exp(-helper / 32),
            enemy,
            np.exp(-enemy / 10),
            smoke,
            angles,
            baseline[:, :2],
            aim * press,
            press & ready,
            press * (helper <= 25),
            norm(now),
            norm(rival),
            cosine(rival, -diff),
            sub["onset"],
            fire[:, 0],
            fire[:, 2],
            step,
            steps[q, k],
            steps[q, a, 1],
            fired[q, v, 2],
        ]
    )
    # Measure turns relative to the fixed impact bearing to remove
    # angular change due to translation. Use same bearing before impact.
    bearing = np.rad2deg(np.arctan2(point[:, 1], point[:, 0]))

    def err(pose):
        return abs((pose[:, 3] - bearing + 180) % 360 - 180)

    turn = err(old) - err(src)
    trend = (err(before) - err(old)) * 24 / 32
    movement = src[:, :3] - old[:, :3]
    delta = cosine(movement, point) * norm(movement)
    detail = np.c_[
        base,
        halo,
        halo.max(1) > 0,
        baseline[:, 2:],
        norm(movement),
        cosine(now, diff),
        cosine(now, mark[:, :3] - src[:, :3]),
    ]

    def reply(t, l):
        return np.c_[t.clip(-60, 60), t > 15, l, (l > 15) & (t > 15)]

    block = reply(turn, delta)
    response = np.c_[detail, block]
    models = dict(
        direct=base,
        detail=detail,
        response=response,
        rotated=np.c_[detail, block[ix]],
        trend=np.c_[
            detail, reply(trend, cosine(old[:, :3] - before[:, :3], point) * norm(old[:, :3] - before[:, :3]) * 24 / 32)
        ],
    )
    for key, p in path.items():
        models[key] = np.c_[response, p, p.max(1), p.mean(1) * aim, p.mean(1) * ready]
    cues = np.c_[sub["onset"], step, sub["shooter_quiet"]]
    effects = np.c_[turn.clip(-60, 60), delta, path["recent"].max(1)]
    models["sound"] = np.c_[models["recent"], (effects[:, :, None] * cues[:, None, :]).reshape(len(q), -1)]
    times = np.stack([err(pos[clock][q, k]) for clock in [-32, -8, 0, 8, 16, 24]], 1)
    turns = np.diff(-times)
    models["timed"] = np.c_[models["recent"], turns.clip(-45, 45), turns > 10]
    models["clock_wrong"] = np.c_[models["recent"], turns[ix].clip(-45, 45), turns[ix] > 10]
    victim = mark[:, :2] - old[:, :2]
    yaw = np.rad2deg(np.arctan2(victim[:, 1], victim[:, 0]))

    def victim_error(clock):
        return abs((pos[clock][q, k, 3] - yaw + 180) % 360 - 180)

    alt = victim_error(0) - victim_error(24)
    pre_alt = (victim_error(-32) - victim_error(0)) * 24 / 32
    sep = abs((yaw - bearing + 180) % 360 - 180)
    sub["separated"] = sub["screen"] & (sep > 30) & (norm(victim) > 30)
    sub["covered"] = sub["blocked"] & (halo.max(1) > 0)
    sub["still_blocked"] = sub["blocked"] & ~sub["projected"]
    sub["turn"] = sub["blocked"] & (turn >= 15)
    sub["prior_turn"] = sub["blocked"] & (trend >= 15)
    sub["turn_arrive"] = sub["turn"] & (delta > 15)
    print({key: int(m.sum()) for key, m in sub.items()}, flush=True)
    return models, dict(
        ally=alt,
        ally_pre=pre_alt,
        versus=turn - alt,
        versus_pre=trend - pre_alt,
        turn=turn,
        trend=trend,
        closing=delta,
        old8=turns[:, 1],
        first8=turns[:, 2],
        mid8=turns[:, 3],
        last8=turns[:, 4],
    )


def report(d, z, r, q, a, k, sub, truth, extras, p, motion):
    frame = d.iloc[r].reset_index(drop=True)
    out = []

    def describe(scope, mask, **kwargs):
        out.append(
            dict(
                section="count",
                scope=scope,
                n=mask.sum(),
                series=frame.series[mask].nunique(),
                rounds=np.unique(r[mask]).size,
                impacts=np.unique(q[mask]).size,
                **{name: y[mask].sum() for name, y in {**truth, **extras}.items()},
                **kwargs,
            )
        )

    for key, mask in sub.items():
        describe(key, mask)
    # Cluster intervals on signed post- vs pre-impact turns. No causal
    # interpretation, onset and continuing-fire samples are different.
    for key in ["blocked", "screen", "separated"]:
        for group in ["all", "onset", "burst", "isolated", "lone", "dry_onset"]:
            mask = sub[key] & sub[group]
            if mask.sum() < 100:
                continue

            def avg(name, mask=mask):
                return motion[name][mask].mean()

            for old, new in [
                ("trend", "turn"),
                ("old8", "first8"),
                ("old8", "mid8"),
                ("old8", "last8"),
                ("ally_pre", "ally"),
                ("versus_pre", "versus"),
            ]:
                delta = motion[new][mask] - motion[old][mask]
                ci = compare(frame[mask], delta, np.full(mask.sum(), 1 / mask.sum()))
                out.append(
                    dict(
                        section="turns",
                        scope=key,
                        group=group,
                        n=len(delta),
                        control=old,
                        model=new,
                        baseline=avg(old),
                        observed=avg(new),
                        gain=delta.mean(),
                        **ci,
                    )
                )
    pairs = [
        ("direct", "detail"),
        ("detail", "response"),
        ("trend", "response"),
        ("rotated", "response"),
        ("response", "recent"),
        ("direct", "recent"),
        ("earlier", "recent"),
        ("wrong", "recent"),
        ("reverse", "recent"),
        ("fixed", "recent"),
        ("stationary", "recent"),
        ("recent", "sound"),
        ("recent", "timed"),
        ("clock_wrong", "timed"),
    ]
    for scope in ["all", "blocked", "covered", "onset", "multiple", "matched", "early_loss", "still_live"]:
        mask = sub[scope]
        for name, y in truth.items():
            if scope not in ("all", "blocked") and name not in ("reply", "trade"):
                continue
            for ref, model in pairs:
                if scope not in ("all", "blocked") and ref not in (
                    "response",
                    "wrong",
                    "earlier",
                    "detail",
                    "stationary",
                ):
                    continue
                base = (p[ref][name][mask] - y[mask]) ** 2
                new = (p[model][name][mask] - y[mask]) ** 2
                gain = base - new
                ci = compare(frame[mask], gain, np.full(mask.sum(), 1 / mask.sum()))
                out.append(
                    dict(
                        section="brier",
                        scope=scope,
                        outcome=name,
                        n=mask.sum(),
                        control=ref,
                        model=model,
                        baseline=base.mean(),
                        brier=new.mean(),
                        gain=gain.mean(),
                        forecast=p[model][name][mask].mean(),
                        observed=y[mask].mean(),
                        **ci,
                    )
                )
    # Preselect one helper per impact, evaluate naming under the same
    # eligible opportunities. Conditional coverage is not an alert rate.
    for name in ("reply", "trade"):
        for scope in ("all", "multiple", "blocked"):
            mask = sub[scope]
            available, first = np.unique(q[mask], return_index=True)
            potential = np.maximum.reduceat(truth[name][mask], first)
            tops = {}
            for model in ("direct", "response", "wrong", "earlier", "recent"):
                score = p[model][name]
                eligible = np.flatnonzero(mask)
                order = eligible[np.lexsort((k[eligible], -score[eligible], q[eligible]))]
                ids = order[first]
                assert np.array_equal(q[ids], available)
                tops[model] = truth[name][ids]
                diff = tops[model].astype(float) - tops["direct"]
                ci = compare(frame.iloc[ids], diff, np.full(len(ids), 1 / len(ids)))
                out.append(
                    dict(
                        section="named",
                        scope=scope,
                        outcome=name,
                        n=len(ids),
                        control="direct",
                        model=model,
                        any_positive=potential.sum(),
                        correct=tops[model].sum(),
                        forecast=score[ids].mean(),
                        observed=tops[model].mean(),
                        gain=diff.mean(),
                        **ci,
                    )
                )
        for scope in ("all", "blocked"):
            for model in ("direct", "response", "recent", "wrong"):
                score = p[model][name]
                for level in [0.2, 0.4] if name == "reply" else [0.1, 0.2]:
                    eligible = np.flatnonzero(sub[scope] & (score >= level))
                    clock = z["tick"][q] + 24
                    order = eligible[
                        np.lexsort((k[eligible], a[eligible], -score[eligible], clock[eligible], r[eligible]))
                    ]
                    ix = order[np.unique(r[order], return_index=True)[1]]
                    if len(ix) == 0:
                        continue
                    mask = np.zeros(len(r), bool)
                    mask[ix] = True
                    describe(
                        "alert",
                        mask,
                        group=scope,
                        model=model,
                        outcome=name,
                        threshold=level,
                        forecast=score[ix].mean(),
                        observed=truth[name][ix].mean(),
                        misses=(~truth[name][ix]).sum(),
                    )
                    if model == "recent" and scope == "blocked" and name == "trade" and level == 0.2:
                        sample = ix[extras["late_trade"][ix]]
                        if len(sample):
                            x = sample[0]
                            event = q[x]
                            print(
                                "example",
                                frame.iloc[x].to_dict(),
                                (z["tick"][event] + 24 - z["start"][event]) / 64,
                                "attacker/victim/helper",
                                a[x],
                                z["j"][event],
                                k[x],
                                score[x],
                                flush=True,
                            )
    table = pd.DataFrame(out)
    table.to_csv(OUT / "shorehelp.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.section == "brier") & (table.scope == "all") & (table.control == "response"),
            ["outcome", "baseline", "brier", "gain", "series_low", "series_high"],
        ]
    )


def main():
    d = development()[0]
    z = read()
    pos, r, q, a, v, k, ix, fired, steps, truth, extras, sub = select(z)
    forms, motion = features(d, z, pos, r, q, a, v, k, ix, fired, steps, sub)
    p = estimate(d, r, forms, truth)
    report(d, z, r, q, a, k, sub, truth, extras, p, motion)


if __name__ == "__main__":
    main()
