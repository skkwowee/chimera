"""Peridot. When just one friend fires, can the other take over?

Development replay audit, spectator only. Start at a fresh preplant
opposing gun injury. The victim, attacker and a friend must be alive
at +16 ticks (250 ms) before plant. Of the victim's living teammates
select one with the most recent estimated screen of the attacker,
breaking ties by proximity to the victim. Use -1, +8 and +16 only.
If no friend has a screen, use nearest. The victim or chosen friend
must have a screen in those samples. Require exactly one of these two
friends to fire in +1..16. Call that one active and the other quiet.
The active player need not have fired at the attacker. Other players
can still fire. Timestamps are at 64 Hz. No post-pause filters.

Primary: does the active player's recent change of aim, movement,
gunfire and exposure improve forecasting the quiet player damaging
the attacker in ticks +17..80, before the attacker next damages
either friend? Control current geometry of all three, quiet and rival
history, and equipment. Compare assigned partner changes with prior
time, wrong live ally where possible and both-friend summary. This
is not a player-visible prediction, a causal test, or a claim of
deliberate cover, clear comms or hearing. Player_sound step emissions
are activity proxies. Gunfire is weapon_fire. The Onyx screen estimate
combines static rays, smoke ellipsoids, flash-duration updates and
view direction. Scope, actual render and what was perceived are unknown.
The cohort is selected on surviving until the landmark without planting.
An injury is preplant and follows at least 64 ticks without opposing
gun damage to the same victim. Multiple episodes can overlap.

Clean is the primary label. Help and Hurt are any gun HP from quiet
to attacker or the reverse in that second. Join is quiet firing at
all, Step_in requires doing so strictly before active fires again,
Takes_over additionally requires no further active fire through +80.
Repeated is attacker HP damage to active, Exposed to either friend.
Quiet_wins ignores whether active gets hit again, requiring quiet
damages attacker before attacker damages quiet. Cover counts clean while active lives, First requires clean before
active deals damage too. Delayed requires at least 32 ticks of lead to
clean. Both requires both friends survive through +144 or earlier round
end. Won is round victory. Lead in cohort rows counts active damaging
attacker. First alert rows use lead in seconds after +16 on correct
calls. Protected counts correct calls with both surviving.

Ridge with probability clipping excludes the test event and both teams,
and map too in Strict. First_screen gives raw first pauses per rule and rate among all selected
pauses, gain equal to Join rate. First calls use held-team scores at first threshold
per round. Gain is observed minus expected for calls, otherwise binary
Brier reduction in forecasts. Repeated injuries share a series bootstrap
draw with predictions fixed. Current uses equipment, sight, geometry and
damage. Own adds quiet and attacker recent motion and activity. Actual
adds active movement, prior view, aim change, fire and step counts and
paired change interactions. Lag shifts active changes back one interval.
Peer substitutes another surviving friend nearest active where possible.
Independent drops interactions, Summary pools both actors' motion, Motion
omits recent active emission bins. Sound adds those bins alone.

Tempo sensitivity uses active shot age (0..15 ticks) and time since last
observed firing interval elapsed. Offset moves that age by eight modulo
16, an invertible functional form sensitivity. Rival substitutes clipped
attacker shot age. Base retains active shot count and last interval.
Step estimates Step_in directly. Joint multiplies estimated Join by a
separate training-only conditional Step_in fit among Join. Given is a
retrospective check among observed Join only. Pace profiles require the
quiet player to have current sight. Recent age <5 and gap >=9 ticks.
Overdue and Burst compare observed age versus last inter-shot interval.

Sight is a descriptive within-cohort contrast among quiet players with
a current possible screen. Solo means active no longer has a screen
or never had one. Gain is the probability difference versus both having
a screen. Adjust controls current readiness, movement, geometry, firing
and quiet player's previous screen. Aim adds active aim. Prior requires
active sight at -1. Prior_victim further requires that the victim is active.
Refit 1500 whole-series bootstraps with ridge on
controls only. These and all secondary contrasts are exploratory.
Examples print 1-based slots, relative ticks after injury (999 absent),
and the probability of the named task.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from exactbridge16 import partners
from history16 import OUT, development
from onyxview16 import cohort, screens
from rotateroute16 import bootstrap
from varisciteview16 import ridge


def subset(z, keep):
    for key in list(z):
        if key == "w":
            continue
        if key == "bank":
            z[key] = {dt: {k: v[keep] for k, v in block.items()} for dt, block in z[key].items()}
        else:
            z[key] = z[key][keep]


def sample(d):
    z = cohort(d)
    screens(d, z)
    # The preinjury nomination and shooter screen from Onyx are not
    # used. Select from the victim's teammates at our later pause.
    for k in ("frozen", "helper", "prior_gap", "starters"):
        z.pop(k)
    n = len(z["r"])
    ids = np.arange(n)
    w = z["w"]
    now = z["x"][:, w[16]]
    v = z["j"]
    rival = z["i"]
    team = v[:, None] // 5 * 5 + np.arange(5)
    live = now[:, :, 5] > 0
    candidates = live[ids[:, None], team] & (team != v[:, None])
    distance = np.linalg.norm(now[ids[:, None], team, :3] - now[ids, v, None, :3], axis=2)
    b = z["bank"]
    seen = np.stack([b[k]["view"] for k in (-1, 8, 16)], axis=2)
    recency = (seen * np.arange(1, 4)).max(2)
    score = np.where(candidates, recency * 1e5 - distance, -np.inf)
    helper = team[ids, score.argmax(1)]
    active = live[ids, v] & live[ids, rival] & (z["plant"] > z["tick"] + 16) & candidates.any(1)
    take = active & (recency.max(1) > 0)
    z["helper"] = helper
    print("active", active.sum(), "either", take.sum(), flush=True)
    subset(z, take)

    raw = np.load(OUT / "popfire-local.npz")["events"]
    n = len(z["r"])
    burst = np.zeros((n, 10, 6))
    steps = np.zeros_like(burst)
    age = np.full((n, 10), 999)
    spacing = np.zeros_like(age)
    prior_hp = np.zeros((n, 10, 2), bool)
    outgoing = np.full((n, 10), 999)
    incoming = outgoing.copy()
    death = outgoing.copy()
    shot = outgoing.copy()
    for q, r in enumerate(z["r"]):
        a, b = np.searchsorted(raw[:, 0], [r, r + 1])
        _, t, i, j, gun, kind, dmg = raw[a:b].T
        dt = t - z["tick"][q]
        foe = z["i"][q]
        fire = (gun == 1) & (kind == 2) & (i >= 0)
        step = (kind == 3) & (i >= 0)
        by_bin = np.searchsorted([-24, -16, -8, 0, 8, 16], dt)
        observed = (dt > -32) & (dt <= 16)
        for m, p in ((fire, burst), (step, steps)):
            use = m & observed
            np.add.at(p[q], (i[use], by_bin[use]), 1)
        use = fire & observed
        np.minimum.at(age[q], i[use], 16 - dt[use])
        for index in np.unique(i[use]):
            times = np.unique(dt[use & (i == index)])
            if len(times) > 1:
                spacing[q, index] = times[-1] - times[-2]
        harm = (kind == 0) & (gun == 1) & (dmg > 0) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        past = harm & (dt >= -16) & (dt <= 16)
        prior_hp[q, i[past & (j == foe)], 0] = True
        prior_hp[q, j[past & (i == foe)], 1] = True
        for mask, target, actor in (
            (harm & (j == foe), outgoing, i),
            (harm & (i == foe), incoming, j),
            (fire, shot, i),
            ((kind == 1) & (j >= 0), death, j),
        ):
            use = mask & (dt > 16)
            np.minimum.at(target[q], actor[use], dt[use])
    u = np.arange(n)
    roles = np.c_[z["j"], z["helper"]]
    fire = burst[u[:, None], roles, 4:].any(2)
    one = fire.sum(1) == 1
    active = roles[u, fire.argmax(1)]
    quiet = roles[u, fire.argmin(1)]
    z.update(
        active=active,
        quiet=quiet,
        shot=shot,
        burst=burst,
        foot=steps,
        age=age,
        spacing=spacing,
        out=outgoing,
        incoming=incoming,
        death=death,
        prior_hp=prior_hp,
    )
    subset(z, one)
    print("one", one.sum(), "active victim", (z["j"] == z["active"]).sum(), flush=True)
    return z


def targets(d, z):
    u = np.arange(len(z["r"]))
    a, b = z["active"], z["quiet"]
    give = z["out"][u, b]
    take = z["incoming"][u, b]
    lead = z["out"][u, a]
    loss = z["incoming"][u, a]
    shot = z["shot"][u, b]
    net = give < np.minimum(take, loss)
    together = (z["death"][u, b] > 144) & (z["death"][u, a] > 144)
    valid = (give <= 80) & net
    y = dict(
        clean=valid,
        repeated=loss <= 80,
        quiet_wins=(give <= 80) & (give < take),
        exposed=np.minimum(take, loss) <= 80,
        first=valid & (give < lead),
        join=shot <= 80,
        step_in=(shot <= 80) & (shot < z["shot"][u, a]),
        takes_over=(shot <= 80) & (z["shot"][u, a] > 80),
        quiet_first_clean=valid & (shot < z["shot"][u, a]) & (shot <= 80),
        ceased=z["shot"][u, a] > 80,
        delayed=valid & (give >= 48),
        hurt=take <= 80,
        help=give <= 80,
        cover=valid & (give < z["death"][u, a]),
        both=together,
        lead=lead <= 80,
        won=d.win.to_numpy()[z["r"]] == (a < 5),
    )
    z.update(give=give, take=take, loss=loss, resume=shot)
    print("targets", {k: int(v.sum()) for k, v in y.items()}, flush=True)
    return y


def build(d, z):
    x = z["x"]
    w = z["w"]
    r = z["r"]
    n = len(r)
    u = np.arange(n)
    a, b, h = z["active"], z["quiet"], z["i"]
    bank = z["bank"]
    team = a[:, None] // 5 * 5 + np.arange(5)
    state = x[:, w[16]]
    live = state[:, :, 5] > 0
    allowed = live[u[:, None], team] & (team != a[:, None]) & (team != b[:, None])
    gap = np.linalg.norm(state[u[:, None], team, :3] - state[u, a, None, :3], axis=2)
    actor = np.where(allowed.any(1), team[u, np.where(allowed, gap, np.inf).argmin(1)], a)

    def body(i, dt=16):
        return x[u, w[dt], i]

    def norm(v):
        return np.linalg.norm(v, axis=1)

    def unit(v):
        return v / norm(v).clip(1)[:, None]

    def delta(i, t):
        return body(i, t)[:, :3] - body(h, t)[:, :3]

    def screen(i, t):
        s = bank[t]
        return np.column_stack([s[k][u, i % 5] for k in ("view", "danger", "see", "open", "smoke", "blind")])

    def aim(i, t):
        s = bank[t]
        return np.c_[np.exp(-s["aim"][u, i % 5] / 15), np.exp(-s["threat"][u, i % 5] / 15)]

    def state_features(i):
        q = body(i)
        return np.c_[
            q[:, 5] / 100,
            q[:, 6] / 100,
            q[:, 7] / 5000,
            q[:, 8].clip(0, 50) / 30,
            (q[:, 8] > 0) & (q[:, 9] == 0),
            q[:, 10],
            q[:, 11],
        ]

    def path(i, start, end):
        v = body(i, end)[:, :2] - body(i, start)[:, :2]
        origin = unit(
            (body(i, start)[:, :2] - body(b, start)[:, :2]) if np.array_equal(i, h) else delta(i, start)[:, :2]
        )
        approach = -(v * origin).sum(1) / 60
        lateral = (v[:, 1] * origin[:, 0] - v[:, 0] * origin[:, 1]) / 60
        return np.c_[norm(v) / 60, approach, lateral, np.abs(lateral)]

    def context(i):
        d = norm(delta(i, 16))
        vis = screen(i, 16)
        alignment = aim(i, 16)
        return np.c_[np.exp(-d / 700), vis, alignment, vis[:, :2] * alignment]

    def impulse(i, lag=False):
        start, end = (-16, -1) if lag else (-1, 16)
        src = slice(2, 4) if lag else slice(4, 6)
        move = path(i, start, end)
        prior = path(i, -32, -16) if lag else path(i, -16, -1)
        update = aim(i, end) - aim(i, start)
        old = screen(i, start)
        current = screen(i, end)
        transition = current[:, :2].astype(float) - old[:, :2]
        turn = np.abs((body(i, end)[:, 3] - body(i, start)[:, 3] + 180) % 360 - 180)
        return np.c_[
            move,
            move[:, 0] - prior[:, 0],
            update,
            transition,
            old[:, :2],
            turn / 90,
            z["burst"][u, i, src],
            z["foot"][u, i, src],
            old[:, 5],
            old[:, 4],
        ]

    def joint(i, lag=False):
        start, end = (-16, -1) if lag else (-1, 16)

        def arc(t):
            return (unit(delta(i, t)) * unit(delta(b, t))).sum(1)

        widening = arc(start) - arc(end)
        friend = path(i, start, end)
        own = path(b, start, end)
        x = screen(i, start)
        y = screen(i, end)
        prior = screen(b, start)
        now = screen(b, end)
        retreat = np.maximum(-friend[:, 1], 0)
        release = x[:, 1] & ~y[:, 1]
        acquire = ~prior[:, 0] & now[:, 0]
        flight = aim(i, start)[:, 0] - aim(i, end)[:, 0]
        take = aim(b, end)[:, 0] - aim(b, start)[:, 0]
        return np.c_[
            widening,
            widening * now[:, 0],
            retreat * own[:, 1],
            retreat * now[:, 0],
            release * now[:, 0],
            release * acquire,
            y[:, 1] * now[:, 1],
            flight * take,
            flight * now[:, 0],
            y[:, 1] * take,
            friend[:, 2] * own[:, 2],
            x[:, 0] * acquire,
        ]

    gap = norm(body(a)[:, :3] - body(b)[:, :3])
    alignment = (unit(delta(a, 16)) * unit(delta(b, 16))).sum(1)
    own = ((np.arange(10) // 5 == a[:, None] // 5) & live).sum(1)
    foe = live.sum(1) - own
    core = np.c_[
        np.ones(n),
        a < 5,
        a == z["j"],
        own,
        foe,
        (z["tick"] - z["start"]) / 6400,
        z["dmg"] / 100,
        state_features(a),
        state_features(b),
        state_features(h),
        np.exp(-gap / 500),
        gap / 2500,
        alignment,
        bank[16]["stun"],
        context(a),
        context(b),
        z["prior_hp"][u, a],
        z["prior_hp"][u, b],
    ]
    # The quiet player can have fired before injury. Keep that baseline.
    rival = np.c_[path(h, -1, 16), z["burst"][u, h, 4:], z["foot"][u, h, 4:]]
    base = np.c_[core, rival, impulse(b), z["burst"][u, b, 2:4], z["foot"][u, b, 2:4]]
    change = impulse(a)
    history = impulse(a, True)
    mix = joint(a)
    actual = np.c_[base, change, mix]
    # Rotate even though active identity is known, preserving active
    # participant's actual current geometry and the binary firing fact.
    alternate = impulse(actor)
    current = screen(b, 16)[:, 0]
    prior = screen(b, -1)[:, 0]
    available = prior | current | screen(b, 8)[:, 0]
    z.update(
        alt=actor != a,
        view=current,
        ever=available,
        pre=prior,
        active_view=screen(a, 16)[:, 0],
        handoff=screen(a, -1)[:, 1] & ~screen(a, 16)[:, 1],
        retreats=change[:, 1] < -0.4,
        near=gap < 400,
        gained=~prior & current,
        bursts=z["burst"][u, a, 4:].sum(1),
    )
    return dict(
        current=core,
        own=base,
        actual=actual,
        lag=np.c_[base, history, joint(a, True)],
        peer=np.c_[base, alternate, joint(actor)],
        independent=np.c_[base, change],
        summary=np.c_[core, rival, change + impulse(b), np.maximum(change, impulse(b))],
        motion=np.c_[base, change[:, :12], mix],
        sound=np.c_[base, change[:, 12:16]],
        blind=np.c_[base, change[:, [0, 1, 2, 3, 4, 11, 12, 13, 14, 15]]],
    )


def estimate(d, z, y, x, rows):
    r = z["r"]
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, b = np.unique(demo, return_index=True, return_inverse=True)
    plans = {key: list(partners(d, r[idx], 0, "both", key == "strict")) for key in ("teams", "strict")}
    target = np.column_stack(list(y.values())).astype(float)
    pred = {k: ridge(v, target, r >= 0, b, plans, 12, True) for k, v in x.items()}
    for split in plans:
        heads = {k: a[split].clip(0, 1) for k, a in pred.items()}
        for scope, mask in dict(
            all=r >= 0,
            quiet_view=z["ever"],
            peer=z["alt"],
            helper=z["active"] == z["j"],
            victim=z["quiet"] == z["j"],
            fresh=z["gained"],
        ).items():
            if mask.sum() < 15:
                continue
            ci = bootstrap(d, r[mask])
            comparisons = [
                ("actual", "own"),
                ("actual", "lag"),
                ("actual", "peer"),
                ("actual", "independent"),
                ("actual", "summary"),
                ("actual", "motion"),
                ("actual", "blind"),
                ("sound", "own"),
                ("own", "current"),
            ]
            if scope != "all":
                comparisons = comparisons[:3]
            for name, ref in comparisons:
                for key in ("clean", "join", "hurt", "both", "won", "help", "delayed", "step_in"):
                    if scope != "all" and key not in ("clean", "join"):
                        continue
                    j = list(y).index(key)
                    err = (heads[name][:, j] - target[:, j]) ** 2
                    prev = (heads[ref][:, j] - target[:, j]) ** 2
                    rows.append(
                        dict(
                            task="forecast",
                            scope=scope,
                            target=key,
                            split=split,
                            model=name,
                            ref=ref,
                            n=mask.sum(),
                            events=y[key][mask].sum(),
                            loss=err[mask].mean(),
                            **ci((prev - err)[mask]),
                        )
                    )
    return {key: pred[key]["teams"].clip(0, 1) for key in pred}


def evaluate(d, z, y, pred, rows):
    r = z["r"]
    for key, mask in dict(
        all=r >= 0,
        active_is_victim=z["active"] == z["j"],
        quiet_is_victim=z["quiet"] == z["j"],
        gained=z["gained"],
        lost=z["pre"] & ~z["view"],
        stayed=z["pre"] & z["view"],
        no_view=~z["ever"],
        both_view=z["active_view"] & z["view"],
        only_quiet=z["view"] & ~z["active_view"],
        handoff=z["handoff"] & z["view"],
        retreat=z["retreats"] & z["view"],
        near=z["near"],
        away=~z["near"],
    ).items():
        rows.append(dict(task="cohort", scope=key, n=mask.sum(), **{k: v[mask].sum() for k, v in y.items()}))
    for target in ("join", "clean", "delayed", "hurt"):
        for model in ("own", "actual"):
            score = pred[model][:, list(y).index(target)]
            for cut in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
                ix = first(r, z["tick"], score, score >= cut)
                if len(ix) < 15:
                    continue
                yes = ix[y[target][ix]]
                dt = z["take"] if target == "hurt" else z["resume"] if target == "join" else z["give"]
                lead = dt[yes] - 16
                rows.append(
                    dict(
                        task="first",
                        target=target,
                        model=model,
                        n=len(ix),
                        cut=cut,
                        hits=len(yes),
                        miss=len(ix) - len(yes),
                        estimate=score[ix].mean(),
                        precision=y[target][ix].mean(),
                        lead=np.median(lead) / 64 if len(lead) else np.nan,
                        late=(lead >= 32).sum(),
                        protected=y["both"][yes].sum(),
                        clean=y["clean"][yes].sum(),
                        help=y["help"][yes].sum(),
                        **bootstrap(d, r[ix])((y[target] - score)[ix]),
                    )
                )
    # A fixed pause-only signal whose relation to teammate fire can
    # be checked without a trained probability threshold.
    for tag, mask in dict(
        gained=z["gained"],
        stayed=z["pre"] & z["view"],
        lost=z["pre"] & ~z["view"],
        quiet_only=z["view"] & ~z["active_view"],
    ).items():
        ids = first(r, z["tick"], np.zeros(len(r)), mask)
        yes = ids[y["join"][ids]]
        lag = z["resume"][yes] - 16
        rows.append(
            dict(
                task="first_screen",
                scope=tag,
                n=len(ids),
                hits=len(yes),
                precision=y["join"][ids].mean(),
                miss=len(ids) - len(yes),
                lead=np.median(lag) / 64 if len(yes) else np.nan,
                late=(lag >= 32).sum(),
                help=y["help"][ids].sum(),
                hurt=y["hurt"][ids].sum(),
                clean=y["clean"][ids].sum(),
                both=y["both"][ids].sum(),
                **bootstrap(d, r[ids])(y["join"][ids].astype(float)),
            )
        )
    s = pred["actual"][:, list(y).index("clean")]
    for reason, chosen in dict(
        help=y["clean"] & y["both"] & y["delayed"], taking=y["hurt"] & ~y["clean"], loss=~y["both"] & y["clean"]
    ).items():
        idx = first(r, z["tick"], s, s >= 0.1)
        candidates = idx[chosen[idx]]
        if not len(candidates):
            continue
        k = candidates[s[candidates].argmax()]
        f = d.iloc[r[k]]
        print(
            reason,
            f["map"],
            int(f["round"]),
            z["tick"][k],
            "active/quiet/attacker/victim",
            *(z[col][k] + 1 for col in ("active", "quiet", "i", "j")),
            "pre/current",
            z["pre"][k],
            z["view"][k],
            "p",
            round(s[k], 3),
            "shot/give/take/loss",
            *(z[col][k] for col in ("resume", "give", "take", "loss")),
            "won",
            y["won"][k],
            flush=True,
        )


def tempo(d, z, y, design, rows):
    # Did the last observed firing interval elapse before the pause?
    # This uses only shots through forecast time, without assuming that
    # a cessation is intended or that a particular weapon is equipped.
    a, b = z["active"], z["quiet"]
    r = z["r"]
    n = len(r)
    u = np.arange(n)
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, group = np.unique(demo, return_index=True, return_inverse=True)
    plans = {key: list(partners(d, r[idx], 0, "both", key == "strict")) for key in ("teams", "strict")}
    age = z["age"][u, a]
    assert (age <= 15).all()
    interval = z["spacing"][u, a]
    fire = z["burst"][u, a, 4:].sum(1)
    gap = (age >= interval) & (interval > 0)
    v = z["view"]

    def pace(delay):
        p = np.c_[
            delay / 15,
            delay >= 5,
            delay >= 9,
            delay >= 12,
            (delay >= interval) & (interval > 0),
            (interval > 0) * np.clip(interval - delay, -10, 10) / 10,
        ]
        return np.c_[p, p * v[:, None]]

    # Hold observed shot count, previous interval, gear and screens fixed
    # across the timing and shifted-timing control.
    context = np.c_[design["own"], fire, interval > 0, interval / 32, (fire > 1) * v]
    # Cyclic offset is invertible. It probes functional form rather
    # than a true null.
    # Use no other clocks as features. Instead use the attacker's own
    # age clipped at 15 for an assignment sensitivity.
    substitute = np.minimum(15, z["age"][u, z["i"]])
    xx = dict(
        base=context,
        actual=np.c_[context, pace(age)],
        offset=np.c_[context, pace((age + 8) % 16)],
        rival=np.c_[context, pace(substitute)],
    )
    scores = {}
    for key, x in xx.items():
        risk = np.c_[y["step_in"], y["join"], y["ceased"], y["clean"]].astype(float)
        allfit = ridge(x, risk, np.ones(n, bool), group, plans, 24, True)
        conditional = ridge(x, risk[:, :1], y["join"], group, plans, 24, True)
        scores[key] = {}
        for split in plans:
            whole = allfit[split].clip(0, 1)
            chance = conditional[split][:, 0].clip(0, 1)
            scores[key][split] = dict(
                step=whole[:, 0],
                join=whole[:, 1],
                stop=whole[:, 2],
                clean=whole[:, 3],
                given=chance,
                joint=chance * whole[:, 1],
            )
    for split in plans:
        for key, mask in dict(all=r >= 0, screen=v, victim=a == z["j"]).items():
            for name, label in (
                ("step", "step_in"),
                ("join", "join"),
                ("stop", "ceased"),
                ("given", "step_in"),
                ("joint", "step_in"),
                ("clean", "clean"),
            ):
                sel = (mask & y["join"]) if name == "given" else mask
                ci = bootstrap(d, r[sel])
                truth = y[label][sel]
                score = scores["actual"][split][name][sel]
                loss = (truth - score) ** 2
                for ref in ("base", "offset", "direct", "rival") if name == "joint" else ("base", "offset", "rival"):
                    p = scores["actual"][split]["step"] if ref == "direct" else scores[ref][split][name]
                    rows.append(
                        dict(
                            task="tempo",
                            target=name,
                            model="actual",
                            ref=ref,
                            split=split,
                            scope=key,
                            n=sel.sum(),
                            events=truth.sum(),
                            loss=loss.mean(),
                            **ci((truth - p[sel]) ** 2 - loss),
                        )
                    )
    for scope, mask in dict(
        recent=v & (age < 5), gap=v & (age >= 9), overdue=v & gap, burst=v & (interval > 0) & ~gap
    ).items():
        rows.append(dict(task="pace", scope=scope, n=mask.sum(), **{k: out[mask].sum() for k, out in y.items()}))
    for name in ("joint", "step"):
        p = scores["actual"]["teams"][name]
        for cut in (0.10, 0.20, 0.30, 0.40, 0.50):
            ids = first(r, z["tick"], p, p >= cut)
            if len(ids) < 15:
                continue
            good = ids[y["step_in"][ids]]
            wait = z["resume"][good] - 16
            rows.append(
                dict(
                    task="first",
                    target="step_in",
                    model=name,
                    n=len(ids),
                    cut=cut,
                    hits=len(good),
                    miss=len(ids) - len(good),
                    estimate=p[ids].mean(),
                    precision=y["step_in"][ids].mean(),
                    lead=np.median(wait) / 64 if len(wait) else np.nan,
                    late=(wait >= 32).sum(),
                    protected=y["both"][good].sum(),
                    help=y["help"][good].sum(),
                    clean=y["clean"][good].sum(),
                    **bootstrap(d, r[ids])((y["step_in"] - p)[ids]),
                )
            )
    p = scores["actual"]["teams"]["joint"]
    calls = first(r, z["tick"], p, p >= 0.2)
    for reason, mask in dict(
        success=y["step_in"] & y["clean"] & y["both"],
        shot_only=y["step_in"] & ~y["help"],
        false=~y["step_in"] & y["hurt"],
    ).items():
        ids = calls[mask[calls]]
        if not len(ids):
            continue
        k = ids[p[ids].argmax()]
        f = d.iloc[r[k]]
        print(
            reason,
            f["map"],
            f["round"],
            z["tick"][k],
            "active/quiet/attacker",
            a[k] + 1,
            b[k] + 1,
            z["i"][k] + 1,
            "age",
            age[k],
            "p",
            round(p[k], 3),
            "resume/lead/give/take",
            z["resume"][k],
            z["shot"][k, a[k]],
            z["give"][k],
            z["take"][k],
            flush=True,
        )


def contrast(d, z, y, rows):
    # Restrict to quiet teammates who have a screen at the pause.
    # Is the active player now unable to see that rival? This is a
    # descriptive contrast, including cases where the active role is
    # the wounded player. Compare an actual loss versus overlap too.
    r = z["r"]
    n = len(r)
    u = np.arange(n)
    a, b, h = z["active"], z["quiet"], z["i"]
    active = z["active_view"]
    solo = ~active
    v = z["view"]
    x = z["x"][:, z["w"][16]]
    lost = z["bank"][-1]["view"][u, a % 5]

    def state(player):
        q = x[u, player]
        return np.c_[q[:, 5] / 100, q[:, 7] / 4500, (q[:, 8] > 0) & (q[:, 9] == 0)]

    def angle(player, which):
        return np.exp(-z["bank"][16][which][u, player % 5] / 15)

    def separation(left, right):
        return np.exp(-np.linalg.norm(x[u, left, :3] - x[u, right, :3], axis=1) / 500)

    def speed(player):
        return np.linalg.norm(x[u, player, :2] - z["x"][u, z["w"][-1], player, :2], axis=1) / 70

    base = np.c_[
        np.ones(n),
        a == z["j"],
        a < 5,
        state(a),
        state(b),
        state(h),
        z["age"][u, a] / 16,
        z["bursts"],
        z["pre"],
        separation(a, b),
        separation(a, h),
        separation(b, h),
        speed(a),
        speed(b),
        speed(h),
        angle(b, "aim"),
        angle(b, "threat"),
    ]
    aim = np.c_[base, angle(a, "aim"), angle(a, "threat")]
    targets = ("clean", "help", "hurt", "join", "step_in", "ceased", "both", "won", "repeated", "quiet_wins", "exposed")
    example = v & lost & (a == z["j"]) & solo
    print(
        "lost count",
        example.sum(),
        "distinct rounds",
        len(np.unique(r[example])),
        "series",
        d.series.iloc[r[example]].nunique(),
        flush=True,
    )
    for reason, mask in dict(change=example & y["clean"] & y["both"], risk=example & y["hurt"]).items():
        if not mask.any():
            continue
        k = np.flatnonzero(mask)[0]
        f = d.iloc[r[k]]
        print(
            reason,
            f["map"],
            int(f["round"]),
            z["tick"][k],
            "victim/quiet/rival",
            a[k] + 1,
            b[k] + 1,
            h[k] + 1,
            "quiet_prior",
            z["pre"][k],
            "shot/give/take/loss",
            *(z[col][k] for col in ("resume", "give", "take", "loss")),
            "won",
            y["won"][k],
            flush=True,
        )
    for label, mask, cov in [
        ("raw", v, np.ones((n, 1))),
        ("adjust", v, base),
        ("aim", v, aim),
        ("prior", v & lost, base),
        ("victim", v & (a == z["j"]), base),
        ("prior_victim", v & lost & (a == z["j"]), base),
    ]:
        if min(active[mask].sum(), solo[mask].sum()) < 10:
            continue
        t = pd.factorize(d.series.iloc[r[mask]])[0]
        m = t.max() + 1
        mat = np.c_[solo, cov][mask]
        output = np.column_stack([y[col][mask] for col in targets])
        xx = np.stack([mat[t == j].T @ mat[t == j] for j in range(m)])
        xy = np.stack([mat[t == j].T @ output[t == j] for j in range(m)])
        weights = np.vstack([np.ones(m), np.random.default_rng(64).multinomial(m, np.ones(m) / m, size=1500)])
        penalty = np.diag(np.r_[0.0, 0.0, np.ones(mat.shape[1] - 2)])
        precision = np.linalg.pinv(np.tensordot(weights, xx, axes=1) + penalty, hermitian=True)
        beta = np.einsum("ik,ikj->ij", precision[:, 0], np.tensordot(weights, xy, axes=1))
        low, high = np.quantile(beta[1:], [0.025, 0.975], axis=0)
        for j, col in enumerate(targets):
            rows.append(
                dict(
                    task="sight",
                    scope=label,
                    target=col,
                    n=mask.sum(),
                    series=m,
                    solo=(solo & mask).sum(),
                    events=y[col][mask].sum(),
                    hits=y[col][solo & mask].sum(),
                    gain=beta[0, j],
                    low=low[j],
                    high=high[j],
                )
            )


def main():
    d = development()[0]
    z = sample(d)
    y = targets(d, z)
    x = build(d, z)
    rows = []
    contrast(d, z, y, rows)
    tempo(d, z, y, x, rows)
    pred = estimate(d, z, y, x, rows)
    evaluate(d, z, y, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "peridotview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
