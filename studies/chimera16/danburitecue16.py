"""Danburite. When can the defense challenge a supported approach?

Development only. One forecast per regular preplant pause with a live
carrier and at least one live escort within 650 route units of the
carrier's closest radar site, and at least one live CT. Freeze the
attacking group within that distance. Contest means opposing gun HP
damage by any CT to any member of this group in the next 1..320 ticks,
strictly before the first plant. Late requires the first such hit at
least one second away. Earlier hits and early round ends without hits
are misses. Split first-event mass equally among tied directed pairs.
Failure means no plant at that frozen site by 15s. Denied requires both
contest and failure. The hit may occur elsewhere. Neither a deliberate
intervention nor a causal effect is implied. A win by elimination can
still be a failure of this plant endpoint. Hold adds a CT round victory
to Failure, Stopped adds that victory to Denied. Death requires a
defender gun kill of the group before plant in the same five seconds.

Primary test. Forecast the first intervening defender or nobody, adding
projected openings and recent directed combat and sensory cues to
current posture and line estimates. Separate conditional pair choice
from overall contest probability. Sum the five potential recipients
per CT to score defender identity with a sixth no-event class. Fit
both stages on outer training only. No event, target or surviving
player is known at prediction time beyond the observed roster.

Movement uses clipped joint motion at +.25, +.5s with reversed control.
Static includes aim, smoke and flash, and visibility. Cues include gun
discharges, received/dealt damage, recently open lines and step reach,
plus aim changes. Prior uses an earlier half-second window. Wrong rotates
both ends of the cue links across eligible teammates at the same clock.
The gun flag marks fire by the opponent irrespective of range. Steps
use the last demo report per actor per half-second within reported
radius without masking. No step marks in 28 clocks with unavailable
sound. Neither emissions nor modeled range establishes hearing.
All training and scoring are offline for spectator analysis.

Exploratory follow-ups after inspection of the primary comparison.
Chain learns plant failure conditional on a hit and on no hit using
only training outcomes. Held estimates sum over the two branches.
Time fits separate occurrence and assignment for ticks 1..63 and
64..320. Train the latter occurrence among clocks without an earlier
hit. Multiply by predicted no-earlier-hit probability on all test rows.
The direct Late score shares its defender assignment with Contest.
Pooled keeps this shared assignment while applying the Time hazard.

Clock adds deadline, time to ready a plant and CT arrival proxies.
Use 210 distance units/s, 3.2s activation and half a second of credit
per consecutive sampled C4-in-hand zone frame up to five samples.
This is not actual activation. Deadline omits CT arrival. Away moves
only CT travel to the alternative site. Alarm and Tempo add Clock to
Full or Move respectively, keeping the corresponding pair choices.
Ready adds gun pressure discounted by the strongest covering teammate,
Unlinked rotates that help among CT opponents and Retreat reverses
both players' projections. Rich includes both Alarm and Ready.
These candidate comparisons are development exploration.

Use Sugilite standardized logistic fits with one Newton step for each
extension. Pair choice uses ridge conditional logit on bounded features.
Brier scores sum squared errors over all categories, lower is better.
Positive differences improve. Whole-series bootstrap intervals keep
forecasts fixed. Strict excludes event, both teams, and map. Additional
development refits overlap. First threshold crossing per round.
Timely gives correctly forecast events with a first contest 64..320
ticks away. Quiet excludes gun damage between the two groups in the
past 64 ticks. No_view excludes current CT potential sight of entrants.
All lead times are to first gun damage, not first shot or recognition.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapvoice16 import steps
from history16 import OUT, development
from islegrid16 import SPLITS
from sugilitecue16 import first, forecast
from tidetail16 import intervals


def outcomes(z, entry, m):
    log = np.load(OUT / "popfire-local.npz")["events"]
    n = len(entry)
    label = np.zeros((n, 5, 5))
    lead = np.full(n, 999)
    drop = np.zeros(n, bool)
    death = np.zeros(n, bool)
    for k, (r, tick) in enumerate(zip(z["r"], z["tick"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, time, ct, u, gun, kind, hp = log[lo:hi].T
        lag = time - tick
        active = (
            (lag > 0)
            & (lag <= 320)
            & (lag < 64 * m["delay"][k])
            & (ct >= 5)
            & (u >= 0)
            & (u < 5)
            & (gun == 1)
            & entry[k, u.clip(0, 4)]
        )
        loss = active & (kind == 1)
        death[k] = loss.any()
        drop[k] = (loss & (u == m["holder"][k])).any()
        hit = active & (kind == 0) & (hp > 0)
        if hit.any():
            lead[k] = lag[hit].min()
            use = hit & (lag == lead[k])
            label[k, ct[use] - 5, u[use]] = 1
            label[k] /= label[k].sum()
    contest = lead <= 320
    fail = ~((m["delay"] <= 15) & (m["plant_site"] == m["site"]))
    m.update(lead=lead, death=death, drop=drop)
    return dict(contest=contest, late=contest & (lead >= 64), failure=fail, denied=contest & fail, death=death), label


def rotate(mask):
    idx = np.broadcast_to(np.arange(5), mask.shape).copy()
    for shift in range(4, 0, -1):
        aim = (np.arange(5) + shift) % 5
        idx = np.where(mask[:, aim], aim, idx)
    return idx


def build():
    d, h = development()[:2]
    with np.load(OUT / "oakgrid-local.npz") as f:
        c = f["carrier"]
        live = f["live"]
        dist = f["near"]
        close = live & (dist <= 650)
        k = np.flatnonzero((c & close).any(1) & (close[:, :5].sum(1) >= 2) & live[:, 5:].any(1))
        cv = {s: (f[s + "_train"][:, k], f[s + "_test"][:, k]) for s in SPLITS}
        r = f["r"][k]
        m = dict(site=f["focus"][k], group=f["group"][k], holder=c[k].argmax(1), r=r)
        live = live[k]
        c = c[k]
        dist = dist[k]
        entry = close[k, :5]
    with np.load(OUT / "breachgrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"][k], r)
        m.update(delay=f["delay"][k], plant_site=f["site"][k])
    with np.load(OUT / "estuarygrid-local.npz") as f:
        np.testing.assert_array_equal(f["row"][k], r)
        z = {q: f[q][k] for q in ("r", "tick", "emit", "damage", "wall", "screen", "line", "x")}
    m["tick"] = z["tick"]
    y, target = outcomes(z, entry, m)
    frame = d.iloc[r].reset_index(drop=True)
    y.update(hold=y["failure"] & (frame.win.to_numpy() == 0), stopped=y["denied"] & (frame.win.to_numpy() == 0))
    n = len(r)
    row = np.arange(n)
    holder = m["holder"]
    ct = live[:, 5:]
    valid = ct[:, :, None] & entry[:, None, :]
    assert not (target * ~valid).any()
    x = h[r, -1]
    old = h[r, -2]
    with np.load(OUT / "pastview-local.npz") as f:
        view = f["possible"][r, -4:]
    with np.load(OUT / "demosound-local.npz") as f:
        sound = steps(h, r, f["events"][r, -4:, :, 1])[:, :, :5, 5:].transpose(0, 1, 3, 2)
        assert not (sound[~f["available"][r]] > 0).any()
    item = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r].astype(bool)
    inside = zone[row, -1, holder]
    inhand = (item[row, :, holder, 0] == 3) & zone[row, -5:, holder]
    ready = (item[:, -1, :, 0] >= 4) & (item[:, -1, :, 1] > 0) & (item[:, -1, :, 2] == 0)
    flash = np.load(OUT / "flashleft-local.npy", mmap_mode="r")[r, -1]
    armed = ready & (flash <= 0)
    speed = np.linalg.norm(x[..., :3] - old[..., :3], axis=-1) / 125
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    approach = np.exp(-dist / 850) * live
    time = frame.seconds.to_numpy() / 100
    gun = z["emit"][:, :, :, 0] > 0
    prior_damage = z["damage"].sum(1)

    def stack(*args):
        return np.stack(np.broadcast_arrays(*args), axis=-1).astype(float)

    def total(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    def focus(a):
        return np.c_[(a[:, :5] * entry).sum(1), (a[:, 5:] * ct).sum(1), a[row, holder]]

    def toward(v):
        return v[..., 5:, :5]

    def reverse(v):
        return v[..., :5, 5:].swapaxes(-1, -2)

    def gap(t):
        return np.linalg.norm(t[:, 5:, None, :3] - t[:, None, :5, :3], axis=-1)

    rng = gap(x)
    near = np.exp(-rng / 900)
    body = stack(
        near,
        near**2,
        ((gap(old) - rng) / 125).clip(-1, 1),
        approach[:, 5:, None],
        approach[:, None, :5],
        speed[:, 5:, None],
        speed[:, None, :5],
        armed[:, 5:, None],
        armed[:, None, :5],
        hp[:, 5:, None],
        hp[:, None, :5],
        c[:, None, :5],
    )

    def summarize(a):
        best = (a * valid[..., None]).max((1, 2))
        return best

    base = np.c_[
        time,
        time**2,
        total(live),
        total(hp),
        total(gear),
        entry.sum(1),
        focus(approach),
        focus(speed),
        focus(armed),
        focus(flash),
        inside,
        inhand[:, -1],
        inhand.sum(1) / 5,
        focus(gun.any(1)),
        focus(prior_damage.sum(1) > 0),
        summarize(body)[..., :4],
        (c[:, None, :5] * near * valid).max((1, 2)),
        (near * valid).sum((1, 2)),
    ]
    theta = np.exp(-degrees(x) / 24)
    aim = toward(theta)
    back = reverse(theta)
    sight = toward(view[:, -1])
    open_line = toward(z["wall"][:, 1]) & ~toward(z["screen"][:, 1])
    static = stack(
        aim,
        back,
        near * aim,
        sight,
        reverse(view[:, -1]),
        open_line,
        aim * sight,
        aim * sight * armed[:, 5:, None],
        toward(z["screen"][:, 1]),
        flash[:, 5:, None] > 0,
    )

    def travel(j):
        ray = toward(z["line"][:, j : j + 2]).max(1)
        response = reverse(z["line"][:, j : j + 2]).max(1)
        return stack(ray, response, ray * aim, ray * near, ray * (~open_line), ray * armed[:, 5:, None])

    def signals(ix):
        # ix=1 is the recent half-second, ix=0 the preceding one.
        start = np.exp(-degrees(h[r, ix - 3]) / 24)
        end = np.exp(-degrees(h[r, ix - 2]) / 24)
        turn = toward(end - start)
        hear = sound[:, ix + 2] > 0
        source = gun[:, ix, None, :5]
        heard = hear | source
        harm = toward(z["damage"][:, ix]) > 0
        hurt = reverse(z["damage"][:, ix]) > 0
        return stack(
            harm,
            hurt,
            gun[:, ix, 5:, None],
            source,
            hear,
            toward(view[:, ix + 1]),
            turn,
            heard * turn,
            hear * aim,
            hurt * aim,
            (harm | hurt) * near,
        )

    cue = signals(1)
    prev = signals(0)
    wrong = cue[row[:, None, None], rotate(ct)[:, :, None], rotate(entry)[:, None, :]]
    assert np.allclose((cue * valid[..., None]).sum((1, 2)), (wrong * valid[..., None]).sum((1, 2)))
    fwd = travel(0)
    rev = travel(2)
    variants = dict(
        static=static,
        move=np.concatenate([static, fwd], 3),
        full=np.concatenate([static, fwd, cue], 3),
        reverse=np.concatenate([static, rev, cue], 3),
        prior=np.concatenate([static, fwd, prev], 3),
        wrong=np.concatenate([static, fwd, wrong], 3),
    )
    # Include carrier-specific risks and proximity-weighted cue concentration
    # to preserve changes under rotation despite unchanged global cue totals.
    forms = {}
    for name, values in variants.items():
        v = values[..., :16]
        forms[name] = np.c_[summarize(v), summarize(v * c[:, None, :5, None])[:, [0, 3, 5, 7]]]
        if values.shape[-1] > 16:
            a = values[..., 16:]
            forms[name] = np.c_[
                forms[name], summarize(a * near[..., None]), summarize(a * c[:, None, :5, None])[:, [0, 1, 4]]
            ]
    pair = dict(raw=body)
    pair.update({q: np.concatenate([body, v], 3) for q, v in variants.items()})
    m.update(
        inside=inside,
        holding=inhand[:, -1],
        valid=valid,
        entry=entry,
        no_line=~(valid & sight).any((1, 2)),
        quiet=~(valid & ((toward(prior_damage) > 0) | (reverse(prior_damage) > 0))).any((1, 2)),
    )
    # Does a defender beat the carrier to a gun-ready angle? Hold the
    # nearest region and live entrants fixed for both directions.
    timing = 115 - frame.seconds.to_numpy()
    cost = dist[row, holder] / 210 + 3.2
    cost = np.where(inside, 3.2 - np.cumprod(inhand[:, ::-1], 1).sum(1) / 2, cost)
    reach = np.where(ct, dist[:, 5:], 1.0e5)
    eta = reach / 210
    urgency = timing - cost
    timing_ctx = np.c_[
        np.exp(-timing / 15),
        timing < 10,
        np.clip(urgency / 10, -1, 1),
        cost,
        (eta < cost[:, None]).sum(1),
        np.clip(eta.min(1) - cost, -4, 5),
        np.minimum(reach.min(1), 2000) / 1000,
    ]

    def protection(geometry, shuffle=False):
        approach = geometry[..., 0]
        response = geometry[..., 1]
        defense = armed[:, 5:, None] * valid * (0.3 + aim) * (0.2 + 0.8 * np.maximum(sight, approach)) * near
        opposition = (
            armed[:, None, :5] * valid * (0.3 + back) * (0.2 + 0.8 * np.maximum(reverse(view[:, -1]), response)) * near
        )
        # Compute the strongest distinct teammate covering each possible victim.
        ordered = np.argsort(-opposition, axis=2)
        firsttwo = np.take_along_axis(opposition, ordered[:, :, :2], axis=2)
        ally = np.where(ordered[:, :, :1] == np.arange(5), firsttwo[:, :, 1:2], firsttwo[:, :, :1])
        if shuffle:
            ally = ally[row[:, None], rotate(ct)]
        clean = defense * (1 - ally.clip(0, 1))
        group = np.exp(-reach / 850)
        risk = clean.max(2) * group
        carrier = (clean * c[:, None, :5]).max((1, 2))
        return np.c_[
            defense.max((1, 2)),
            opposition.max((1, 2)),
            risk.max(1),
            risk.sum(1),
            carrier,
            (defense * ally).max((1, 2)),
            (defense * ally).sum((1, 2)),
            (clean * near).max((1, 2)),
        ]

    alt = np.load(OUT / "pressgrid-local.npz")["dist"][r, 1 - m["site"], -1, :, 0]
    alt_eta = np.where(ct, alt[:, 5:], 1.0e5) / 210
    alt_race = np.c_[
        (alt_eta < cost[:, None]).sum(1),
        np.clip(alt_eta.min(1) - cost, -4, 5),
        np.minimum(alt_eta.min(1) * 210, 2000) / 1000,
    ]
    forms.update(
        clock=timing_ctx,
        deadline=timing_ctx[:, :4],
        away=np.c_[timing_ctx[:, :4], alt_race],
        tempo=np.c_[forms["move"], timing_ctx],
        alarm=np.c_[forms["full"], timing_ctx],
        ready=np.c_[timing_ctx, protection(fwd)],
        unlinked=np.c_[timing_ctx, protection(fwd, True)],
        retreat=np.c_[timing_ctx, protection(rev)],
        rich=np.c_[forms["full"], timing_ctx, protection(fwd)],
    )
    return frame, base, forms, pair, y, target, cv, m


def normalize(logits, starts):
    lengths = np.diff(np.r_[starts, len(logits)])
    peak = np.maximum.reduceat(logits, starts)
    val = np.exp(logits - np.repeat(peak, lengths))
    denom = np.add.reduceat(val, starts)
    return val / np.repeat(denom, lengths), np.log(denom).sum() + peak.sum()


def choice(x, y, obs, ridge=8.0):
    """Conditional logit. The grouped indicator design remains implicit."""
    first = np.flatnonzero(np.r_[True, np.diff(obs) != 0])
    assert np.allclose(np.add.reduceat(y, first), 1)
    prior = np.eye(x.shape[1]) * ridge
    beta = np.zeros(x.shape[1])
    for _ in range(35):
        z = x @ beta
        weights, const = normalize(z, first)
        value = const - y @ z + 0.5 * ridge * (beta @ beta)
        grad = x.T @ (weights - y) + ridge * beta
        if np.abs(grad).max() < 1e-6:
            return beta
        wx = weights[:, None] * x
        means = np.add.reduceat(wx, first, axis=0)
        hess = x.T @ wx - means.T @ means + prior
        step = np.linalg.solve(hess, grad)
        mult = 1
        while True:
            cand = beta - mult * step
            score = x @ cand
            _, cost = normalize(score, first)
            if cost - y @ score + 0.5 * ridge * (cand @ cand) <= value + 1e-10:
                break
            mult *= 0.5
            assert mult > 1e-8
        beta = cand
    raise ValueError("Choice fit failed")


def assign(pair, y, target, cv, m, test):
    valid = m["valid"]
    idx = np.where(valid)
    obs = idx[0]
    ypair = target[idx]
    methods = {}
    keep = np.flatnonzero(np.r_[True, np.diff(obs) != 0])
    for name, v in pair.items():
        x = v[idx].astype(float)
        logit = np.zeros(len(x))
        for a, b in zip(*cv, strict=True):
            if not b.any():
                continue
            train = (a & y["contest"])[obs]
            beta = choice(x[train], ypair[train], obs[train])
            logit[b[obs]] = x[b[obs]] @ beta
        out = np.zeros_like(target)
        out[idx] = normalize(logit, keep)[0]
        np.testing.assert_allclose(out[test].sum((1, 2)), 1)
        methods[name] = out
    return methods


def branches(base, forms, y, cv, p, test):
    tr, te = cv
    bank = {}
    names = ("full", "static", "move", "wrong")
    for hit in (False, True):
        mask, res = forecast(
            base, {q: forms[q] for q in names}, {"failure": y["failure"]}, (tr & (y["contest"] == hit)[None], te)
        )
        np.testing.assert_array_equal(test, mask)
        bank[hit] = res["failure"]
    for q in ("raw", *names):
        risk = p["contest"][q]
        joint = risk * bank[True][q]
        p["denied"]["chain_" + q] = joint
        p["failure"]["chain_" + q] = joint + (1 - risk) * bank[False][q]


def hazards(base, forms, pair, y, target, cv, m, test, p):
    # Training subsets only. No test clock is conditioned on surviving
    # the first second or on a gun hit actually being made.
    early = y["contest"] & ~y["late"]
    tr, te = cv
    mask, e = forecast(base, forms, {"early": early}, cv)
    np.testing.assert_array_equal(test, mask)
    mask, l = forecast(base, forms, {"late": y["late"]}, (tr & ~early[None], te))
    np.testing.assert_array_equal(test, mask)
    pe = e["early"]
    pl = l["late"]
    for q in [*pair, "tempo", "alarm", "rich"]:
        p["late"]["time_" + q] = (1 - pe[q]) * pl[q]
        p["contest"]["time_" + q] = pe[q] + p["late"]["time_" + q]
    assign_early = assign(pair, dict(contest=early), target, cv, m, test)
    assign_late = assign(pair, dict(contest=y["late"]), target, cv, m, test)
    return pe, assign_early, assign_late


def score(split, frame, test, p, assignments, y, target, m, rows, haz):
    pe, assign_early, assign_late = haz
    timing = [
        ("full", "time_full"),
        ("move", "time_move"),
        ("static", "time_static"),
        ("time_static", "time_move"),
        ("time_move", "time_full"),
        ("time_static", "time_full"),
        ("time_wrong", "time_full"),
        ("time_prior", "time_full"),
        ("time_reverse", "time_full"),
    ]
    common = [
        ("raw", "static"),
        ("static", "move"),
        ("static", "full"),
        ("move", "full"),
        ("reverse", "full"),
        ("prior", "full"),
        ("wrong", "full"),
    ]

    def assess(name, errors, comparisons, scope="all", mask=None):
        ix = test if mask is None else test & mask
        delta = np.column_stack([(errors[a] - errors[b])[ix] for a, b in comparisons])
        ci = intervals(frame.iloc[ix], np.ones(ix.sum()) / ix.sum(), delta)
        for j, (a, b) in enumerate(comparisons):
            rows.append(
                dict(
                    split=split,
                    target=name,
                    scope=scope,
                    n=ix.sum(),
                    base=a,
                    model=b,
                    ref=errors[a][ix].mean(),
                    brier=errors[b][ix].mean(),
                    gain=delta[:, j].mean(),
                    **{k: v[j] for k, v in ci.items() if k in ("series_n", "series_low", "series_high")},
                )
            )

    for name, bank in p.items():
        ref = common + [
            ("raw", "clock"),
            ("deadline", "clock"),
            ("away", "clock"),
            ("full", "alarm"),
            ("raw", "alarm"),
            ("clock", "alarm"),
            ("alarm", "rich"),
            ("move", "tempo"),
            ("tempo", "alarm"),
            ("raw", "ready"),
            ("clock", "ready"),
            ("unlinked", "ready"),
            ("retreat", "ready"),
            ("full", "rich"),
            ("ready", "rich"),
        ]
        if name in ("contest", "late"):
            ref += timing + [("time_move", "time_tempo"), ("time_full", "time_alarm"), ("time_alarm", "time_rich")]
        if name in ("failure", "denied"):
            ref += [("full", "chain_full"), ("chain_static", "chain_full"), ("chain_wrong", "chain_full")]
        err = {q: (v - y[name]) ** 2 for q, v in bank.items()}
        assess(name, err, ref)
        if name in ("contest", "failure", "denied"):
            for scope, mask in [
                ("first", first(test, m["group"])),
                ("quiet", m["quiet"]),
                ("no_view", m["no_line"]),
                ("outside", ~m["inside"]),
            ]:
                assess(
                    name,
                    err,
                    [("static", "full"), ("move", "full")] + ([("full", "chain_full")] if "chain_full" in bank else []),
                    scope,
                    mask,
                )

    for level in ("defender", "pair"):

        def collapse(z, level=level):
            return z.sum(2) if level == "defender" else z.reshape(len(z), -1)

        conditional = {q: collapse(v) for q, v in assignments.items()}
        actual = collapse(target)
        err = {q: ((v - actual) ** 2).sum(1) for q, v in conditional.items()}
        assess("conditional_" + level, err, common, "hits", y["contest"])
        for name in ("contest", "late"):
            obs = actual * y[name][:, None]
            forecast = {q: v * p[name][q][:, None] for q, v in conditional.items()}
            # Hold either the static occurrence or the static role estimate unchanged.
            forecast["fixed_time"] = conditional["full"] * p[name]["static"][:, None]
            forecast["fixed_assignment"] = conditional["static"] * p[name]["full"][:, None]
            for q in assignments:
                timed = collapse(assign_late[q]) * p["late"]["time_" + q][:, None]
                if name == "contest":
                    timed += collapse(assign_early[q]) * pe[q][:, None]
                forecast["time_" + q] = timed
                np.testing.assert_allclose(timed[test].sum(1), p[name]["time_" + q][test], atol=1e-8)
            forecast["pooled"] = conditional["full"] * p[name]["time_full"][:, None]
            for q in ("tempo", "alarm", "rich"):
                key = "move" if q == "tempo" else "full"
                forecast[q] = conditional[key] * p[name][q][:, None]
                timed = collapse(assign_late[key]) * p["late"]["time_" + q][:, None]
                if name == "contest":
                    timed += collapse(assign_early[key]) * pe[q][:, None]
                forecast["time_" + q] = timed
            err = {q: ((v - obs) ** 2).sum(1) + (v.sum(1) - y[name]) ** 2 for q, v in forecast.items()}
            assess(
                name + "_" + level,
                err,
                common
                + timing
                + [
                    ("fixed_time", "full"),
                    ("fixed_assignment", "full"),
                    ("pooled", "time_full"),
                    ("static", "time_alarm"),
                    ("time_full", "time_alarm"),
                    ("time_alarm", "time_rich"),
                    ("time_move", "time_tempo"),
                    ("time_tempo", "time_alarm"),
                    ("full", "alarm"),
                    ("alarm", "time_alarm"),
                ],
            )
            if level == "defender":
                for scope, mask in [
                    ("first", first(test, m["group"])),
                    ("quiet", m["quiet"]),
                    ("no_view", m["no_line"]),
                    ("outside", ~m["inside"]),
                ]:
                    assess(
                        name + "_" + level,
                        err,
                        [
                            ("static", "full"),
                            ("move", "full"),
                            ("reverse", "full"),
                            ("wrong", "full"),
                            ("full", "time_full"),
                            ("time_static", "time_move"),
                            ("static", "time_alarm"),
                            ("time_full", "time_alarm"),
                        ],
                        scope,
                        mask,
                    )
            if level != "defender":
                continue
            for q in (
                "static",
                "move",
                "full",
                "time_static",
                "time_move",
                "time_full",
                "pooled",
                "alarm",
                "time_tempo",
                "time_alarm",
            ):
                who = forecast[q].argmax(1)
                chance = forecast[q].max(1)
                got = obs[np.arange(len(test)), who]
                for cut in (0.2, 0.35, 0.5):
                    ix = first(test & (chance >= cut), m["group"])
                    if not ix.any():
                        continue
                    lead = m["lead"][ix & (got > 0)] / 64
                    rows.append(
                        dict(
                            split=split,
                            target=name + "_" + level,
                            scope=f"alert_{cut}",
                            model=q,
                            n=ix.sum(),
                            mean=chance[ix].mean(),
                            rate=got[ix].mean(),
                            hits=got[ix].sum(),
                            timely=(got[ix] * y["late"][ix]).sum(),
                            failures=y["failure"][ix].sum(),
                            contest=y["contest"][ix].sum(),
                            median_lead=np.median(lead) if len(lead) else np.nan,
                        )
                    )
                    if split == "strict" and name == "late" and q == "time_alarm" and cut == 0.35:
                        for hit in (True, False):
                            examples = np.flatnonzero(ix & ((got > 0) == hit) & (m["lead"] >= 64))
                            rival = forecast["static"].max(1)
                            for k in examples[np.argsort((rival - chance)[examples])[:4]]:
                                f = frame.iloc[k]
                                print(
                                    "case",
                                    m["r"][k],
                                    f.demo,
                                    f["round"],
                                    f.seconds,
                                    m["tick"][k],
                                    "CT",
                                    who[k] + 1,
                                    "T",
                                    m["holder"][k] + 1,
                                    "entry",
                                    np.flatnonzero(m["entry"][k]) + 1,
                                    "actual",
                                    np.argwhere(target[k] > 0) + 1,
                                    "lead",
                                    m["lead"][k],
                                    "plant",
                                    m["delay"][k],
                                    "win",
                                    f.win,
                                    np.round(
                                        [rival[k], chance[k], p["failure"]["full"][k], p["failure"]["chain_full"][k]], 3
                                    ),
                                )

    for name in ("contest", "denied", "failure", "hold", "stopped"):
        for model in ["static", "full", "clock", "alarm", "ready"] + (
            ["chain_full"] if name in ("failure", "denied") else []
        ):
            for cut in (0.35, 0.5, 0.65):
                q = p[name][model]
                ix = first(test & (q >= cut), m["group"])
                if not ix.any():
                    continue
                if split == "strict" and model == "alarm" and name == "denied" and cut == 0.65:
                    for outcome in (1, 0):
                        selected = np.flatnonzero(ix & (m["lead"] >= 64) & (y[name] == outcome))
                        for a in selected[np.argsort(-q[selected])[:4]]:
                            f = frame.iloc[a]
                            print(
                                "challenge",
                                m["r"][a],
                                f.demo,
                                f["round"],
                                m["tick"][a],
                                "carrier",
                                m["holder"][a] + 1,
                                "group",
                                np.flatnonzero(m["entry"][a]) + 1,
                                "hit",
                                np.argwhere(target[a] > 0) + 1,
                                m["lead"][a],
                                "plant",
                                m["delay"][a],
                                "win",
                                f.win,
                                np.round(
                                    [bank[a] for bank in (p[name]["raw"], p[name]["clock"], p[name]["full"], q)], 3
                                ),
                            )
                rows.append(
                    dict(
                        split=split,
                        target=name,
                        scope=f"alert_{cut}",
                        model=model,
                        n=ix.sum(),
                        mean=q[ix].mean(),
                        rate=y[name][ix].mean(),
                        hits=y[name][ix].sum(),
                        timely=(y["late"][ix] & y[name][ix]).sum(),
                        failures=y["failure"][ix].sum(),
                        contest=y["contest"][ix].sum(),
                    )
                )


def main():
    frame, x, forms, pair, y, target, cv, m = build()
    print("cohort", len(frame), {q: int(v.sum()) for q, v in y.items()}, flush=True)
    rows = []
    for s in SPLITS:
        test, p = forecast(x, forms, y, cv[s])
        link = assign(pair, y, target, cv[s], m, test)
        branches(x, forms, y, cv[s], p, test)
        haz = hazards(x, forms, pair, y, target, cv[s], m, test, p)
        score(s, frame, test, p, link, y, target, m, rows, haz)
        print(s, test.sum(), flush=True)
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "target", "scope", "base", "model"]).any()
    out.to_csv(OUT / "danburitecue.csv", index=False, float_format="%.9f")
    summary = out.query("scope=='all' and base=='static' and model=='full'")
    print(summary.pivot(index="target", columns="split", values="gain").round(6))


if __name__ == "__main__":
    main()
