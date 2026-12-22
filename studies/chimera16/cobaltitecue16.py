"""Cobaltite. Do projected crossfires predict how a C4 fight ends?

All Titanite development wound clocks. Carrier outside the initial duel,
at least one living escort within 800 units. Keep the original eligibility
but use the first unique gun HP exchange strictly before a plant between
the group and another CT in ticks 1..192. The original CT is excluded.
Assign a two-second follow-up from that exchange, including the contact
tick. No additional censoring for deaths, plant or the end of a round.
Freeze holder and group membership. A late contact cannot censor the
unconditional forecast. Repeated episodes in one round can overlap.

Primary before fitting. Compare Support to Motion on summed 201-class
Brier. The 25 candidate pairs each have eight paths, formed from which
side hits first, CT death by exchange+128, T death by exchange+128.
Either death can follow the first hit by any cause. No unique exchange
is the final class. All models use the same held probability of a fight
and the same allocation across pairs. The comparison tests only fight
direction and consequences. They use the same pair forecasts.

At impact the sampled preplant gun wound has a unique shooter for the
victim after at least a second without gun damage on the victim. Deltagrid
requires a live shooter with a living ally and a surviving ally of the
victim near the shooter. An outside carrier means a different player from
either participant. At least one living escort is <800 units from that
carrier. Only opposing firearm HP exchanged between a T in that group
and a CT other than the original CT counts. No such unique exchange in
three seconds, including a tie or an early round ending, counts as none.
A death can be from any cause. Do not exclude a death after a plant or
an exchange at a late point in the round. Trade is a descriptive subset
of double losses. One participant kills the other by gun and a teammate
of the fallen player kills that killer by gun strictly later.

All limbs of each forecast use outer-training data only. Logistic
occurrence sees the Titanite state and projected opportunities. Given
an exchange, rank pairs by conditional logit on Motion. Learn three
logistic factors at the observed training pairs. CT first, then CT loss
given direction, then T loss given direction and CT loss. At evaluation
sum over all possibilities, with no keys from the later fight. Conditional
scores alone reveal the realized pair and are not all-clock forecasts.
Static includes prior aim, recent motion, resources and direct geometry.
Motion adds clipped wall and smoke probes, using Titanite trajectories
at 8, 16, 32 and 64 ticks at unchanged stance and gaze. Support adds
firing opportunities for a different candidate on either side at the
same projected times and competing enemies for the focal pair. Peer
cycles only Support terms through live candidate slots on each side.
Reverse flips the velocity extrapolation on both sides.

Sound adds possible pre-impact cues in ticks -47 through -16. Mask a
cue when a teammate or the candidate themself also emitted in the same
8-tick bin and channel. Use nominal 1850-unit gun and 1000-unit step
ranges at -16, then the change in angular alignment with that frozen
bearing. Include common emitter opportunities and turns on each side.
Wrong moves the source to another eligible teammate when possible.
Stale shifts the window and turn back 16 ticks. Missing emissions count
as absent. These are retrospective listener proxies with privileged
access to sources. No claim about hearing, coordination or causation.

Exploratory Joint variants also update the Motion ranking for additional
support or cue features with one Newton step at the fitted training
logits. Winning uses direct logistic and an alternative fit using the
eight path indicators plus no event in training. Average these conditional
prices with held forecasts at evaluation. Mean uses training-average
path shares given contact. Swap interchanges which side lost one player.
Names and occurrence remain fixed for both checks. Report T-win Brier.

Separate retrospective Oracle rows intentionally disclose successively
more held facts to the frozen Support price function, which is trained
only on other series. Reveal whether any qualifying contact happened,
then the actual pair, then which side hit first, then the real survival
state. This is a hindsight sensitivity analysis. These rows cannot serve
as forecasts or as a model-selection criterion.
Static and Motion refer to the downstream survival model, not the
contact forecaster. Logistic penalties are 100 for fate and 120 for
the clock and winner, with training standardization. Pair penalty 10.

Strict refits remove both teams, event and map. Teams allows shared
maps. Maps withholds one map. Overlapping development panels, no external
validation. All clocks equal, First keeps one qualifying wound per round.
Intervals bootstrap whole series 10,000 times at fixed predictions. Gains
are Brier reductions. Alerts name both opponents and fate in advance on
the first threshold crossing per round. Events are exact hits, Named is
any correct pair, When is median ticks to first damage on exact hits,
Clean counts a second to either participant's next shot or opposing
gun HP. Direct counts carrier involvement. Examples selected after
scoring. Team slots one-based, forecast lead and delays in ticks.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import OUT
from irokocue16 import logistic
from peonycue16 import slot
from petalitecue16 import first
from reefhelp16 import flash
from scheelitecue16 import pack, shift
from scipy.special import expit, softmax
from tidetail16 import intervals
from titanitecue16 import outcomes, predictors, rays, sample


def labels(z):
    y = outcomes(z)
    n = len(z["r"])
    ix = np.arange(n)
    e = np.load(OUT / "popfire-local.npz")["events"]
    lo, hi = np.searchsorted(e[:, 0], [z["r"], z["r"] + 1])
    count = hi - lo
    row = np.repeat(ix, count)
    k = np.arange(len(row)) + (lo + count - count.cumsum())[row]
    dt = e[k, 1] - z["tick"][row]
    a, b, gun, kind = e[k, 2:6].T
    prev = (dt >= -63) & (dt <= -16) & (a >= 0) & (((kind == 2) & (gun == 1)) | (kind == 3))
    emit = np.zeros((n, 10, 2, 6), bool)
    emit[row[prev], a[prev], kind[prev] - 2, (-dt[prev] - 16) // 8] = True
    dead = (dt > 0) & (dt <= 320) & (kind == 1) & (b >= 0)
    death = np.full((n, 10), 9999)
    np.minimum.at(death, (row[dead], b[dead]), dt[dead])
    gun_kill = dead & (gun == 1) & (a >= 0) & (a // 5 != b // 5)
    shooter = np.full((n, 10), -1)
    shooter[row[gun_kill], b[gun_kill]] = a[gun_kill]

    seen = y["contest"].any(1) & (z["when"] <= 192)
    d = z["threat"]
    t = z["opponent"]
    dt = death[ix, d]
    tt = death[ix, t]
    assert (np.minimum(dt[seen], tt[seen]) >= z["when"][seen]).all()
    end = z["when"] + 128
    ct_loss = (dt <= end) & seen
    t_loss = (tt <= end) & seen
    # First hit can be rewarded with a trade or overturned by another player.
    reply_ct = ct_loss & t_loss & (tt < dt) & (shooter[ix, t] == d) & (shooter[ix, d] >= 0)
    reply_t = ct_loss & t_loss & (dt < tt) & (shooter[ix, d] == t) & (shooter[ix, t] >= 0)
    state = 4 * z["ct"].astype(int) + 2 * ct_loss + t_loss
    k = (d - 5) * 5 + t
    assert z["link"].reshape(n, -1)[seen, k[seen]].all()
    z.update(
        active_event=seen,
        pair=k,
        role=state,
        ct_loss=ct_loss,
        t_loss=t_loss,
        emitted=emit,
        ct_down=dt,
        t_down=tt,
        trade=reply_ct | reply_t,
        killed_by=shooter,
    )
    print("events", len(ix), seen.sum(), np.bincount(state[seen]), (reply_ct | reply_t).sum(), flush=True)


def packet(z, offset):
    # 4 consecutive 8-tick bins ending 16 or 32 ticks before impact.
    x = z["x"]
    moment = 2 if offset == 0 else 1
    past = x[:, moment]
    current = x[:, -1] if offset == 0 else x[:, 2]
    valid = z["live"]
    here = past[:, :, :3]
    delta = here[:, None] - here[:, :, None]
    reach = np.linalg.norm(delta, axis=-1)
    bearing = np.rad2deg(np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]))
    aim0 = past[:, :, 3, None]
    aim1 = current[:, :, 3, None]

    def err(aim):
        return abs((bearing - aim + 180) % 360 - 180)

    gain = ((err(aim0) - err(aim1)) / 35).clip(-1, 1)
    center = np.exp(-err(aim1) / 20)
    events = z["emitted"][:, :, :, offset : offset + 4]
    # Self and friendly masks. Distances at the end of the cue window.
    near = reach[:, :, :, None] <= np.array([1850, 1000])
    same = (np.arange(10)[:, None] // 5) == (np.arange(10) // 5)
    sound = near[:, :, :, :, None] & events[:, None]
    friendly = (sound & same[None, :, :, None, None]).any(2)
    alive = valid[:, :, None] & valid[:, None, :]
    pulse = (sound & ~friendly[:, :, None]).any(-1) & alive[:, :, :, None] & ~same[None, :, :, None]
    common = pulse.any(3)
    # Did a second ally in the carrier group or eligible defense get the
    # same proxy and turn toward that particular source?
    mask = np.c_[z["team"], z["valid"]]
    update = common * gain.clip(min=0) * mask[:, :, None]
    active = (common & mask[:, :, None]).astype(int)
    other = active.sum(1)[:, None] - active
    support = update.sum(1)[:, None] - update
    return pack(
        pulse[..., 0],
        pulse[..., 1],
        common * gain,
        common * center,
        common * (other > 0),
        common * support * gain.clip(min=0),
    )


def features(z, project):
    base, extra, _ = predictors(z, project)
    x = z["x"][:, -1]
    old = z["x"][:, 2]
    curr = degrees(x)
    prev = degrees(old)
    blind = flash(z)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & ~blind
    open_now = z["wall"][:, 1] & ~z["screen"][:, 1] & ~blind[:, :, None]
    live = z["live"]
    n = len(x)
    link = z["link"]
    carrier = z["carry"][:, None, :5]
    speed = np.linalg.norm(z["speed"], axis=2) / 31.25
    vel = z["speed"]
    v = x[:, None, :5, :3] - x[:, 5:, None, :3]
    dist = np.linalg.norm(v, axis=3)
    gap = np.exp(-dist / 800)
    unit = v / dist[:, :, :, None].clip(min=1)
    toward = ((vel[:, 5:, None] - vel[:, None, :5]) * unit).sum(-1) / 31.25
    line = open_now[:, 5:, :5]
    back = open_now[:, :5, 5:].transpose(0, 2, 1)
    a = np.exp(-curr[:, 5:, :5] / 20)
    b = np.exp(-curr[:, :5, 5:].transpose(0, 2, 1) / 20)
    a0 = np.exp(-prev[:, 5:, :5] / 20)
    b0 = np.exp(-prev[:, :5, 5:].transpose(0, 2, 1) / 20)
    p = pack(
        gap,
        gap**2,
        a,
        b,
        a * b,
        line,
        back,
        line * a,
        back * b,
        line * gap,
        back * gap,
        a0,
        b0,
        toward,
        gap * toward,
        carrier,
        z["active"][:, None, None] * carrier,
    )
    resources = pack(
        x[:, :, 5] / 100,
        x[:, :, 6] / 100,
        x[:, :, 7] / 5000,
        ready,
        x[:, :, 9],
        x[:, :, 10],
        blind,
        speed,
        z["emit"][:, 1, :, 0].clip(0, 5) / 5,
        z["emit"][:, 1, :, 1].clip(0, 3) / 3,
    )
    broadcast = lambda v: np.broadcast_to(v, (*link.shape, v.shape[-1]))
    static = np.concatenate([p, broadcast(resources[:, 5:, None]), broadcast(resources[:, None, :5])], 3)
    decay = np.array([1, 0.9, 0.72, 0.45])

    def geometry(raw):
        fire, answer, aim, return_aim = np.moveaxis(raw, 4, 0)
        fore = fire * ready[:, 5:, None, None]
        rear = answer * ready[:, None, :5, None]
        move = pack(
            (fire * decay).max(3),
            (answer * decay).max(3),
            fire.mean(3),
            answer.mean(3),
            (aim * decay).max(3),
            (return_aim * decay).max(3),
            (fore * aim * decay).max(3),
            (rear * return_aim * decay).max(3),
            fire.max(3) * a,
            answer.max(3) * b,
        )

        def buddy(threat, axis):
            # Leave the active line out of each support count.
            return np.maximum(0, threat.sum(axis, keepdims=True) - threat)

        ct = fore * (0.1 + 0.9 * aim) * link[:, :, :, None]
        t = rear * (0.1 + 0.9 * return_aim) * link[:, :, :, None]
        ct_support = buddy(ct, 1)
        t_support = buddy(t, 2)
        # How often are two options available to the same actor?
        distraction = buddy(ct, 2)
        separate = buddy(t, 1)
        contact = np.maximum(aim, return_aim)

        def peak(v):
            return (v * decay).max(3)

        help_ = pack(
            peak(ct_support),
            peak(t_support),
            peak(distraction),
            peak(separate),
            peak(ct_support * contact),
            peak(t_support * contact),
            peak(ct * ct_support),
            peak(t * t_support),
            peak(ct_support / (1 + t_support)),
            peak(t_support / (1 + ct_support)),
            ((ct_support > 0) * fire).mean(3),
            ((t_support > 0) * answer).mean(3),
        )
        return move, help_

    def cat(*cols):
        return np.concatenate(cols, axis=3)

    m, ally = geometry(project["forward"])
    reverse, back_ally = geometry(project["reverse"])
    motion = cat(static, m)
    full = cat(motion, ally)

    def bearings(offset, wrong=False):
        z0 = packet(z, offset)
        ct = z0[:, 5:, :5]
        t = z0[:, :5, 5:].transpose(0, 2, 1, 3)
        if wrong:
            idx = np.arange(n)[:, None, None]
            slots = np.arange(5)[None, :, None]
            ct = ct[idx, slots, shift(z["team"])[:, None, :]]
            t = t[idx, shift(z["valid"])[:, :, None], np.arange(5)[None, None, :]]
        return cat(ct, t)

    recent = bearings(0)
    prior = bearings(2)
    wrong = bearings(0, True)
    # Historical poses for dead or ineligible players are never ranked.
    idx = np.arange(n)[:, None, None]
    other = ally[idx, shift(z["valid"])[:, :, None], shift(z["team"])[:, None, :]]
    data = dict(
        static=static,
        motion=motion,
        support=full,
        reverse=cat(static, reverse, back_ally),
        peer=cat(motion, other),
        sound=cat(full, recent),
        stale=cat(full, prior),
        wrong=cat(full, wrong),
    )
    values = {k: v.reshape(n, 25, -1).astype(float) for k, v in data.items()}
    # Hold the initial clock forecast fixed. Include roster resources in prices.
    total = resources * live[:, :, None]
    census = np.column_stack([total[:, :5].sum(1), total[:, 5:].sum(1)])
    agg = np.column_stack([base, extra["forward"]])
    assert all(np.isfinite(v).all() for v in values.values())
    return values, agg, np.column_stack([agg, census])


def rank_beta(x, mask, target):
    row, col = np.where(mask)
    starts = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    obs = x[np.arange(len(x)), target].sum(0)
    assert mask[np.arange(len(x)), target].all() and len(starts) == len(x)
    a = x[row, col]
    beta = np.zeros(a.shape[1])
    penalty = 10.0
    for _ in range(12):
        logit = a @ beta
        prob = np.exp(logit - np.maximum.reduceat(logit, starts)[row])
        prob /= np.add.reduceat(prob, starts)[row]
        weighted = a * prob[:, None]
        mu = np.add.reduceat(weighted, starts, axis=0)
        grad = obs - mu.sum(0) - penalty * beta
        if abs(grad).max() < 0.001:
            return beta
        curvature = a.T @ weighted - mu.T @ mu
        curvature.flat[:: len(beta) + 1] += penalty
        beta += np.linalg.solve(curvature, grad)
    raise ValueError("candidate rank failed to converge")


def scaled(x, mask):
    train = x[mask]
    return np.c_[np.ones(len(x)), ((x - train.mean(0)) / train.std(0).clip(0.025)).clip(-5, 5)]


def adjust(data, roles, x, mask, target, beta, use, test):
    # Exploratory pair-allocation update only. Hold the motion score fixed.
    learn = x[use]
    valid = mask[use]
    base = softmax(np.where(valid, learn @ beta, -np.inf), axis=1)
    row, col = np.where(valid)
    ix = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    labels = target[use]
    p = base[row, col]
    err = (col == labels[row]).astype(float) - p
    for tag, dest in roles.items():
        extra = data[tag][:, :, x.shape[-1] :]
        f = extra[use][row, col]
        weighted = p[:, None] * f
        expected = np.add.reduceat(weighted, ix, axis=0)
        cov = f.T @ weighted - expected.T @ expected
        cov.flat[:: len(cov) + 1] += 10
        extension = np.linalg.solve(cov, f.T @ err)
        score = x[test] @ beta + extra[test] @ extension
        dest[test] = softmax(np.where(mask[test], score, -np.inf), axis=1)


def shared(z, data, rate, price, plans):
    x = data["motion"]
    roles = {k: np.zeros((len(x), 25)) for k in ["support", "sound", "wrong", "stale"]}
    n = len(x)
    legal = z["link"].reshape(n, 25)
    event = z["active_event"]
    names = np.zeros((n, 25))
    direct = np.zeros(n)
    prices = np.zeros((n, 9))
    mean_price = np.zeros(n)
    states = np.eye(9)[np.where(event, z["role"], 8)]
    for a, b in plans:
        design = scaled(rate, a)
        beta = logistic(design[a], event[a], penalty=120)
        seen = expit(design[b] @ beta)
        use = a & event
        who = rank_beta(x[use], legal[use], z["pair"][use])
        names[b] = seen[:, None] * softmax(np.where(legal[b], x[b] @ who, -np.inf), axis=1)
        adjust(data, roles, x, legal, z["pair"], who, use, b)
        base = scaled(price, a)
        direct[b] = expit(base[b] @ logistic(base[a], z["won"][a], penalty=120))
        # On the training events alone the trajectory may be observed.
        full = np.c_[base[a], states[a] * 3]
        beta = logistic(full, z["won"][a], penalty=120)
        prices[b] = expit((base[b] @ beta[:-9])[:, None] + 3 * beta[-9:])
        mean_price[b] = seen * (prices[b, :8] @ states[use, :8].mean(0)) + (1 - seen) * prices[b, 8]
    assert np.all((names.sum(1) > 0) & (names.sum(1) < 1))
    return names, direct, prices, mean_price, roles


def endings(z, features, plans):
    n, k, width = features.shape
    p = np.zeros((n, k, 8))
    ix = np.arange(n)
    event = z["active_event"]
    observed = features[ix, z["pair"]]
    actual = np.column_stack([z["ct"], z["ct_loss"], z["t_loss"]]).astype(float)
    # Ridge logistic binary factors. Evaluate every branch before averaging.
    for tr, te in plans:
        a = tr & event
        xx = observed[a]
        mu = xx.mean(0)
        sig = xx.std(0).clip(0.05)
        train = np.c_[np.ones(len(xx)), ((xx - mu) / sig).clip(-5, 5)]
        valid = ((features[te] - mu) / sig).clip(-5, 5)
        joint = np.ones((te.sum(), k, 8))
        path = np.arange(8)
        previous = (path[:, None] // np.array([4, 2, 1])) % 2
        for i in range(3):
            full = np.c_[train, actual[a, :i] * 3]
            beta = logistic(full, actual[a, i], penalty=100)
            base = beta[0] + valid @ beta[1 : width + 1]
            prior = previous[:, :i] @ (beta[1 + width :] * 3)
            q = expit(base[:, :, None] + prior)
            joint *= np.where(previous[:, i], q, 1 - q)
        p[te] = joint
    np.testing.assert_allclose(p.sum(2), 1.0)
    return p


def score(rows, z, split, data, rate, price):
    plans = z["cv"][split]
    names, direct, prices, mean, adjusted = shared(z, data, rate, price, plans)
    n = len(names)
    ix = np.arange(n)
    full = np.ones(n, bool)
    e = z["active_event"]
    pair = z["pair"]
    role = z["role"]
    power = names.sum(1)
    total = np.zeros((n, 25, 8), float)
    total[e, pair[e], role[e]] = 1
    assert np.all(total.sum((1, 2)) == e)
    laws = {}
    for k, x in data.items():
        q = endings(z, x, plans)
        laws[k] = q * names[:, :, None]
        if k in adjusted:
            laws["joint_" + k] = q * adjusted[k][:, :, None] * power[:, None, None]
    brier = {}
    prices_win = dict(direct=direct, mean=mean)
    deaths = np.eye(4)[role % 4] * e[:, None]
    direction = np.eye(2)[role // 4] * e[:, None]
    truth = np.eye(8)[role]
    for key, q in laws.items():
        np.testing.assert_allclose(q.sum((1, 2)), power, atol=1e-8)
        aggregate = q.sum(1)
        event_loss = (power - e) ** 2
        p = aggregate.reshape(n, 2, 4)
        prices_win[key] = (aggregate * prices[:, :8]).sum(1) + (1 - power) * prices[:, 8]

        def record(name, v, k=key):
            brier.setdefault(name, {})[k] = v

        record("joint", ((q - total) ** 2).sum((1, 2)) + event_loss)
        record("direction", ((p.sum(2) - direction) ** 2).sum(1) + event_loss)
        record("survival", ((p.sum(1) - deaths) ** 2).sum(1) + event_loss)
        record("both", (p[:, :, 3].sum(1) - deaths[:, 3]) ** 2)
        record("pair", ((q.sum(2) - total.sum(2)) ** 2).sum(1) + event_loss)
        record("opener_and_loss", ((aggregate - truth * e[:, None]) ** 2).sum(1) + event_loss)
        # Diagnostic only. Reveal which pair actually fought, not direction.
        branch = q[ix, pair]
        branch = branch / branch.sum(1, keepdims=True).clip(min=1e-15)
        record("conditional", ((branch - truth) ** 2).sum(1))
        record("ct_first", (branch[:, 4:].sum(1) - z["ct"]) ** 2)
        if key == "support":
            # Retrospective attribution only, no observed selection reaches laws.
            given_event = aggregate / power[:, None]
            right_side = np.arange(8)[None, :] // 4 == z["ct"][:, None]
            direction_only = branch * right_side
            direction_only = direction_only / direction_only.sum(1, keepdims=True).clip(min=1e-15)
            for t, pay in [("event", given_event), ("pair", branch), ("direction", direction_only), ("state", truth)]:
                prices_win["oracle_" + t] = np.where(e, (pay * prices[:, :8]).sum(1), prices[:, 8])
            swap = np.array([0, 2, 1, 3, 4, 6, 5, 7])
            prices_win["swap"] = (aggregate[:, swap] * prices[:, :8]).sum(1) + (1 - power) * prices[:, 8]
    brier["win"] = {k: (q - z["won"]) ** 2 for k, q in prices_win.items()}
    contrasts = [
        ("motion", "support"),
        ("static", "motion"),
        ("static", "support"),
        ("peer", "support"),
        ("reverse", "support"),
        ("support", "sound"),
        ("wrong", "sound"),
        ("stale", "sound"),
        ("support", "joint_support"),
        ("motion", "joint_support"),
        ("joint_support", "joint_sound"),
        ("joint_wrong", "joint_sound"),
        ("joint_stale", "joint_sound"),
    ]
    for target, bank in brier.items():
        use = e if target in ["conditional", "ct_first"] else full
        pairs = contrasts.copy()
        if target == "win":
            pairs += [("direct", k) for k in ["motion", "support", "sound", "joint_support", "mean", "swap"]]
            pairs += [("swap", "support"), ("mean", "support")]
        if target == "pair":
            pairs = pairs[8:]
        if split != "strict":
            pairs = [
                (a, b)
                for a, b in pairs
                if a in ["static", "motion", "direct", "support", "joint_support", "mean", "swap"]
            ]
        report(rows, split, target, z["frame"], bank, use, pairs)
        if target in ["joint", "win"] and split == "strict":
            one = np.isin(ix, first(z, power, 0))
            report(rows, split, target + "_first", z["frame"], bank, one, pairs)
    report(
        rows,
        split,
        "hindsight",
        z["frame"],
        brier["win"],
        full,
        [
            ("support", "oracle_event"),
            ("oracle_event", "oracle_pair"),
            ("oracle_pair", "oracle_direction"),
            ("oracle_direction", "oracle_state"),
            ("support", "oracle_state"),
        ],
    )
    if split == "strict":
        calls(rows, z, laws, prices_win)


def report(rows, split, target, frame, bank, m, pairs):
    n = m.sum()
    diff = np.column_stack([bank[a][m] - bank[b][m] for a, b in pairs])
    ci = intervals(frame.iloc[m], np.ones(n) / n, diff)
    for j, (a, b) in enumerate(pairs):
        record = dict(
            split=split,
            target=target,
            n=n,
            reference=a,
            model=b,
            base=bank[a][m].mean(),
            brier=bank[b][m].mean(),
            gain=diff[:, j].mean(),
            **{k: v[j] for k, v in ci.items()},
        )
        rows.append(record)
        if (
            b == "support"
            and (
                (target == "win" and a == "direct")
                or (target in ["joint", "conditional", "survival"] and a == "motion")
            )
        ) or (b == "joint_sound" and target == "pair"):
            print(
                split,
                target,
                n,
                a,
                b,
                *[round(record[k], 7) for k in ["base", "brier", "gain", "series_low", "series_high"]],
                flush=True,
            )


def calls(rows, z, laws, prices):
    e = z["active_event"]
    for label, cut, cases in [
        ("ct_only_survives", 0.15, [1, 5]),
        ("t_only_survives", 0.12, [2, 6]),
        ("both_fall", 0.06, [3, 7]),
    ]:
        for key in ["motion", "support", "joint_sound"]:
            v = laws[key][:, :, cases].sum(2)
            pred = v.argmax(1)
            p = v.max(1)
            use = first(z, p, cut)
            if not len(use):
                continue
            ok = e & (z["pair"] == pred)
            hit = use[ok[use] & np.isin(z["role"][use], cases)]
            rows.append(
                dict(
                    split="strict",
                    target=label,
                    model=key,
                    n=len(use),
                    threshold=cut,
                    expected=p[use].sum(),
                    events=len(hit),
                    named=ok[use].sum(),
                    when=np.median(z["when"][hit]) if len(hit) else None,
                    clean=(z["lead"][hit] >= 64).sum(),
                    trade=z["trade"][hit].sum(),
                    direct=z["direct"][hit].sum(),
                    won=z["won"][hit].sum(),
                )
            )
            if key == "support":
                static = laws["motion"][:, :, cases].sum(2)[use, pred[use]]
                rank = p[use] - static + 0.02 * (z["lead"][use] >= 32)
                for good in [True, False]:
                    keep = np.isin(use, hit) == good
                    for a in use[keep][np.argsort(-rank[keep])[: 2 if good else 1]]:
                        rec = z["frame"].iloc[a]
                        print(
                            "example",
                            label,
                            good,
                            rec.demo,
                            rec["round"],
                            z["r"][a],
                            z["tick"][a],
                            *[slot(z[k][a]) for k in ["i", "j", "c"]],
                            slot(pred[a] // 5 + 5),
                            slot(pred[a] % 5),
                            *[int(z[k][a]) for k in ["lead", "when", "ct", "ct_down", "t_down", "trade", "won"]],
                            round(p[a], 3),
                            round(laws["motion"][a, pred[a], cases].sum(), 3),
                            round(prices["direct"][a], 3),
                            round(prices[key][a], 3),
                            flush=True,
                        )


def main():
    z = sample()
    labels(z)
    raw = rays(z)
    data, rate, prices = features(z, raw)
    rows = []
    for split in z["cv"]:
        score(rows, z, split, data, rate, prices)
    pd.DataFrame(rows).to_csv(OUT / "cobaltitecue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
