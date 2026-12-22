"""Petalite. Which teammate can answer a first injury before the fight starts?

Development spectator study. Quiet preplant Monazite clocks with at least
two live players on each side and an opposing pair within 1200 units.
No gun discharge or opposing positive damage on ticks -63..0. Pick neither
the real first attacker nor the upcoming victim at prediction time.

Fixed primary. Forecast the ordered pair (wounded player, first teammate
to answer) among 40 possibilities plus none, strict summed Brier. The
first unique opposing gun hit in ticks 1..192 starts the exchange. Require
positive gun HP from a distinct teammate on that exact assailant in the
next 128 ticks and >=64 ticks after the initial pause. Choose the earliest
teammate, even if the wounded player answered on their own first. Tied
answers, faster replies, ties at first injury, no hits or early ends with
no answer are none. No future survival or engagement filters. Primary
compares Shared, with simultaneous projected openings to the same enemy,
against Separate, which knows proximity, movement, weapons and best enemy
lines for each of the two players. Keep occurrence fixed. No claim about
communication, purpose or what someone perceived.

At the pause, fit logistic forecasts of a first wound and of an answer
given a wound, using aggregate geometry and no realized identity in either
model. Fit conditional logits over all valid roles on training replies.
Unconditional evaluation includes the no-reply state. Distance includes
buddy range, prior movement, orientation, readiness and opponent range.
Separate adds each player's own best pressure and exposure, including
joint motion against each opponent, without linking common adversaries.
Shared links these individual threat scores across the same adversary.
Forward projects both players' previous quarter-second movement up to
one second with static wall checks, current aim and smokes from Triggerpath.
Wrong rotates the opponent on the helper side of that linkage, Fixed
uses static lines, Frozen holds one actor, Reverse reverses projections
and Lag uses past aim. Report adds common steps under Prehnite's range
and masking proxy for ticks -47..-16 and turn toward that bearing since
tick -16. Older shifts this by 32 ticks. Misheard changes opponent.
These controls affect only the added terms. Steps are emission proxies.

Exploratory follow-up. Injury fits initial victim odds on all training
first wounds. Responder reweights each hypothetical victim by the
trained chance of a reply in that situation. Both marginalize over
hypothetical victims and use conditional helper choice. Native also
lets those branches set the answer rate. Follow-up labels apply the
same rank assumptions with task-specific occurrence models. Quiet
requires >=32 ticks to any gunshot or hostile HP, Clean >=64 ticks to
the helper's first gunshot. Rescue requires victim survival to tick
+320 or round end. Trade requires the original attacker killing the
victim before the answering teammate kills that attacker by +320.
Success means either, Converted adds the wounded side winning. Neither
assumes causation. An answer can precede death on a traded outcome.

Integrated evaluates prospective compound outcomes (first injury to a
player AND the indicated follow-up), summing over all initial victim
possibilities. Outcome means that injured player's team wins, jointly
with first injury. It does not forecast the winning side alone.
Observed_victim and Observed_band evaluate the earlier inputs at the
actual future victim only, for diagnosis. Spacing includes victim
pressure and nearest-ally summary, Solo adds allies' separate opportunities,
Safety adds joint coverage. Prompt is any teammate gun discharge in
the second after injury regardless of target. Rapid is the first unique
teammate gun answer on the actual attacker within one second of the
injury with no minimum lead. Loss is victim death through +320. Bands
split held answer chances at their median in each distance range.
Alerts are the first qualifying clock in each round at each threshold.
Lead is median time to answer on correct calls. Strict disallows shared
event, team or map. Teams allows map overlap. Maps blocks only map.
Positive gain means lower Brier, summed over classes where relevant.
Intervals use 10,000 whole-series resamples with held predictions fixed.
Secondary analyses exploratory. Example outcomes selected by handoff
type to illustrate the possibilities. No independent confirmation.
"""

import numpy as np
import pandas as pd
from edgepick16 import fit
from history16 import OUT
from irokocue16 import logistic
from monazitecue16 import load
from peonycue16 import slot
from prehnitecue16 import packets
from scipy.special import expit, softmax
from tidetail16 import intervals

V, H = np.where((np.arange(10)[:, None] // 5 == np.arange(10) // 5) & ~np.eye(10, dtype=bool))


def sample():
    u, f = load()
    k = np.flatnonzero(f["state"][:, :25, 0].max(1) >= np.exp(-1200 / 900))
    a = 2 * k
    z = {
        key: u[key][a]
        for key in [
            "absolute",
            "r",
            "tick",
            "lead",
            "shot",
            "history",
            "kill",
            "death",
            "damage",
            "snap",
            "group",
            "live",
        ]
    }
    z.update(frame=u["frame"].iloc[a].reset_index(drop=True), folds=u["folds"])
    z["valid"] = z["live"][:, V] & z["live"][:, H]
    assert z["valid"].any(1).all()
    g = np.load(OUT / "finepose-local.npy", mmap_mode="r")[u["absolute"][::2]]
    for j in range(1, 17):
        missing = u["live"][::2] & (g[:, j, :, 5] <= 0)
        g[:, j][missing] = g[:, j - 1][missing]
    reports = packets(u, g)[k]
    z.update(pos=g[k], packet=reports)
    return z, {name: v[k] for name, v in f.items()}


def events(z):
    hits = z["damage"]
    n = len(hits)
    q = np.arange(n)
    age = hits.min(1)
    first = (age <= 192) & ((hits == age[:, None]).sum(1) == 1)
    edge = hits.argmin(1)
    shooter = edge // 5
    injured = edge % 5 + 5 * (shooter < 5)
    log = np.load(OUT / "popfire-local.npz")["events"]
    raw = log[
        (log[:, 2] >= 0)
        & (log[:, 4] == 1)
        & (log[:, 5] == 0)
        & (log[:, 6] > 0)
        & (log[:, 3] >= 0)
        & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    r = z["r"]
    a, b = np.searchsorted(raw[:, 0], [r, r + 1])
    m = b - a
    row = np.repeat(q, m)
    event = np.arange(len(row)) + (a + m - m.cumsum())[row]
    lag = raw[event, 1] - z["tick"][row]
    i, j = raw[event, 2:4].T
    wound = np.full(n, 193)
    observed = (lag > 0) & (lag <= 192)
    np.minimum.at(wound, row[observed], lag[observed])
    np.testing.assert_array_equal(wound, age)
    after = first[row] & (lag > age[row]) & (lag <= age[row] + 128) & (j == shooter[row]) & (i != injured[row])
    reply = np.full((n, 10), 999)
    np.minimum.at(reply, (row[after], i[after]), lag[after])
    at = reply.min(1)
    actor = reply.argmin(1)
    yes = (at <= 320) & ((reply == at[:, None]).sum(1) == 1)
    assert first[yes].all()
    named = yes & (at >= 64)
    pair = (injured[:, None] == V) & (actor[:, None] == H)
    target = named[:, None] & pair
    np.testing.assert_array_equal(target.sum(1), named.astype(int))
    assert not (target & ~z["valid"]).any()
    die = z["death"][q, injured]
    loss = z["death"][q, actor]
    stopped = z["kill"][q, actor, shooter]
    killed = z["kill"][q, shooter, injured]
    fire = z["shot"][q, actor]
    win = z["frame"].win.to_numpy(bool) == (injured < 5)
    # Secondary follow-up labels through +320. Survival is observed until
    # the end of the round if it ended before this horizon.
    rescue = die > 320
    trade = (killed < stopped) & (stopped <= 320)
    y = dict(
        reply=named,
        quiet=named & (z["lead"] >= 32),
        clean=named & (fire >= 64),
        safe=named & (loss > 320),
        rescue=named & rescue,
        trade=named & trade,
        double=named & (loss <= 320) & ~rescue,
        success=named & (rescue | trade),
        converted=named & (rescue | trade) & win,
        defeat=first & (killed <= 320) & ~yes,
        opening=first,
    )

    # First gun discharge after the wound by someone on the wounded
    # player's side other than that person. It need not target the attacker.
    shot = log[(log[:, 2] >= 0) & (log[:, 4] == 1) & (log[:, 5] == 2)]
    start, end = np.searchsorted(shot[:, 0], [r, r + 1])
    count = end - start
    repeat = np.repeat(q, count)
    loc = np.arange(len(repeat)) + (start + count - count.cumsum())[repeat]
    relative = shot[loc, 1] - z["tick"][repeat] - age[repeat]
    speaker = shot[loc, 2]
    assist = (
        first[repeat]
        & (relative > 0)
        & (relative <= 64)
        & (speaker != injured[repeat])
        & (speaker // 5 == injured[repeat] // 5)
    )
    prompt = np.zeros(n, bool)
    prompt[repeat[assist]] = True
    y.update(prompt=prompt, rapid=yes & ((at - age) <= 64), outcome=first & win, loss=first & (die <= 320))
    z.update(
        answer=actor,
        actor=shooter,
        victim=injured,
        at=at,
        fire=fire,
        age=age,
        die=die,
        loss=loss,
        stopped=stopped,
        killed=killed,
        win=win,
        target=target,
        pair=pair,
    )
    return y


def features(z, f):
    n = len(z["r"])
    s = f["state"].reshape(n, 10, 5, -1)
    a = np.arange(10)[:, None]
    e = np.arange(5)[None, :] + 5 * (a < 5)
    link = np.minimum(a, e) * 5 + np.maximum(a, e) - 5
    g = f["x"][:, link]
    h = z["snap"]
    live = z["live"]
    near, aim, foe = s[..., 0], s[..., 2], s[..., 3]
    view, other = s[..., 9], s[..., 10]
    ready = s[..., 16]

    # Invalid actor versus enemy links already have zero geometry.
    def bank(*arr):
        return np.stack(arr, -1).astype("f")

    def peak(v):
        return v.max(2)

    def overall(v):
        return v.max((1, 2))

    def density(v):
        return v.sum((1, 2))

    def yaw(t):
        return z["pos"][:, t, :, 3]

    def turn(idx):
        p = z["pos"][:, idx]
        xy = p[:, e, :2] - p[:, a, :2]
        bearing = np.rad2deg(np.arctan2(xy[..., 1], xy[..., 0]))

        def err(look):
            return np.abs((bearing - look[:, :, None] + 180) % 360 - 180)

        before = err(yaw(idx))
        after = err(yaw(idx + 2))
        return (before - after).clip(-40, 40) / 40 * np.exp(-after / 20) * (near > 0)

    actor = bank(
        peak(near),
        peak(aim),
        peak(foe),
        peak(view),
        peak(other),
        peak(near * aim),
        peak(near * foe),
        peak(ready),
        peak(g[..., 2]),
        peak(g[..., 4]),
        peak(g[..., 2] * aim),
        peak(g[..., 2] * foe),
        h[:, :, 5] / 100,
        h[:, :, 7] / 5000,
        peak(s[..., 22]),
    )
    dist = np.linalg.norm(h[:, V, :3] - h[:, H, :3], axis=-1)
    old = z["pos"][:, -5]
    lagdist = np.linalg.norm(old[:, V, :3] - old[:, H, :3], axis=-1)
    space = np.exp(-dist / 500)
    facing = np.cos(np.deg2rad(yaw(-1)[:, V] - yaw(-1)[:, H]))
    closing = ((lagdist - dist) / 180).clip(-1, 1)
    nearest = np.where(z["valid"], dist, np.inf).reshape(n, 10, 4).argmin(2)
    close = (nearest[:, :, None] == np.arange(4)).reshape(n, 40)
    z["distance"] = dist
    z["closest"] = close
    base = bank(
        space,
        space**2,
        close,
        closing,
        facing,
        facing * space,
        peak(near)[:, V],
        peak(near)[:, H],
        peak(ready)[:, H],
        peak(ready)[:, V],
    )
    own = np.concatenate([base, actor[:, V], actor[:, H]], axis=2)

    # same direction supplies a plausible angle on a foe. Against predicts
    # that foe's current pressure on the putative wounded teammate.
    def live_role(m):
        return m * z["valid"]

    def control(v, j, wrong):
        if not wrong:
            return v[:, j]
        col = np.broadcast_to(np.arange(5), near.shape)
        for shift in range(4, 0, -1):
            cand = (np.arange(5) + shift) % 5
            col = np.where(near[:, :, cand] > 0, cand, col)
        wrong = np.take_along_axis(v, col, axis=2)
        return wrong[:, j]

    def join(m, extra=False):
        reverse = m == "reverse"
        path = f["back"][:, link] if reverse else g
        if m == "frozen":
            opening = path[..., 7]
            aligned = path[..., 8]
        elif m == "fixed":
            opening = s[..., 13] * (s[..., 15] == 0)
            aligned = np.maximum(view * aim, other * foe)
        else:
            opening = path[..., 2]
            aligned = path[..., 4]
        toward = aim if m != "lag" else s[..., 7]
        from_ = foe if m != "lag" else s[..., 8]
        risk = near * (0.25 + 0.75 * from_) + 0.7 * other + 0.7 * opening * (0.3 + 0.7 * from_) + 0.5 * aligned
        assist = near * (0.25 + 0.75 * toward) + 0.7 * view + 0.7 * opening * (0.3 + 0.7 * toward) + 0.5 * aligned
        act = risk[:, V]
        aid = control(assist, H, m == "wrong")
        watch = control(toward, H, m == "wrong")
        reach = control(opening, H, m == "wrong")
        joint = act * aid
        same = opening[:, V] * reach
        fields = bank(
            peak(joint),
            peak(act * watch),
            peak(act * reach),
            peak(same),
            peak(same * from_[:, V]),
            peak(same * watch),
            peak(joint * ready[:, H]),
            peak(joint * ready[:, V]),
            peak(joint) * space,
            peak(act * aid * from_[:, V] * watch),
        )
        if extra:
            z["cofocus"] = joint.argmax(2) + 5 * (H < 5)
            z["strength"] = peak(joint)
        return fields

    joint = join("shared", True)
    forms = dict(distance=base, separate=own, shared=np.concatenate([own, joint], 2))
    for key in ["wrong", "fixed", "frozen", "reverse", "lag"]:
        forms[key] = np.concatenate([own, join(key)], 2)

    msg = z["packet"][:, e, a]

    def context(low, t, flip=False):
        step = msg[:, :, :, low : low + 4].any(3)
        motion = turn(t)
        common = (msg[:, V, :, low : low + 4] & msg[:, H, :, low : low + 4]).any(3)
        relevant = step[:, H] & common
        if flip:
            relevant = control(step, H, True) & step[:, V]
        return bank(
            peak(step)[:, V],
            peak(step)[:, H],
            peak(relevant),
            peak(relevant * near[:, V]),
            peak(step * motion)[:, H],
            peak(motion)[:, V],
            peak(motion)[:, H],
            peak(relevant * motion[:, H]),
            peak(relevant * aim[:, H]),
            peak(relevant * foe[:, V]),
        )

    for name, c in (("report", context(4, -3)), ("older", context(0, -7)), ("misheard", context(4, -3, True))):
        forms[name] = np.concatenate([forms["shared"], c], 2)

    # Fit a single probability that some ordered reply exists. Use no
    # observed victim or attacker to estimate it, including in stage two.
    approach = g[..., 2]
    contact = g[..., 4]
    agg = np.c_[
        z["frame"].seconds.to_numpy(),
        np.minimum(-z["history"], 640),
        live.sum(1),
        overall(near),
        overall(near * aim),
        overall(aim),
        overall(aim * foe),
        overall(ready * near * aim),
        overall(view),
        overall(view * aim),
        overall(s[..., 13]),
        overall(s[..., 15]),
        overall(s[..., 7]),
        overall(approach),
        overall(contact),
        density(near * aim),
        density(view),
        density(approach),
        density(contact),
        density(near),
        overall(approach * aim),
        overall(g[..., 3]),
        overall(g[..., 7]),
        overall(g[..., 1]),
        overall(g[..., 6]),
    ]
    secondary = joint * z["valid"][..., None]
    extra = np.c_[
        secondary.max(1),
        secondary[:, :, 0].sum(1),
        secondary[:, :, 3].sum(1),
        live_role(space).max(1),
        live_role(space).sum(1),
    ]
    # Exploratory conditional branch. Estimate the chance a player is
    # initially wounded on all first-injury clocks, including no response.
    # No realized victim is selected at inference.
    concern = bank(
        peak(foe * near),
        peak(aim * near),
        peak(foe * g[..., 2]),
        peak(aim * g[..., 2]),
        peak(foe * other),
        peak(aim * view),
        peak(s[..., 8]),
        peak(s[..., 7]),
        peak(s[..., 13]),
        peak(s[..., 15]),
        peak(s[..., 17]),
        peak(s[..., 24]),
        peak(s[..., 25]),
        (foe * near).sum(2),
        g[..., 2].sum(2),
        peak(g[..., 1]),
        peak(g[..., 7]),
        peak(f["forward"][:, :, 1].reshape(n, 10, 5)),
    )
    z["vulnerable"] = np.concatenate([actor, concern], axis=2)
    active = z["valid"][..., None]
    ally = np.concatenate([base, actor[:, H], joint], axis=2) * active
    z["safety"] = np.concatenate([actor, ally.reshape(n, 10, 4, -1).max(2)], axis=2)
    z["spacing"] = np.concatenate([actor, ally[:, :, :10].reshape(n, 10, 4, -1).max(2)], axis=2)
    z["solo"] = z["safety"][:, :, : -joint.shape[2]]
    return forms, agg, np.c_[agg, extra]


def plans(z):
    return {split: [(a[z["group"]], b[z["group"]]) for a, b in folds] for split, folds in z["folds"].items()}


def rate(z, y, agg, extra, folds):
    bank = {}
    all_ = np.ones(len(agg), bool)
    for split, cv in folds.items():
        prob = {}
        for mask, X, labels in [
            (all_, agg, ["opening"]),
            (y["opening"], agg, ["simple"]),
            (y["opening"], extra, ["reply", "rescue", "trade", "safe", "converted", "quiet"]),
        ]:
            pred = {k: np.zeros(len(mask)) for k in labels}
            for tr, te in cv:
                av = X[mask & tr]
                mean, sd = av.mean(0), av.std(0).clip(min=0.025)
                xa = np.c_[np.ones(len(av)), np.clip((av - mean) / sd, -5, 5)]
                xb = np.c_[np.ones(te.sum()), np.clip((X[te] - mean) / sd, -5, 5)]
                for key in labels:
                    response = y["reply" if key == "simple" else key][mask & tr]
                    beta = logistic(xa, response, penalty=80)
                    pred[key][te] = expit(xb @ beta)
            prob.update(pred)
        bank[split] = {label: t * prob["opening"] for label, t in prob.items() if label != "opening"}
        bank[split]["opening"] = prob["opening"]
    return bank


def ranks(z, y, forms, folds):
    pred = {k: {} for k in folds}
    use = y["reply"]
    target = z["target"]
    for key, x in forms.items():
        for split, lst in folds.items():
            if split != "strict" and key not in ("distance", "separate", "shared", "wrong", "report"):
                continue
            p = np.zeros_like(target, dtype=float)
            for tr, te in lst:
                a = tr & use
                beta = fit(x[a], z["valid"][a], target[a])
                logit = x[te] @ beta
                p[te] = softmax(np.where(z["valid"][te], logit, -np.inf), axis=1)
            np.testing.assert_allclose(p.sum(1), 1)
            pred[split][key] = p
        print(key, flush=True)
    return pred


def conditional(z, y, forms, folds, rates, pred):
    # Second analysis after the first joint fit. Marginalise the initial
    # injury and reply instead of training both names jointly on 327 replies.
    n = len(z["r"])
    z["weights"] = {}
    v = z["victim"]
    first = np.eye(10)[v]
    witness = z["vulnerable"]
    support = z["safety"]
    valid = z["valid"].reshape(n, 10, 4)
    helper = forms["separate"].reshape(n, 10, 4, -1)
    choice = z["pair"].reshape(n, 10, 4)
    for split, cv in folds.items():
        ph = np.zeros((n, 10, 4))
        pv = np.zeros((n, 10))
        pa = np.zeros_like(pv)
        for a, b in cv:
            tr = a & y["opening"]
            coef = fit(witness[tr], z["live"][tr], first[tr])
            pv[b] = softmax(np.where(z["live"][b], witness[b] @ coef, -np.inf), axis=1)
            # Fit occurrence by realized target only on training incidents.
            x = support[tr, v[tr]].astype(float)
            mean, sd = x.mean(0), x.std(0).clip(min=0.025)
            train = np.c_[np.ones(len(x)), np.clip((x - mean) / sd, -5, 5)]
            beta = logistic(train, y["reply"][tr], penalty=100.0)
            pa[b] = expit((np.clip((support[b] - mean) / sd, -5, 5) @ beta[1:]) + beta[0])
            use = a & y["reply"]
            rank = fit(helper[use, v[use]], valid[use, v[use]], choice[use, v[use]])
            raw = helper[b] @ rank
            ph[b] = softmax(np.where(valid[b], raw, -1e8), axis=2)
        z["weights"][split] = pv * rates[split]["opening"][:, None]
        mass = pv * pa
        rates[split]["branch"] = rates[split]["opening"] * mass.sum(1)
        pred[split]["injury"] = (pv[:, :, None] * ph).reshape(n, -1)
        pred[split]["responder"] = (mass[:, :, None] * ph / mass.sum(1)[:, None, None]).reshape(n, -1)
        assert not (pred[split]["responder"][~z["valid"]] > 0).any()
        np.testing.assert_allclose(pred[split]["responder"].sum(1), 1)


def score(z, y, rates, pred):
    rows = []
    truth = z["target"].astype(float)
    all_ = np.ones(len(truth), bool)

    def compare(split, scope, task, actual, models, mask, tests):
        t = actual[mask]
        values = {}
        for name, u in models.items():
            p = u[mask]
            if t.ndim == 2:
                diff = p - t
                loss = (diff**2).sum(1) + diff.sum(1) ** 2
                named = t[np.arange(len(t)), p.argmax(1)].sum()
            else:
                loss = (p - t) ** 2
                named = np.nan
            values[name] = (loss, p.sum() / len(p), named)
        change = np.column_stack([values[base][0] - values[tag][0] for base, tag in tests])
        ci = intervals(z["frame"].iloc[mask], np.ones(len(t)) / len(t), change)
        for j, (base, tag) in enumerate(tests):
            loss, prob, hits = values[tag]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    target=task,
                    base=base,
                    model=tag,
                    n=len(t),
                    count=int(t.sum()),
                    rate=t.sum() / len(t),
                    forecast=prob,
                    brier=loss.mean(),
                    reference=values[base][0].mean(),
                    correct=hits,
                    prev=values[base][2],
                    gain=change[:, j].mean(),
                    series=ci["series_n"][j],
                    up=ci["series_up"][j],
                    low=ci["series_low"][j],
                    high=ci["series_high"][j],
                    omit=ci["series_omit_min"][j],
                )
            )

    for split, bank in pred.items():
        q = rates[split]
        tests = [
            ("separate", "shared"),
            ("wrong", "shared"),
            ("distance", "separate"),
            ("separate", "injury"),
            ("injury", "responder"),
            ("separate", "responder"),
            ("shared", "report"),
        ]
        if split == "strict":
            tests.extend(
                [
                    ("fixed", "shared"),
                    ("frozen", "shared"),
                    ("reverse", "shared"),
                    ("lag", "shared"),
                    ("older", "report"),
                    ("misheard", "report"),
                ]
            )
        for task in ["pair", "helper", "victim"]:

            def project(a, mode=task):
                if mode == "pair":
                    return a
                return a @ np.eye(10)[H if mode == "helper" else V]

            actual = project(truth)
            methods = {name: project(v) * q["reply"][:, None] for name, v in bank.items()}
            compare(split, "all", task, actual, methods, all_, tests)
            if task == "pair":
                compare(split, "reply_only", task, actual, bank, y["reply"], tests)
                methods["native"] = bank["responder"] * q["branch"][:, None]
                compare(split, "all", task, actual, methods, all_, [("separate", "native"), ("responder", "native")])
            if split == "strict" and task != "victim":
                for kind in ["quiet", "safe", "trade", "rescue", "converted"]:
                    sub = y[kind]
                    probs = {k: project(v) * q[kind][:, None] for k, v in bank.items()}
                    compare(
                        split,
                        "followup",
                        task + "_" + kind,
                        actual * sub[:, None],
                        probs,
                        all_,
                        [("separate", "shared"), ("distance", "separate"), ("separate", "responder")],
                    )
        compare(split, "any", "reply", y["reply"], q, all_, [("simple", "reply"), ("reply", "branch")])
    return rows


def diagnosis(z, y, folds):
    # Freeze per-player risk estimates. For interpretation only, evaluate
    # at the observed first injured player's slot, across all first injuries.
    # This does not choose whom to monitor at the earlier clock.
    rows = []
    mask = y["opening"]
    frame = z["frame"].iloc[mask]
    names = ["reply", "rapid", "prompt", "trade", "loss", "outcome"]
    cases = ["spacing", "solo", "safety"]
    labels = np.column_stack([y[k] for k in names])[mask]
    for split, cv in folds.items():
        probs = {}
        prospective = {}
        for key in cases:
            form = z[key][mask, z["victim"][mask]]
            prob = np.zeros_like(labels, dtype=float)
            early = np.zeros((len(mask), len(names)))
            for a, b in cv:
                train = a[mask]
                held = b[mask]
                av = form[train].astype(float)
                mean, sd = av.mean(0), av.std(0).clip(min=0.025)
                xt = np.c_[np.ones(len(av)), np.clip((av - mean) / sd, -5, 5)]
                xv = np.c_[np.ones(held.sum()), np.clip((form[held] - mean) / sd, -5, 5)]
                full = np.clip((z[key][b] - mean) / sd, -5, 5)
                for k in range(len(names)):
                    beta = logistic(xt, labels[train, k], penalty=100.0)
                    prob[held, k] = expit(xv @ beta)
                    early[b, k] = (z["weights"][split][b] * expit(full @ beta[1:] + beta[0])).sum(1)
            probs[key] = prob
            prospective[key] = early
        for base, tag in [("spacing", "solo"), ("solo", "safety"), ("spacing", "safety")]:
            target = np.column_stack([y[name] for name in names])
            p = prospective[tag]
            errors = (p - target) ** 2
            control = (prospective[base] - target) ** 2
            delta = control - errors
            check = intervals(z["frame"], np.ones(len(mask)) / len(mask), delta)
            for j, k in enumerate(names):
                rows.append(
                    dict(
                        split=split,
                        scope="integrated",
                        target=k,
                        base=base,
                        model=tag,
                        n=len(mask),
                        count=target[:, j].sum(),
                        forecast=p[:, j].mean(),
                        rate=target[:, j].mean(),
                        brier=errors[:, j].mean(),
                        reference=control[:, j].mean(),
                        gain=delta[:, j].mean(),
                        low=check["series_low"][j],
                        high=check["series_high"][j],
                    )
                )
            loss = (probs[tag] - labels) ** 2
            ref = (probs[base] - labels) ** 2
            effect = ref - loss
            ci = intervals(frame, np.ones(len(frame)) / len(frame), effect)
            for j, k in enumerate(names):
                rows.append(
                    dict(
                        split=split,
                        scope="observed_victim",
                        target=k,
                        base=base,
                        model=tag,
                        n=len(frame),
                        count=labels[:, j].sum(),
                        forecast=probs[tag][:, j].mean(),
                        rate=labels[:, j].mean(),
                        brier=loss[:, j].mean(),
                        reference=ref[:, j].mean(),
                        gain=effect[:, j].mean(),
                        low=ci["series_low"][j],
                        high=ci["series_high"][j],
                    )
                )
        if split == "strict":
            distance = np.where(z["valid"], z["distance"], np.inf).reshape(len(mask), 10, 4).min(2)
            near = distance[mask, z["victim"][mask]]
            level = probs["safety"][:, 0]
            for lo, hi in [(0, 300), (300, 700), (700, 1e8)]:
                group = (near >= lo) & (near < hi)
                cut = np.median(level[group])
                for tag, part in [("higher", level >= cut), ("lower", level < cut)]:
                    mark = np.zeros(len(mask), bool)
                    mark[mask] = group & part
                    rows.append(
                        dict(
                            split=split,
                            scope="observed_band",
                            target=str(lo),
                            model=tag,
                            n=mark.sum(),
                            threshold=cut,
                            forecast=level[group & part].mean(),
                            **outcomes(z, y, mark),
                        )
                    )
    return rows


def outcomes(z, y, mask):
    return {k: int((mask & v).sum()) for k, v in y.items()}


def first(z, prob, threshold):
    ix = np.flatnonzero(prob >= threshold)
    order = ix[np.lexsort((z["tick"][ix], z["r"][ix]))]
    return order[np.unique(z["r"][order], return_index=True)[1]]


def show(z, y, j, model, i, prob, ref):
    a = z["frame"].iloc[i]
    k = j[i]
    victim, helper = V[k], H[k]
    print(
        model,
        a["demo"],
        "round",
        a["round"],
        "sec",
        a["seconds"],
        "row",
        z["absolute"][i],
        "tick",
        z["tick"][i],
        "wounded",
        slot(victim),
        "helper",
        slot(helper),
        "gap",
        round(float(z["distance"][i, k])),
        "forecast",
        round(prob[i], 4),
        round(ref[i, k], 4),
        "lead",
        z["lead"][i],
        "wound",
        z["age"][i],
        slot(z["actor"][i]),
        "on",
        slot(z["victim"][i]),
        "who",
        slot(z["answer"][i]) if z["at"][i] <= 320 else "-",
        "fire",
        z["shot"][i, helper],
        "answer",
        z["at"][i],
        "victim_death",
        z["die"][i],
        "trader_kill",
        z["stopped"][i],
        "loss",
        z["death"][i, helper],
        "win",
        int(z["win"][i]),
    )


def alerts(z, y, q, bank):
    rows = []
    truth = z["target"]
    for name in ["distance", "separate", "shared", "responder"]:
        p = q["reply"][:, None] * bank[name]
        j = p.argmax(1)
        prob = p.max(1)
        match = truth[np.arange(len(p)), j]
        for level in (0.05, 0.10, 0.15):
            ix = first(z, prob, level)
            if not len(ix):
                continue
            hits = np.zeros(len(p), bool)
            hits[ix] = match[ix]
            rows.append(
                dict(
                    split="strict",
                    scope="alert",
                    target="ordered",
                    model=name,
                    n=len(ix),
                    threshold=level,
                    count=hits.sum(),
                    miss=len(ix) - hits.sum(),
                    rate=hits.sum() / len(ix),
                    forecast=prob[ix].mean(),
                    lead=np.median(z["at"][hits]) / 64 if hits.any() else np.nan,
                    **outcomes(z, y, hits),
                )
            )
            if name in ("separate", "responder") and level == 0.05:
                for mask in [hits & y["trade"], hits & y["rescue"], ~hits & y["opening"]]:
                    use = ix[mask[ix]]
                    if len(use):
                        sel = use[np.argsort(prob[use] + (z["lead"][use] >= 32))]
                        for i in sel[-2:]:
                            show(z, y, j, name, i, prob, bank["distance"] * q["reply"][:, None])
    return rows


def main():
    z, f = sample()
    y = events(z)
    forms, agg, extra = features(z, f)
    cv = plans(z)
    rates = rate(z, y, agg, extra, cv)
    pred = ranks(z, y, forms, cv)
    conditional(z, y, forms, cv, rates, pred)
    rows = [dict(split="all", scope="sample", target="all", n=len(z["r"]), **outcomes(z, y, z["r"] >= 0))]
    rows += score(z, y, rates, pred)
    rows += diagnosis(z, y, cv)
    rows += alerts(z, y, rates["strict"], pred["strict"])
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "petalitecue.csv", index=False, float_format="%.10g")
    keep = (df.split == "strict") & (
        ((df.scope == "all") & (df.target == "pair"))
        | ((df.scope == "observed_victim") & (df.model == "safety") & (df.base == "spacing"))
    )
    print(
        df.loc[keep, ["scope", "target", "base", "model", "n", "count", "correct", "brier", "gain", "low", "high"]]
        .round(7)
        .to_string(index=False)
    )
    print(
        df.loc[
            df.scope == "alert",
            ["model", "threshold", "n", "count", "rate", "forecast", "lead", "quiet", "trade", "rescue"],
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
