"""Redbud. Who can damage an impending hidden threat first?

Development-only spectator model. Before scoring, select the most probable
attacker from the held Quince Hazard model for every eligible recipient.
Predict the first opponent to deal firearm damage to that attacker in
the next three seconds. Only unique first hits with 64..192 ticks lead
qualify. Earlier, missing or tied hits share the null label. Primary
is strict six-state summed Brier for Full versus Direct on the 14,546
recipient clocks. Repeated attackers are allowed in this evaluation if
several recipients share a warning. Training uses each unique attacker
and clock once, including every candidate from every training recipient
regardless of rank. No scores trained on other folds enter a fit.

Two logistic hazards distinguish early hits from later unique hits after
surviving the first 63 ticks, then a softmax model selects the shooter
conditional on a qualifying hit. Both use training-only scaling, clipping
at six standard deviations and ridge 80. The model cannot use a realized
attacker, hit, intervening shot or later position at inference.

Direct uses geometry, sight, cues, movement, weapon and roster at the
pause. Path adds projected Triggerpath openings under simultaneous linear
movement through one second, plus four short lateral probes. Full adds
the candidate's strongest alternative contacts with other enemies,
including competing projected lines, alignment and current exposure.
Reverse negates projected velocities and keeps static and lateral terms.
Wrong cycles added terms across live allies, keeping exact Full timing
and refitting identity. These geometry proxies cannot establish future
lines or player perceptions.

Ally scores collapse hits from the recipient into null. Calls name only
teammates at the first threshold crossing per round, choosing the highest
probability at that pause. Matched uses the same recipient and clock for
all models when Direct or Full crosses. Correct calls are compared with
actual direct threat damage to the original recipient and their two deaths
through the following five seconds. The sequence need not mean assistance,
communication or intentional trading. Shared recipients can have no real
connection to the teammate's fight. Strict holds out event, teams and map.
Other splits overlap. Intervals resample series at fixed forecasts.

Exploratory Reply is a distinct endpoint. For each hypothetical source
of a Quince incoming hit (unique nearby first attacker at +64..192 ticks),
price that source dying to a different ally of the warned player, by
any means, in the following 1..128 ticks. This always fits the +320
death horizon. Trade in Reply requires the source killing the warned
player before the helper kills the source. Simultaneous deaths do not count
as traded. Conditional refits learn only from training rows with Quince
incoming hits. Every model trains on at least one living teammate and assigns zero
when alone. Prior uses the empirical training rate. Role uses count, side,
distance, aim, resources and speed. Spacing adds teammate proximity to
the recipient, equipment and facing similarity. Cover adds the ally's
orientation and openings against the threat. Team adds projected lines.
Back negates velocity and Alternate cycles the Cover and projected terms
to a different threat. These logistic models also use penalty 80.

Score all rows without conditioning by multiplying the held Quince
Hazard source masses by the conditional probabilities. All is binary
Brier for any such response, Named also scores the correct incoming
source. Reply_calls name the original threat only, before any hit.
Conditional is a separate diagnostic restricted to actual qualifying
first hits. Activated uses that source's precomputed forecast only at
the actual first hit. Its first alert per round uses time of impact.
Median lead starts at impact only for Activated, and timely there
requires another second before the response. Activated gain is observed
minus Role risk. Close, middle and distant use nearest live ally at the
original pause, up to 250, 250..500 and beyond 500 units respectively.
Alone is a subset of distant. These associations cannot identify actual
reactions. The helper could already be firing before that first hit.

"""

import numpy as np
import pandas as pd
from history16 import OUT
from pecancue16 import roster
from quincecue16 import odds
from scipy.special import softmax
from teakcue16 import stats


def look():
    c = roster()
    key = np.unique(c["k"][c["u"]] * 10 + c["b"])
    k, b = key // 10, key % 10
    a = np.arange(5) + 5 * (1 - b[:, None] // 5)
    # a is a potential helper or the initially warned recipient.
    pair = a * 5 + b[:, None] % 5
    link = np.minimum(a, b[:, None]) * 5 + np.maximum(a, b[:, None]) - 5
    r = k[:, None]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        m = f["state"]
        s = m[r, pair]
        cue = f["cue"][r, pair]
        side = f["side"]
        ok = f["valid"][r, pair]
    with np.load(OUT / "edgeboard-labels-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        hit = f["time"][r, pair]
    at = hit.min(1)
    yes = (at >= 64) & (at <= 192) & ((hit == at[:, None]).sum(1) == 1)
    chosen = hit.argmin(1)
    assert ok[yes, chosen[yes]].all()
    with np.load(OUT / "outcomes-local.npz") as f:
        dead = f["when"][c["allrows"][k], b]
        killer = f["who"][c["allrows"][k], b]
    c.update(
        group=key,
        k2=k,
        b2=b,
        a2=a,
        hit=hit,
        ok=ok,
        at=at,
        yes=yes,
        outcome=np.where(yes, chosen, 5),
        dead=dead,
        who=killer,
    )
    f = np.load(OUT / "islegrid-local.npz")
    np.testing.assert_array_equal(f["r"], c["allrows"])
    c["split"] = {p: (f[p + "_train"], f[p + "_test"]) for p in ("strict", "maps", "teams", "extra")}
    f.close()
    print("unique", len(k), "qualifying", yes.sum(), flush=True)
    # Build strongest alternative in the helper's five-opponent roster.
    kk = k[:, None, None]
    other = np.arange(5)[None, None, :] + (b[:, None, None] // 5) * 5
    edge = a[:, :, None] * 5 + other % 5
    opp = np.minimum(a[:, :, None], other) * 5 + np.maximum(a[:, :, None], other) - 5
    exclude = (other != b[:, None, None]) & ok[:, :, None]

    def alt(z):
        return (exclude * z).max(2)

    att = m[kk, edge, 2]
    incoming = m[kk, edge, 3]
    line = m[kk, edge, 9]
    near = m[kk, edge, 0]
    use = np.arange(len(k))
    # Rotate each live slot by one among living shooters.
    peer = np.tile(np.arange(5), (len(k), 1))
    for n in range(2, 6):
        u, w = np.where(ok & (ok.sum(1)[:, None] == n))
        peer[u, w] = np.roll(w.reshape(-1, n), 1, axis=1).ravel()

    def join(*cols):
        return np.stack(cols, axis=2).astype(float)

    def peak(z):
        return z.max(1)

    d = s[:, :, 0]
    basic = np.concatenate(
        [s[:, :, [0, 1, 2, 3, 4, 7, 8, 9, 10, 13, 15, 16, 18, 20, 22, 24]], cue[:, :, [0, 4, 6, 8, 9]]], 2
    )
    static = np.c_[
        b < 5,
        ok.sum(1),
        peak(s[:, :, [0, 2, 3, 9, 10, 13, 15, 17, 19, 21, 23, 25]]),
        peak(cue[:, :, [0, 1, 4, 5, 8, 9]]),
        d.sum(1),
    ]
    # Opponents of the potential helper. Alternative threat can divert aim.
    comp = join(alt(near), alt(att * near), alt(line), alt(incoming * m[kk, edge, 10]))
    lat = side[r, pair]
    sets = {"direct": (static, basic)}
    with np.load(OUT / "triggerpath-local.npz") as f:
        np.testing.assert_array_equal(f["r"], c["allrows"])
        for field in ("x", "back"):
            raw = f[field]
            q = raw[r, link]
            possible = q[:, :, 2]
            p = join(
                possible,
                q[:, :, 3],
                q[:, :, 4],
                q[:, :, 7],
                q[:, :, 8],
                lat[:, :, 0],
                lat[:, :, 1],
                possible * s[:, :, 2],
                possible * d,
            )
            pt = np.c_[peak(p[:, :, [0, 1, 2, 3, 5, 6, 7]]), possible.sum(1)]
            altpath = alt(raw[kk, opp, 2] * near)
            enemy = alt(raw[kk, opp, 2] * incoming)
            challenge = alt(raw[kk, opp, 2] * att)
            dev = np.dstack([comp, challenge, enemy, altpath, altpath * possible, challenge * lat[:, :, 1]])
            dt = np.c_[peak(dev[:, :, [1, 2, 3, 4, 5, 6, 7]])]
            extra = np.dstack([p, dev])
            name = "full" if field == "x" else "reverse"
            sets[name] = (np.c_[static, pt, dt], np.dstack([basic, extra]))
            if field == "x":
                sets["path"] = (np.c_[static, pt], np.dstack([basic, p]))
                sets["wrong"] = (None, np.dstack([basic, extra[use[:, None], peer]]))
    return c, sets


def identity(x, train, test, c):
    # Normalized over live players. A single survivor is deterministic.
    fit = train & c["yes"] & (c["ok"].sum(1) > 1)
    u, w = np.where(c["ok"] & fit[:, None])
    f = x[u, w]
    mu = f.mean(0)
    sd = f.std(0)
    sd[sd < 1e-6] = 1
    f = ((f - mu) / sd).clip(-6, 6)
    t = (w == c["outcome"][u]).astype(float)
    ix = np.r_[0, np.flatnonzero(np.diff(u)) + 1]
    row = np.repeat(np.arange(len(ix)), np.diff(np.r_[ix, len(u)]))
    ridge = 80.0
    eye = np.eye(len(mu)) * ridge
    beta = np.zeros(len(mu))
    target = f.T @ t

    def value(b):
        l = f @ b
        m = np.maximum.reduceat(l, ix)
        e = np.exp(l - m[row])
        z = np.add.reduceat(e, ix)
        return (m + np.log(z)).sum() - target @ b + 0.5 * ridge * (b @ b), e / z[row]

    loss, p = value(beta)
    for _ in range(20):
        grad = f.T @ p - target + ridge * beta
        if abs(grad).max() < 1e-6:
            break
        weighted = f * p[:, None]
        mean = np.add.reduceat(weighted, ix, axis=0)
        step = np.linalg.solve(f.T @ weighted - mean.T @ mean + eye, grad)
        scale = 1.0
        while scale > 1e-7:
            b = beta - step * scale
            q, j = value(b)
            if q <= loss + 1e-9:
                beta, loss, p = b, q, j
                break
            scale *= 0.5
        else:
            raise ValueError("identity failed")
    else:
        raise ValueError("iteration limit")
    z = ((x[test] - mu) / sd).clip(-6, 6) @ beta
    return softmax(np.where(c["ok"][test], z, -np.inf), axis=1)


def fits(c, sets, split):
    train, held = c["split"][split]
    bank = {}
    for name, (x, q) in sets.items():
        if name in ("wrong", "reverse", "path") and split != "strict":
            continue
        prob = np.zeros((*c["ok"].shape,))
        event = np.zeros(len(prob))
        for tr, te in zip(train, held, strict=True):
            a = tr[c["k2"]]
            h = te[c["k2"]]
            if not h.any():
                continue
            assert not (a & h).any()
            if x is not None:
                early = c["at"] < 64
                avoid = 1 - odds(x, a, h, early)
                late = odds(x, a & ~early, h, c["yes"])
                event[h] = avoid * late
            prob[h] = identity(q, a, h, c)
        if x is None:
            event = bank["full"].sum(1)
        bank[name] = prob * event[:, None]
        print(split, name, flush=True)
    keep = held.any(0)[c["k"]]
    i = np.flatnonzero(keep)
    with np.load(OUT / f"quincecue-{split}-local.npz") as f:
        np.testing.assert_array_equal(c["r"][i], f["r"])
        np.testing.assert_array_equal(c["i"][i], f["i"])
        v = f["hazard"][:, :5]
    slots = v.argmax(1)
    assert c["valid"][i, slots].all()
    b = c["enemy"][i, slots]
    keys = 10 * c["k"][i] + b
    j = np.searchsorted(c["group"], keys)
    np.testing.assert_array_equal(c["group"][j], keys)
    for name, z in bank.items():
        assert (z[j].sum(1) > 0).all()
        bank[name] = z[j]
    return bank, i, j, v.max(1), slots


def paired(c):
    from pecancue16 import targets

    actual = targets(c)["inc"]
    u, w = c["u"], c["w"]
    victim, threat = c["a"], c["b"]
    # Local indices point into the same unique pause-threat groups as above.
    q = np.searchsorted(c["group"], 10 * c["k"][u] + threat)
    assert np.array_equal(c["b2"][q], threat)
    eligible = actual[u] == w
    age = c["dead"][q] - c["lead"][u]
    killer = c["who"][q]
    lawful = (killer // 5 == victim // 5) & (killer != victim)
    pay = eligible & lawful & (age > 0) & (age <= 128)
    lost = (c["killer"][u] == threat) & (c["death"][u] > 0) & (c["death"][u] < c["dead"][q])
    # Only cutoff information below. Ignore helpers dead at the pause.
    r = c["k"][u]
    allies = c["a2"][q]
    live = c["ok"][q] & (allies != victim[:, None])
    x = c["x"]
    origin = x[u, victim, :3]
    point = x[u, threat, :3]
    root = x[u[:, None], allies, :3]
    vec = root - origin[:, None]
    dist = np.linalg.norm(vec, axis=2)
    near = live * np.exp(-dist / 450)
    delta = point - origin
    az = np.arctan2(delta[:, 1], delta[:, 0])
    trail = np.cos(az[:, None] - np.arctan2(vec[:, :, 1], vec[:, :, 0]))
    facing = np.cos(np.deg2rad(x[u[:, None], allies, 3] - x[u, victim, None, 3]))
    joint = near * facing.clip(min=0)
    trailing = joint * (-trail).clip(min=0)
    samefloor = near * (abs(vec[:, :, 2]) < 70)
    with np.load(OUT / "edgeboard-local.npz") as f:
        state = f["state"][r[:, None], 5 * allies + threat[:, None] % 5]
        mat = state[np.arange(len(q)), victim % 5]
        lateral = f["side"][r[:, None], 5 * allies + threat[:, None] % 5, 1]
    c["spacing"] = np.where(live, dist, np.inf).min(1)
    c["pay_delay"] = age
    role = np.c_[live.sum(1), mat[:, [0, 2, 3, 16, 17, 18, 19, 20, 21, 22, 23, 26]]]

    def peak(v):
        return (v * live).max(1)

    spatial = np.c_[peak(near), near.sum(1), peak(samefloor), peak(near * state[:, :, 16]), peak(joint), peak(trailing)]
    basic = np.c_[role, spatial]
    m = state[:, :, 0]
    focus = state[:, :, 2]
    held = state[:, :, 9] * focus
    cover = np.c_[peak(m), peak(m * focus), peak(held), peak(near * focus), peak(lateral * focus), peak(near * lateral)]
    link = 5 * np.minimum(allies, threat[:, None]) + np.maximum(allies, threat[:, None]) - 5
    extras = []
    with np.load(OUT / "triggerpath-local.npz") as f:
        for k in ("x", "back"):
            t = f[k][r[:, None], link]
            path = t[:, :, 2]
            extra = np.c_[cover, peak(path * focus), peak(path * near), peak(t[:, :, 4]), peak(t[:, :, 7] * focus)]
            extras.append(extra)
    alt = np.arange(len(q))
    for n in range(2, 6):
        v = np.flatnonzero(c["valid"].sum(1)[u] == n).reshape(-1, n)
        alt[v] = np.roll(v, 1, axis=1)
    assert not (pay & (~live.any(1))).any()
    assert (threat[alt] != threat).all() and (u[alt] == u).all()
    methods = dict(
        prior=None,
        role=role,
        spacing=basic,
        cover=np.c_[basic, cover],
        team=np.c_[basic, extras[0]],
        back=np.c_[basic, extras[1]],
        alternate=np.c_[basic, extras[0][alt]],
    )
    print("actual late incoming", eligible.sum(), "response", pay.sum(), "trade", (pay & lost).sum(), flush=True)
    return eligible, pay, lost, methods


def replies(c, tests, rows, split):
    tr, te = c["split"][split]
    u, w = c["u"], c["w"]
    obs, pay, lost, methods = tests
    keep = te.any(0)[c["k"]]
    with np.load(OUT / f"quincecue-{split}-local.npz") as f:
        warn = np.zeros((len(c["i"]), 5))
        warn[keep] = f["hazard"][:, :5]
    initial = warn[u, w]
    bank = {}
    for k, features in methods.items():
        pred = np.zeros(len(pay))
        for train, test in zip(tr, te, strict=True):
            mask = train[c["k"][u]] & obs & np.isfinite(c["spacing"])
            h = test[c["k"][u]] & np.isfinite(c["spacing"])
            if not h.any():
                continue
            # Price each hypothetical attack, never conditioning on a held label.
            if features is None:
                pred[h] = pay[mask].mean()
            else:
                f = features[np.r_[np.flatnonzero(mask), np.flatnonzero(h)]].astype(float)
                a = np.arange(len(f)) < mask.sum()
                pred[h] = odds(f, a, ~a, np.r_[pay[mask], np.zeros(h.sum(), bool)], penalty=80)
        bank[k] = pred
    frame = c["frame"]
    target = np.zeros_like(warn)
    target[u, w] = pay
    actual = target.sum(1)

    def price(p):
        q = np.zeros_like(warn)
        q[u, w] = initial * p
        return q

    def assess(task, scope, model, ref, cond):
        if cond:
            m = obs & keep[u]
            true = pay[m]
            a = bank[ref][m]
            b = bank[model][m]
            d = frame.iloc[u[m]]
            baseline = (true - a) ** 2
            variant = (true - b) ** 2
            position = lost[m] & true
        else:
            q = price(bank[model])[keep]
            old = price(bank[ref])[keep]
            d = frame.iloc[keep]
            true = actual[keep]
            a = old.sum(1)
            b = q.sum(1)
            baseline = (true - a) ** 2
            variant = (true - b) ** 2
            if scope == "named":
                baseline += ((target[keep] - old) ** 2).sum(1)
                variant += ((target[keep] - q) ** 2).sum(1)
            position = pay & lost & keep[u]
        rows.append(
            dict(
                task=task,
                scope=scope,
                ref=ref,
                model=model,
                split=split,
                n=len(b),
                events=true.sum(),
                rate=true.mean(),
                forecast=b.mean(),
                ref_forecast=a.mean(),
                base=baseline.mean(),
                score=variant.mean(),
                gain=(baseline - variant).mean(),
                traded=position.sum(),
                **stats(d, baseline - variant),
            )
        )

    for ref, model in [
        ("prior", "role"),
        ("role", "spacing"),
        ("prior", "spacing"),
        ("spacing", "team"),
        ("cover", "team"),
        ("back", "team"),
        ("alternate", "team"),
        ("prior", "team"),
    ]:
        assess("reply", "conditional", model, ref, True)
        assess("reply", "all", model, ref, False)
        if split == "strict":
            assess("reply", "named", model, ref, False)
    # If the first actual source is later observed, look up its precomputed
    # conditional score. This is a separate forecast issued at impact.
    age = c["pay_delay"]

    def activated(m, model, key, threshold=None):
        if not m.any():
            return
        observed = pay[m]
        pred = bank[model][m]
        residual = (pay * 1.0 - bank["role"])[m]
        ledger = frame.iloc[u[m]]
        rows.append(
            dict(
                task="activated",
                scope=key,
                threshold=threshold,
                model=model,
                split=split,
                n=m.sum(),
                events=observed.sum(),
                rate=observed.mean(),
                forecast=pred.mean(),
                ref_forecast=bank["role"][m].mean(),
                traded=(pay & lost & m).sum(),
                median_lead=np.median(age[pay & m]) / 64 if observed.any() else np.nan,
                timely=(pay & m & (age >= 64)).sum(),
                gain=residual.mean(),
                **stats(ledger, residual),
            )
        )

    eligible = obs & keep[u]
    if split == "strict":
        for m, tag in [
            (c["spacing"] <= 250, "close"),
            ((c["spacing"] > 250) & (c["spacing"] <= 500), "middle"),
            (c["spacing"] > 500, "distant"),
            ((c["spacing"] > 500) & np.isfinite(c["spacing"]), "distant_with_ally"),
            (~np.isfinite(c["spacing"]), "alone"),
        ]:
            activated(m & eligible, "team", tag)
    grp = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    hit_tick = 64 * frame.seconds.to_numpy() + c["lead"]
    for model in ("role", "spacing", "team"):
        for threshold in (0.10, 0.15, 0.20, 0.25, 0.30, 0.40) if split == "strict" else (0.20,):
            pick = np.flatnonzero(eligible & (bank[model] >= threshold))
            if not len(pick):
                continue
            # At most one activation per round. Damage time, then
            # probability and slot, are available at that exact tick.
            rank = pick[np.lexsort((c["i"][u[pick]], -bank[model][pick], hit_tick[u[pick]], grp[u[pick]]))]
            where = rank[np.unique(grp[u[rank]], return_index=True)[1]]
            chosen = np.zeros(len(obs), bool)
            chosen[where] = True
            activated(chosen, model, "first", threshold)
            if split == "strict" and model == "team" and threshold == 0.30:
                for z in where[pay[where] & lost[where]][:4]:
                    print(
                        "activation",
                        int(u[z]),
                        int(c["r"][u[z]]),
                        int(c["a"][z]),
                        int(c["b"][z]),
                        round(float(bank[model][z]), 4),
                        int(c["lead"][u[z]]),
                        int(c["death"][u[z]]),
                        int(age[z]),
                        flush=True,
                    )
    if split != "strict":
        return
    for model in ("prior", "spacing", "team"):
        pred = price(bank[model])
        top = pred.max(1)
        choose = pred.argmax(1)
        correct = target[np.arange(len(target)), choose] > 0
        grp = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
        time = frame.seconds.to_numpy()
        ordered = np.zeros_like(target, bool)
        ordered[u, w] = pay & lost
        for threshold in (0.01, 0.025, 0.05, 0.075, 0.10):
            v = np.flatnonzero(keep & (top >= threshold))
            if not len(v):
                continue
            order = v[np.lexsort((c["i"][v], -top[v], time[v], grp[v]))]
            j = order[np.unique(grp[order], return_index=True)[1]]
            good = j[correct[j]]
            rows.append(
                dict(
                    task="reply_calls",
                    scope="first",
                    threshold=threshold,
                    model=model,
                    split=split,
                    n=len(j),
                    events=len(good),
                    rate=correct[j].mean(),
                    forecast=top[j].mean(),
                    traded=ordered[j, choose[j]].sum(),
                    median_lead=np.median(c["lead"][good]) / 64 if len(good) else np.nan,
                )
            )


def report(rows, c, split, p, i, j, threat, slots):
    original = c["i"][i] % 5
    n = len(i)
    idx = np.arange(n)
    frame = c["frame"].iloc[i]
    at = c["at"][j]
    enemy = c["b2"][j]
    actors = c["a2"][j]
    np.testing.assert_array_equal(actors[idx, original], c["i"][i])
    y = c["outcome"][j]
    # Future tags are only used in this evaluation routine.
    with np.load(OUT / f"quincecue-{split}-local.npz") as f:
        rc = f["incoming"][idx, slots]
        life = f["death"]
        killer = f["killer"]
    grouped = frame.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    times = frame.seconds.to_numpy()
    death = c["dead"][j]
    who = c["who"][j]

    def logloss(pred, true):
        return -np.log(pred[idx, true].clip(1e-12))

    def ece(prob, actual):
        bins = np.clip((10 * prob).astype(int), 0, 9)
        return abs(np.bincount(bins, prob - actual)).sum() / len(prob)

    def metric(task, bank, label):
        active = label < 5
        one = np.eye(6)[label]
        info = {}
        for name, z in bank.items():
            v = np.c_[z, 1 - z.sum(1)]
            score = ((one - v) ** 2).sum(1)
            prob = z.sum(1)
            pos = z.argmax(1)
            log = logloss(v, label)
            cond = z / (prob[:, None].clip(1e-15))
            name_nll = logloss(np.c_[cond, np.ones(n)], label)
            info[name] = (score, prob, pos, log, name_nll)
        for ref in info:
            if ref == "full":
                continue
            score, prob, pos, log, name_nll = info["full"]
            base, h, q, old, old_name = info[ref]
            # full vs each alternative with same population of warnings
            scopes = {"all": np.ones(n, bool)}
            if split == "strict" and ref == "direct":
                scopes.update(high=threat >= 0.1, unique=np.isin(idx, np.unique(j, return_index=True)[1]))
            for scope, m in scopes.items():
                if not m.any():
                    continue
                ok = m & active
                rows.append(
                    dict(
                        task=task,
                        split=split,
                        scope=scope,
                        ref=ref,
                        model="full",
                        n=m.sum(),
                        events=ok.sum(),
                        rate=active[m].mean(),
                        forecast=prob[m].mean(),
                        ref_forecast=h[m].mean(),
                        base=base[m].mean(),
                        score=score[m].mean(),
                        gain=(base - score)[m].mean(),
                        ref_ece=ece(h[m], active[m]),
                        ece=ece(prob[m], active[m]),
                        ref_nll=old[m].mean(),
                        nll=log[m].mean(),
                        ref_assign=old_name[ok].mean(),
                        assign=name_nll[ok].mean(),
                        ref_acc=(q[ok] == label[ok]).mean(),
                        accuracy=(pos[ok] == label[ok]).mean(),
                        **stats(frame.iloc[m], (base - score)[m]),
                    )
                )
        if split == "strict":
            for ref in info:
                if ref == "full":
                    continue
                choice = (info["full"][2] == label).astype(float)
                other = (info[ref][2] == label).astype(float)
                rows.append(
                    dict(
                        task=task + "_choice",
                        split=split,
                        scope="occurred",
                        ref=ref,
                        model="full",
                        n=active.sum(),
                        base=other[active].mean(),
                        score=choice[active].mean(),
                        gain=(choice - other)[active].mean(),
                        **stats(frame.iloc[active], (choice - other)[active]),
                    )
                )

    metric("first", p, y)
    ally = {name: z * (np.arange(5) != original[:, None]) for name, z in p.items()}
    label = np.where(y == original, 5, y)
    metric("ally", ally, label)

    def first(v, threshold):
        u = np.flatnonzero(v >= threshold)
        a = u[np.lexsort((c["i"][i[u]], -v[u], times[u], grouped[u]))]
        return a[np.unique(grouped[a], return_index=True)[1]]

    def alerts(key, a, scope, level):
        if not len(a):
            return
        z = ally[key]
        helper = z.argmax(1)
        forecast = z.max(1)
        chosen = actors[idx, helper]
        correct = helper == label
        found = correct[a]
        good = a[found]
        retaliate = rc < at
        recipient_dead = life > 0
        threat_dead = death > 0
        traded = (killer == enemy) & (who == chosen) & (death > life) & recipient_dead
        ours = (life > 0) & (killer == enemy)
        delta = death[good] - life[good]
        assert (original[good] != helper[good]).all()
        rows.append(
            dict(
                task="calls",
                scope=scope,
                threshold=level,
                split=split,
                model=key,
                n=len(a),
                events=len(good),
                rate=found.mean(),
                forecast=forecast[a].mean(),
                median_lead=np.median(at[good]) / 64 if len(good) else np.nan,
                too_early=(at[a] < 64).sum(),
                absent=(at[a] == 193).sum(),
                self_hits=(y[a] == original[a]).sum(),
                wrong=((label[a] < 5) & ~found).sum(),
                threat_damaged=(rc[good] < 193).sum(),
                after=retaliate[good].sum(),
                before=((rc > at) & (rc < 193))[good].sum(),
                recipient_lost=recipient_dead[good].sum(),
                victim_of_threat=ours[good].sum(),
                threat_lost=threat_dead[good].sum(),
                helper_kills=(threat_dead & (who == chosen))[good].sum(),
                traded=traded[good].sum(),
                quick_trade=(traded[good] & (delta <= 128)).sum(),
            )
        )

    top = {k: z.max(1) for k, z in ally.items()}
    for level in (0.05, 0.10, 0.15, 0.2, 0.25) if split == "strict" else (0.10,):
        matched = first(np.maximum(top["direct"], top["full"]), level)
        for name, v in top.items():
            alerts(name, matched, "matched", level)
            if name in ("direct", "full"):
                alerts(name, first(v, level), "first", level)
                if split == "strict":
                    alerts(name, first(v * (threat >= 0.1), level), "high", level)
    if split != "strict":
        return
    for key in ("direct", "full"):
        z = ally[key]
        top = z.max(1)
        first_ally = z.argmax(1)
        for t in range(6):
            selected = top >= 0.05 * t
            if t < 5:
                selected &= top < 0.05 * (t + 1)
            if selected.any():
                rows.append(
                    dict(
                        task="calibration",
                        scope="all",
                        split=split,
                        model=key,
                        threshold=0.05 * t,
                        n=selected.sum(),
                        events=((first_ally == label) & selected).sum(),
                        rate=(first_ally == label)[selected].mean(),
                        forecast=top[selected].mean(),
                    )
                )
    # Actual sequences in every qualifying pause, regardless of threshold.
    for title, q in [("self", y == original), ("ally", label < 5), ("none", y == 5)]:
        active = (rc <= 192) & q
        trade = (killer == enemy) & (life > 0) & (death > life) & (who == actors[idx, y.clip(max=4)]) & (y < 5)
        rows.append(
            dict(
                task="sequence",
                scope=title,
                split=split,
                n=q.sum(),
                threat_damaged=active.sum(),
                after=(active & (rc < at) & (y < 5)).sum(),
                before=(active & (at < rc) & (y < 5)).sum(),
                recipient_lost=((life > 0) & q).sum(),
                victim_of_threat=((killer == enemy) & (life > 0) & q).sum(),
                threat_lost=((death > 0) & q).sum(),
                traded=(trade & q).sum(),
                quick_trade=(trade & q & ((death - life) <= 128)).sum(),
            )
        )


def main():
    c, sets = look()
    tests = paired(c)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        result = fits(c, sets, split)
        report(rows, c, split, *result)
        replies(c, tests, rows, split)
        t = pd.DataFrame(rows)
        print(
            t[(t.split == split) & (t.scope == "all") & t.task.isin(["first", "ally"])][
                [
                    "task",
                    "split",
                    "ref",
                    "n",
                    "events",
                    "base",
                    "score",
                    "gain",
                    "series_low",
                    "series_high",
                    "accuracy",
                    "ref_acc",
                ]
            ]
            .round(6)
            .to_string(index=False),
            flush=True,
        )
    t.to_csv(OUT / "redbudcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
