"""Ruby. Does the next numerical lead matter to a round forecast at a tie?

Development only. Use the 2,055 unique Quartz active gun equalizers.
The previous leader is the team that just lost someone. At the tie,
and again +32 ticks if still level throughout, forecast which side next
leads by +128 ticks from the equalizer, or neither. The +32 read is a
separate update on a common risk set, never a requirement for inclusion
at the tie. Cases where multiple deaths in a tick leave the teams tied
remain at risk. All qualified ties are scored, including no later fight.

Primary, fixed before scoring. On strict folds at the tie, add half
the change in estimated T win from Both_static to Both_joint to the
same-clock Orchid Chain probability. Price each lead outcome from the
outer training rows by side that previously led, whether planted and
team size at the read, partially pooled toward outcome-specific training
rates with a symmetric Beta(2,2) prior. Use ten pseudo-observations from
the pooled category. No held forecasts are used to learn prices or as
predictors during fitting. All secondary analyses are exploratory.

Exactly reuse the Quartz movement, readiness and route features. Train
binary event occurrence and two conditional softmaxes over live players
for named gun kills. Average the probabilities assigned to a shooter on
the former leading side and a victim on the equalizing side. Holdout
probabilities include all possible outcomes. The inferred direction is
also used for utility and other non-nameable lead changes. Motion is
horizontal, extrapolated from the preceding quarter second with wall
stops and approximate smoke and sight. No intent, causal contribution
or actual perception can be inferred.

Static already uses positions, movement, actions, sight and navigation.
Joint adds wall-clipped simultaneous movement, aim and overlapping
lines. Single removes projected ally overlap, Reverse negates movement.
Direction keeps the static event chance and uses both projected heads.
Timing changes only that event chance. Shooter and Victim replace just
one conditional head. Opposite negates the adjustment. Full does not
shrink the projected value change. Current update rows are relative to
the exact same old Chain read. Old comparison changes from the original
Joint lead distribution to a fresh distribution for the remaining time.

Train-only conditional win sensitivity uses the same inputs for all
candidate laws. Plain conditions on which side leads. Person also prices
characteristics of the specific shooter and victim, relative to their
teammates. Combine their normalized individual distributions within each
hypothetical direction, taking an independent product given direction.
Wrong rotates these descriptors among surviving teammates at inference.
The conditional model uses observed winners and roles only on the training
rows. Forecast clocks cannot see actual leads, later deaths or identities.
The earlier Chain read is used only as an additive held reference.

After the primary and the first exploratory run, test the victim-only
change against reversed motion (Back_victim), no overlap terms
(Single_victim), a conditional logistic price (Plain_victim), reversing
the sign (Negate_victim) and removing shrinkage (Full_victim).
Each keeps static occurrence and shooter allocation fixed. Victim here
changes the conditional likelihood of the next leader through the victim
distribution across sides. It does not estimate the causal value of a
specific death. Lead rows check summed three-state Brier, not winner
Brier. Focus examples select large post hoc forecast changes.

Event is an exploratory alternative motivated by Orchid. Fit a direct
logistic forecast of victory by the side that just equalized from the
same tie-time controls used in Orchid. Project actual lead outcomes onto
those controls on training examples with logistic variance weights. Fit
the price of residual outcomes in that fold and value held forecasts
relative to the fitted expectation. Add half of this first-order probability
shift to Chain, or the full shift for Strong. At +32, HP includes health
changes. Fresh also includes cue, movement and sight changes. Event_hp
and Event_fresh jointly price outcome and change features. HP_update and
HP_joint add the separately fit HP correction to Update and Joint.
These are exploratory sensitivities after seeing the primary result.

All clocks equally weighted apart from the first eligible tie per round
sensitivity. Intervals bootstrap whole series at fixed predictions. Positive
gain reduces Brier. Refits overlap, and all results are spectator evidence.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import observed, panel, predictors, read, urgency
from quartzcue16 import (
    AGES,
    OUT,
    SLOT,
    design,
    events,
    frames,
    grid,
    head,
    identity,
    logistic,
    normalize,
    paths,
    slot,
    stats,
)
from scipy.special import expit

SPLITS = ("strict", "maps", "teams", "extra")


def load():
    z = read()
    raw, ctrl = predictors(z)
    q, loss, shot = observed(z)
    z["grid"] = grid(z)
    z["g"] = frames(z, z["grid"])
    with np.load(OUT / "dahliabank-local.npz") as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        z["paths"] = f["routes"]
    with np.load(OUT / "islegrid-local.npz") as f:
        k = np.searchsorted(f["r"], z["r"])
        np.testing.assert_array_equal(z["r"], f["r"][k])
        z["test"] = {s: f[s + "_test"][:, k] for s in SPLITS}
    t = events(z)
    assert len(t["h"]) == 2055
    h = t["h"]
    t["control"] = ctrl[h]
    t["base_desc"] = urgency(z)[h]
    t["y"] = t["frame"].win.to_numpy(float)
    t["held"] = {"chain": {}, "challenge": {}}
    for s in SPLITS:
        ix, bank, _ = panel(z, q, loss, shot, raw, ctrl, s)
        np.testing.assert_array_equal(np.flatnonzero(z["active"] & z["test"][s].any(0)), ix)
        if s == "strict":
            np.testing.assert_allclose(
                ((z["frame"].win.to_numpy()[ix] - bank["chain"]) ** 2).mean(), 0.1296124391365, atol=1e-9
            )
        for name in ("chain", "challenge"):
            p = np.full(len(z["r"]), np.nan)
            p[ix] = bank[name]
            t["held"][name][s] = p[h]
        print("base", s, np.nanmean((t["held"]["chain"][s] - t["y"]) ** 2), flush=True)
    return z, t


def rate_table(t, train, test, state):
    # Fixed backoff to a training-only global rate for each of three outcomes.
    code = state * 3 + t["lead"]
    y = t["y"]
    count = np.bincount(t["lead"][train], minlength=3)
    won = np.bincount(t["lead"][train], weights=y[train], minlength=3)
    pooled = (won + 2) / (count + 4)
    local = np.bincount(code[train], minlength=16 * 3).reshape(-1, 3)
    wins = np.bincount(code[train], weights=y[train], minlength=16 * 3).reshape(-1, 3)
    return ((wins + 10 * pooled) / (local + 10))[state[test]]


def snapshots(z, t, u, bank):
    h = t["h"]
    rows = np.arange(len(h))
    fields, flags, live = design(z, t, bank, u)
    x = z["grid"][h, 3 + 4 * u]
    post = x[:, :, 13].max(1) > 0
    prev = t["a"] // 5
    signs = np.where(prev == 0, 1.0, -1.0)
    count = live[:, :5].sum(1)
    state = (count - 1) + 4 * (post.astype(int) + 2 * prev)
    risk = t["risk"][:, u]
    assert (state[risk] >= 0).all() and (state[risk] < 16).all()
    marker = t["base_desc"].copy()
    opportunity = z["g"][h, u * 4, :, :, 6] * (SLOT[:, None] // 5 != SLOT[None, :] // 5)
    hand = (x[:, :, 5] / 100).clip(0, 1)
    exposure = np.stack(
        [hand, x[:, :, 7] / 5000, opportunity.max(2), opportunity.max(1), marker[:, :, 1], t["b"][:, None] == SLOT],
        axis=2,
    )
    totals = (exposure * live[:, :, None]).reshape(len(h), 2, 5, -1).sum(2)
    center = exposure - totals[:, SLOT // 5] / count[:, None, None].clip(1)
    center *= live[:, :, None]
    status = np.c_[count, post, signs, post * signs, totals.reshape(len(h), -1), x[rows, t["b"], 5]]
    cov = np.c_[t["control"], status]
    return dict(
        fields=fields,
        flags=flags,
        live=live,
        post=post,
        count=count,
        state=state,
        prev=prev,
        signs=signs,
        center=center,
        cov=cov,
        risk=risk,
    )


def project(t, m, train, test, key):
    # All predictions conditioned only on what is observable at the read.
    actor, x, _ = m["fields"][key]
    occ = head(x, train, test, t["lead"] < 2)

    def role(field):
        return identity(actor, train, test, dict(yes=t["who"] >= 0, ok=m["live"], outcome=t[field]))

    return occ, role("who"), role("victim")


def law(estimate, former):
    mass, shot, loss = estimate
    p = (shot * former).sum(1)
    q = (loss * ~former).sum(1)
    side = (p + q) * 0.5
    return np.c_[side * mass, (1 - side) * mass, 1 - mass]


def official(t, m, tr, te, forecasts):
    assert not (tr & te).any()
    old = project(t, m, tr, te, "static")
    new = project(t, m, tr, te, "joint")
    single = project(t, m, tr, te, "single")
    reverse = project(t, m, tr, te, "reverse")
    interventions = dict(
        static=old,
        joint=new,
        timing=(new[0], old[1], old[2]),
        direction=(old[0], new[1], new[2]),
        shooter=(old[0], new[1], old[2]),
        victim=(old[0], old[1], new[2]),
        single=single,
        reverse=reverse,
        back_victim=(old[0], old[1], reverse[2]),
        single_victim=(old[0], old[1], single[2]),
    )
    prior = m["prev"][te, None] == SLOT // 5
    for name, pred in interventions.items():
        forecasts.setdefault(name, np.zeros((len(tr), 3)))[te] = law(pred, prior)
    return old, new


def prices(t, m, tr, te):
    # Conditional logistic models. Use the observed role only during fitting.
    n = len(tr)
    count = m["count"]
    former = m["prev"] == 0
    sign = m["signs"]
    post = m["post"]
    scale = np.stack([np.ones(n), 1 / count.clip(1), post, count == 1], axis=1)
    state = np.zeros((n, 3, 6))
    direction = np.array([1.0, -1.0, 0.0])[None, :] * sign[:, None]
    state[:, :, :4] = direction[:, :, None] * scale[:, None, :]
    state[:, :2, 4] = 1
    state[:, :2, 5] = sign[:, None]
    center = m["center"]
    injury = np.zeros((n, 2 * center.shape[-1]))
    ix = np.flatnonzero(tr & (t["who"] >= 0))
    injury[ix] = np.c_[center[ix, t["who"][ix]], center[ix, t["victim"][ix]]] * np.where(t["who"][ix, None] < 5, 1, -1)
    # Sign identifies the side who scored the death rather than who just tied.
    x = normalize(m["cov"], tr)
    out = {}
    own = former[te, None] == SLOT // 5
    for names in (False, True):
        used = state[np.flatnonzero(tr), t["lead"][tr]]
        if names:
            used = np.c_[used, injury[tr]]
        mu = used.mean(0)
        sd = used.std(0).clip(0.1)
        coat = (used - mu) / sd
        train = np.c_[x[tr], coat]
        beta = logistic(train, t["y"][tr], penalty=40)
        effect = beta[x.shape[1] :] / sd
        logits = (x[te] @ beta[: x.shape[1]] - mu @ effect)[:, None] + state[te] @ effect[:6]
        if not names:
            out["plain"] = expit(logits)
            continue
        out["logits"] = logits
        d = center[te]
        out["terms"] = (d @ effect[6:12], d @ effect[12:])
    return out, own


def named_price(estimate, values, own, live, wrong):
    mass, shot, loss = estimate
    logits = values["logits"]
    actor, victim = values["terms"]
    if wrong:
        perm = np.broadcast_to(SLOT, live.shape).copy()
        for side in (0, 1):
            valid = live & (side == SLOT // 5)
            i, j = np.where(valid)
            count = valid.sum(1)
            start = count.cumsum() - count
            perm[i, j] = j[start[i] + valid.cumsum(1)[i, j] % count[i]]
        actor, victim = (np.take_along_axis(v, perm, 1) for v in (actor, victim))
    cond = np.zeros_like(logits)
    cond[:, 2] = expit(logits[:, 2])
    for k, team in enumerate((own, ~own)):
        s = shot * team
        v = loss * ~team
        s /= s.sum(1, keepdims=True).clip(1e-12)
        v /= v.sum(1, keepdims=True).clip(1e-12)
        effect = (actor[:, :, None] + victim[:, None, :]) * np.where(SLOT < 5, 1, -1)[None, :, None]
        cond[:, k] = (s[:, :, None] * v[:, None, :] * expit(logits[:, k, None, None] + effect)).sum((1, 2))
    return (cond * law(estimate, own)).sum(1)


def price(t, z, m, u, split, first_read):
    h = t["h"]
    train = z["train"][split][:, h] & m["risk"]
    test = z["test"][split][:, h] & m["risk"]
    held = test.any(0)
    assert test.sum(0).max() == 1 and not (train & test).any()
    base = t["held"]["chain"][split]
    assert np.all(np.isfinite(base[held]))
    table = np.zeros((len(h), 3))
    plain = np.zeros_like(table)
    person = np.zeros((len(h), 4))
    estimates = {}
    for tr, te in zip(train, test, strict=True):
        if not te.any():
            continue
        assert not np.intersect1d(t["r"][tr], t["r"][te]).size
        old, new = official(t, m, tr, te, estimates)
        table[te] = rate_table(t, tr, te, m["state"])
        values, own = prices(t, m, tr, te)
        plain[te] = values["plain"]
        for j, (q, bad) in enumerate(((old, False), (new, False), (old, True), (new, True))):
            person[te, j] = named_price(q, values, own, m["live"][te], bad)
    actual = t["lead"][:, None] == np.arange(3)
    for p in estimates.values():
        assert not (p < 0).any()
        np.testing.assert_allclose(p[held].sum(1), 1)
    if split == "strict":
        for key, ref in (("static", [0.381839745, 0.333446162]), ("joint", [0.374306443, 0.314281129])):
            loss = ((estimates[key][held] - actual[held]) ** 2).sum(1)
            np.testing.assert_allclose(loss.mean(), ref[u], atol=1.0e-8)
    static = estimates["static"]
    moving = estimates["joint"]

    def change(new, prior, payout=table):
        return ((new - prior) * payout).sum(1)

    def shift(delta):
        return (base + 0.5 * delta).clip(0.001, 0.999)

    models = {k: shift(change(v, static)) for k, v in estimates.items()}
    models.update(
        chain=base,
        challenge=t["held"]["challenge"][split],
        full=shift(2 * change(moving, static)),
        opposite=shift(change(static, moving)),
        plain=shift(change(moving, static, plain)),
        plain_victim=shift(change(estimates["victim"], static, plain)),
        full_victim=shift(2 * change(estimates["victim"], static)),
        negate_victim=shift(change(static, estimates["victim"])),
        person=shift(person[:, 1] - person[:, 0]),
        wrong=shift(person[:, 3] - person[:, 2]),
        fixed_static=(static * table).sum(1),
        fixed_joint=(moving * table).sum(1),
        context_static=(static * plain).sum(1),
        context_joint=(moving * plain).sum(1),
    )
    if u:
        models["update"] = shift(change(moving, first_read))
        models["old_static"] = shift(change(static, first_read))
    targeted(t, m, split, u, held, estimates, train, test, m["evidence"], models)
    print(
        "held",
        AGES[u],
        split,
        held.sum(),
        [
            (k, round(float(((models[k][held] - t["y"][held]) ** 2).mean()), 7))
            for k in ("chain", "joint", "direction", "plain", "person")
        ],
        flush=True,
    )
    return held, models, estimates, table


def fresh_evidence(z, t, u):
    # Own is the side that tied. Signs are reversed to return T probabilities.
    h = t["h"]
    ours = t["b"][:, None] // 5 == SLOT // 5
    signed = np.where(ours, 1.0, -1.0)
    start = z["grid"][h, 3]
    now = z["grid"][h, 3 + 4 * u]
    size = (start[:, :5, 5] > 0).sum(1).clip(1)

    def balance(v):
        return (signed * v).sum(1)

    def advantage(v):
        return np.where(ours, v, 0).max(1) - np.where(~ours, v, 0).max(1)

    hp = (now[:, :, 5] - start[:, :, 5]) / 100
    harm = np.c_[
        balance(hp), balance(hp) / size, balance(hp * np.sqrt(start[:, :, 7].clip(min=0) / 5000)), advantage(-hp)
    ]
    pulses = t["audio"][:, u]
    live = now[:, :, 5] > 0
    step = np.linalg.norm(now[:, :, :3] - start[:, :, :3], axis=2).clip(max=140)
    cue = np.c_[
        balance(pulses[:, :, 0]),
        balance(pulses[:, :, 1]),
        balance(pulses[:, :, 2]),
        balance(live & (now[:, :, 14] > 0)),
        balance(step),
        advantage(step),
        balance(live & (now[:, :, 9] > 0)),
        now[:, :, 13].max(1) - start[:, :, 13].max(1),
    ]

    def opportunity(x, idx):
        g = z["g"][h, idx]
        ready = (x[:, :, 5] > 0) & (x[:, :, 8] > 0) & (x[:, :, 9] <= 0) & (x[:, :, 14] <= 0)
        rival = SLOT[:, None] // 5 != SLOT[None, :] // 5
        aim = g[:, :, :, 6] * rival * ready[:, :, None]
        sight = g[:, :, :, 3] * rival
        return np.c_[
            advantage(aim.max(2)),
            balance(aim.max(2)),
            advantage(sight.max(2)),
            balance(sight.sum(2)),
            balance(aim.max(2) > 0.3),
            balance(aim.max(2) * x[:, :, 5] / 100),
        ]

    change = opportunity(now, 4 * u) - opportunity(start, 0)
    return dict(hp=harm, cue=cue, sight=change, fresh=np.c_[harm, cue, change])


def targeted(t, m, split, u, held, estimates, train, test, evidence, models):
    # Residualize each training event against tie-time controls. Fit its
    # additive logit value conditional on those controls using training rows.
    side = -m["signs"]
    y = np.where(side > 0, t["y"], 1 - t["y"])
    actual = (t["lead"][:, None] == np.arange(3)).astype(float)

    def branch(p):
        gap = p[:, 1] - p[:, 0]
        return np.c_[gap, gap / m["count"].clip(1), gap * m["post"], p[:, 2]]

    obs = dict(event=branch(actual))
    if u:
        obs.update(evidence)
        obs["event_hp"] = np.c_[branch(actual), evidence["hp"]]
        obs["event_fresh"] = np.c_[branch(actual), evidence["fresh"]]
    base = models["chain"]
    residual = {}
    for tr, te in zip(train, test, strict=True):
        if not te.any():
            continue
        x = normalize(t["control"], tr)
        a = x[tr]
        beta = logistic(a, y[tr], penalty=180)
        q = expit(a @ beta)
        weight = q * (1 - q)
        prior = np.eye(a.shape[1]) * 180
        prior[0, 0] = 0
        rhs = a.T * weight
        lhs = rhs @ a + prior
        for key, f in obs.items():
            sd = f[tr].std(0).clip(min=0.08)
            h = f[tr] / sd
            expected = np.linalg.solve(lhs, rhs @ h)
            innovation = h - a @ expected
            reg = np.eye(h.shape[1]) * 100
            coef = np.linalg.solve((innovation.T * weight) @ innovation + reg, innovation.T @ (y[tr] - q))
            if key.startswith("event"):
                aliases = ("joint", "static", "reverse") if key == "event" else ("joint", "static")
            else:
                aliases = ("now",)
            for name in aliases:
                if name == "now":
                    v = f[te]
                    label = key
                else:
                    v = np.c_[branch(estimates[name])[te], f[te, 4:]]
                    label = key + "_" + name
                out = residual.setdefault(label, np.zeros(len(base)))
                out[te] = (v / sd - x[te] @ expected) @ coef
    for label, value in residual.items():
        factor = base * (1 - base) * side * value
        models[label] = (base + 0.5 * factor).clip(0.001, 0.999)
        if label in ("event_joint", "event_hp_joint", "fresh", "hp"):
            models["strong_" + label] = (base + factor).clip(0.001, 0.999)
    if u:
        models["hp_update"] = (models["hp"] + models["update"] - base).clip(0.001, 0.999)
        models["hp_joint"] = (models["hp"] + models["joint"] - base).clip(0.001, 0.999)
    assert np.array_equal(np.flatnonzero(held), np.flatnonzero(test.any(0)))


def score(t, m, split, u, held, models, estimates, table, rows):
    frame = t["frame"]
    y = t["y"]
    age = AGES[u]
    _, idx = np.unique(t["r"][held], return_index=True)
    first = np.zeros(len(held), bool)
    first[np.flatnonzero(held)[idx]] = True
    if split == "strict":
        for tag, mask in dict(
            all=held,
            small=held & (m["count"] <= 2),
            large=held & (m["count"] > 2),
            planted=held & m["post"],
            pre=held & ~m["post"],
        ).items():
            for cat in range(3):
                use = mask & (t["lead"] == cat)
                if not use.any():
                    continue
                rows.append(
                    dict(
                        task="realized",
                        split=split,
                        scope=tag,
                        age=age,
                        lead=("regain", "swing", "hold")[cat],
                        n=use.sum(),
                        wins=y[use].sum(),
                        rate=y[use].mean(),
                        held_price=table[use, cat].mean(),
                        retained=(t["end"][use] == cat).mean(),
                        former_won=(y[use] == (m["prev"][use] == 0)).mean(),
                    )
                )
    pairs = [
        ("chain", v)
        for v in models
        if v not in ("static", "chain", "fixed_static", "fixed_joint", "context_static", "context_joint")
    ]
    pairs += [
        ("fixed_static", "fixed_joint"),
        ("context_static", "context_joint"),
        ("reverse", "joint"),
        ("single", "joint"),
        ("wrong", "person"),
        ("direction", "joint"),
    ]
    pairs += [
        ("event_static", "event_joint"),
        ("event_reverse", "event_joint"),
        ("back_victim", "victim"),
        ("single_victim", "victim"),
        ("shooter", "victim"),
        ("victim", "direction"),
        ("joint", "victim"),
    ]
    if u:
        pairs += [
            ("old_static", "update"),
            ("hp", "hp_update"),
            ("hp", "hp_joint"),
            ("event_hp_static", "event_hp_joint"),
            ("event_fresh_static", "event_fresh_joint"),
            ("fresh", "event_fresh_joint"),
            ("hp", "event_hp_joint"),
        ]
    scopes = dict(all=held, first=first)
    if split == "strict":
        scopes.update(
            small=held & (m["count"] <= 2),
            large=held & (m["count"] > 2),
            planted=held & m["post"],
            pre=held & ~m["post"],
            trade=held & m["flags"]["trade"],
            new_line=held & m["flags"]["new_line"],
        )
    for tag, use in scopes.items():
        if not use.any():
            continue
        for ref, key in pairs:
            if tag != "all" and not (
                ref == "chain"
                and key
                in (
                    "joint",
                    "update",
                    "person",
                    "direction",
                    "plain",
                    "event_joint",
                    "event_hp_joint",
                    "hp_update",
                    "victim",
                )
            ):
                continue
            old = models[ref][use]
            p = models[key][use]
            win = y[use]
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            loss = (p - win) ** 2
            base = (old - win) ** 2
            bins = np.floor(10 * p).astype(int).clip(0, 9)
            stats_ = stats(frame.iloc[use], base - loss)
            rows.append(
                dict(
                    task="win",
                    split=split,
                    scope=tag,
                    age=age,
                    ref=ref,
                    model=key,
                    n=use.sum(),
                    rounds=np.unique(t["r"][use]).size,
                    rate=win.mean(),
                    forecast=p.mean(),
                    score=loss.mean(),
                    base=base.mean(),
                    gain=(base - loss).mean(),
                    ece=abs(np.bincount(bins, weights=p - win)).sum() / len(p),
                    change=abs(p - old).mean(),
                    nll=-np.log(np.where(win, p, 1 - p).clip(1.0e-10)).mean(),
                    **stats_,
                )
            )
            if tag == "all" and ref == "chain" and key in ("joint", "person", "update", "event_joint", "hp_update"):
                print(
                    "score",
                    split,
                    age,
                    key,
                    *(round(float(rows[-1][x]), 7) for x in ("base", "score", "gain", "series_low", "series_high")),
                    flush=True,
                )
    # Distinguish the narrower projected-victim contrast from the primary.
    for ref, key in (
        ("static", "victim"),
        ("static", "shooter"),
        ("static", "joint"),
        ("back_victim", "victim"),
        ("shooter", "victim"),
    ):
        target = t["lead"][held, None] == np.arange(3)
        a = estimates[ref][held]
        b = estimates[key][held]
        before = ((a - target) ** 2).sum(1)
        after = ((b - target) ** 2).sum(1)
        rows.append(
            dict(
                task="lead",
                split=split,
                scope="all",
                age=age,
                ref=ref,
                model=key,
                n=held.sum(),
                score=after.mean(),
                base=before.mean(),
                gain=(before - after).mean(),
                **stats(frame.iloc[held], before - after),
            )
        )
    if split == "strict":
        change = models["victim"] - models["chain"]
        if u:
            for label, idx in (("help", change * (2 * y - 1) > 0), ("miss", change * (2 * y - 1) < 0)):
                ids = np.flatnonzero(held & idx)
                for k in ids[np.argsort(-abs(change[ids]))[:3]]:
                    f = frame.iloc[k]
                    print(
                        "focus",
                        label,
                        f["demo"],
                        f["round"],
                        t["r"][k],
                        t["tick"][k],
                        round(f["seconds"] + 0.5, 4),
                        slot(t["b"][k]),
                        slot(t["a"][k]),
                        "static",
                        estimates["static"][k].round(4),
                        "victim",
                        estimates["victim"][k].round(4),
                        "T",
                        *[
                            round(float(models[v][k]), 4)
                            for v in ("chain", "victim", "back_victim", "shooter", "joint")
                        ],
                        "actual",
                        t["when"][k],
                        slot(t["who"][k]),
                        slot(t["victim"][k]),
                        "T-won",
                        y[k],
                        flush=True,
                    )
        change = models["joint"] - models["chain"]
        for label, q in (("help", change * (2 * y - 1) > 0), ("miss", change * (2 * y - 1) < 0)):
            i = np.flatnonzero(held & q)
            for k in i[np.argsort(-abs(change[i]))[:4]]:
                f = frame.iloc[k]
                print(
                    "example",
                    label,
                    age,
                    f["demo"],
                    f["round"],
                    round(f["seconds"] + age / 64, 4),
                    t["r"][k],
                    t["tick"][k],
                    slot(t["b"][k]),
                    slot(t["a"][k]),
                    "size",
                    m["count"][k],
                    "post",
                    bool(m["post"][k]),
                    "static",
                    estimates["static"][k].round(3),
                    "moving",
                    estimates["joint"][k].round(3),
                    "T-prices",
                    table[k].round(3),
                    "T-win",
                    *[round(float(models[v][k]), 4) for v in ("chain", "joint", "person")],
                    "actual",
                    t["when"][k],
                    slot(t["who"][k]),
                    slot(t["victim"][k]),
                    "T",
                    y[k],
                    flush=True,
                )


def main():
    z, t = load()
    bank = paths(z, t)
    rows = []
    earlier = {}
    for u in range(2):
        m = snapshots(z, t, u, bank)
        m["evidence"] = fresh_evidence(z, t, u)
        for split in SPLITS:
            held, models, estimates, table = price(t, z, m, u, split, earlier.get(split))
            if not u:
                earlier[split] = estimates["joint"]
            score(t, m, split, u, held, models, estimates, table, rows)
    pd.DataFrame(rows).to_csv(OUT / "rubycue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
