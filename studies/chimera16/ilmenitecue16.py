"""Ilmenite. Can a second player cover a teammate helping after a wound?

Development only. Forecast from the end of tick +16 on Feldspar fresh
preplant gun injuries. Keep all still active clocks without deaths from
impact through +16 and require at least two live teammates besides the
victim. An earlier helper hit is allowed and observed. No filtering on
a future kill, survival or elapsed time. Use opposing poses for replay
analysis. This does not identify game knowledge, intentional aid or
whether any intervention caused a change of outcome.

Fixed primary before scoring. From +17 through +144 (two seconds after
decision) predict one of four outcomes. Rescue means a teammate kills
the shooter by gun with both victim and that helper surviving through
the horizon. Trade requires the shooter to kill the victim by gun first
and a helper to kill the shooter by gun strictly later and survive.
Double requires the victim AND at least one helper killed by opposing
firearms with the shooter still alive. Other includes everything else.
Survival stops at round end. Tied kills cannot be ordered. Compare
strict held summed Brier of Linked and Pool. Smooth the three positive
rates by linear ridge on identical rows, clip to [0,1], shrink sums
above one proportionally, assign the remainder to Other. Strict excludes
both teams, tournament and map. Teams excludes both teams and event.
The three panels overlap. Series intervals resample whole series with
fixed held predictions and overlapping injury windows.

Best models the most ready nominal returner among the helpers, victim
and shooter state including exposure and their opposing pressures. Pool
adds runner-up and team summaries by channel, including the strongest
other enemies threatening helpers. Linked adds two kinds of interaction.
Cross combines alignment to the same shooter with timing of a newly
acquired angle, a victim or helper on another bearing, and both players'
discharges. Shield asks if that particular helper is exposed to a
different enemy and whether a second helper can engage THAT opponent.
Use soft angle and range for unseen threats as well as current potential
view. Salal provides approximate wall, smoke, scope and flash tests,
never a guarantee of actual perception. No future outcome enters a fit
for the held panels.

Wrong rotates the other opponents' pressures and bearing vectors among
living helpers only in the additional interactions, preserving Pool.
Old uses those interactions computed at impact. Stale freezes the entire
opportunity block at impact and retains the victim and shooter core.
Early compares the new aim state with -16 rather than impact.
Secondary targets include allied firearm damage before the victim's
next opposing gun injury or death while the victim survives (help_live),
the victim dying and a teammate dying to a DIFFERENT opponent from the
original shooter (outside, regardless of shooter survival), allied gun
damage to the shooter from two different helpers (two), and a win for
the victim's side.

Exploratory checks. Split predictions condition on three possibilities
for the wound victim over the next two seconds (survive, gun death by
the shooter, any other death). Learn branch prices under actual roles
only in training. At test mix their forecasts by fitted role probabilities.
Guarded uses the Shield additions. Matched branch variants Lone,
Split, Coordinated, Before, Wrong_role, Relabel and Vulnerable respectively
use Best, Pool, Linked, History, Rotate, Unbind and Exposure. Rotate
changes which helper faces
the outside threats. Unbind changes the identity of the other opponent,
preserving the threatened helper. History freezes additional terms at
impact. Exposure omits all terms involving coverage of that enemy by a
different teammate. Action and Busy add detailed recent fire, injury,
steps and damage dealt by the lead helper to Split and Guarded.
Every forecast shares the same risk set and folds.

An exploratory check of the leading helper uses an alignment weight
above .25. This weight combines head-to-torso angular error with range,
potential view, ammo, reload, flash and recent discharge. A helper
is contested when any other opponent has weight above .1 to that helper.
Compare contested to other leaders in the same cohort using unadjusted
rates and rates minus held predictions. The controls do not make
situations exchangeable. Never infer causal rescue. Also check .05 and
.2, the first eligible such lead per round, and those without a recent
incoming gun hit on the leading helper (-7 through +16). Contrast
intervals resample series jointly across groups, excluding draws that
omit a group. Positive contrast means higher event rate or residual in
contested rows. Return in this diagnostic is Rescue or Trade.
Hero is whether the predicted best helper is the
first assisting player (including tied first). Other helpers
are not constrained to survive
for this measure. Descriptive observations and binary scores are
exploratory. First crossing per round at each threshold, ties by score
then row order, lead in seconds to confirming kill or hit on correct
calls. Death and reply times in examples are ticks from impact.
"""

import numpy as np
import pandas as pd
from feldsparcue16 import build, dataset
from garnetcue16 import annotate, draws, markers, stats
from hematitecue16 import keys
from history16 import OUT
from peonycue16 import slot
from varisciteview16 import ridge

TASKS = ("rescue", "trade", "double")


def load():
    data = dataset()
    t = build(data, 16)
    annotate(t, data, markers())
    e = keys(data[1], ("r", "tick", "i", "j")).get_indexer(keys(t, ("r", "tick", "k", "v")))
    assert e.min() >= 0
    with np.load(OUT / "salalbank-local.npz") as f:
        idx = f["e"].searchsorted(e)
        np.testing.assert_array_equal(f["e"][idx], e)
        z = {k: f[k][idx] for k in ("r", "i", "j", "clock", "order", "pos", "geom", "signal", "live", "ally")}
    for a, b in zip(("r", "i", "j", "clock"), ("r", "k", "v", "tick"), strict=True):
        np.testing.assert_array_equal(z[a], t[b])
    np.testing.assert_array_equal(t["size"], z["ally"].sum(1))
    np.testing.assert_array_equal(z["live"], z["pos"][:, :, -1, 5] > 0)
    t["use"] = t["size"] >= 2
    t["ok"] = z["ally"]
    t["person_id"] = z["order"][:, :5]
    t["shooter"] = 5 + t["k"] % 5
    t["victim_id"] = t["v"] % 5
    t["state"] = z["pos"]
    t["events"] = z["signal"]
    t["geo"] = z["geom"]
    t["live"] = z["live"]
    activate(t, data[-1])
    return t


def activate(t, events):
    n = len(t["r"])
    row = np.arange(n)
    ids = t["person_id"]
    v = t["v"]
    s = t["k"]
    start, end = np.searchsorted(events[:, 0], [t["r"], t["r"] + 1])
    counts = end - start
    g = np.repeat(row, counts)
    ix = np.arange(len(g)) + (start - counts.cumsum() + counts)[g]
    dt = events[ix, 1] - t["tick"][g]
    use = (dt > -32) & (dt <= 144)
    g, dt = g[use], dt[use]
    i, j, gun, kind, hp = events[ix[use], 2:].T
    opp = (gun == 1) & (i >= 0) & (j >= 0) & (i // 5 != j // 5)
    kill = opp & (kind == 1)
    hit = opp & (kind == 0) & (hp > 0)
    died = (kind == 1) & (j >= 0)

    def first(m, person):
        q = m & (dt > 16)
        out = np.full((n, 10), 999)
        np.minimum.at(out, (g[q], person[q]), dt[q])
        return out

    dead = first(died, j)
    np.testing.assert_array_equal(dead[row, v], t["fatal"])
    replied = (j == s[g]) & (i != v[g])
    attacked = first(hit & replied, i)
    killed = first(kill & replied, i)
    finish = first(kill & (i == s[g]), j)[row, v]
    gun_dead = first(kill, j)
    different = first(kill & (i != s[g]), j)
    survivor = dead[row, v] == 999
    alive = dead[row, s] == 999
    assisted = attacked[row[:, None], ids]
    allydead = gun_dead[row[:, None], ids]
    other = different[row[:, None], ids]
    killer_time = killed.min(1)
    took = killer_time < 999
    helper = killed.argmin(1)
    safe = took & (dead[row, helper] == 999)
    rescue = safe & survivor
    trade = safe & (finish < killer_time)
    loss = np.where(t["ok"], allydead, 999).min(1)
    victim_down = gun_dead[row, v] < 999
    double = (loss < 999) & victim_down & alive
    outside = (np.where(t["ok"], other, 999).min(1) < 999) & victim_down
    help_live = t["outcomes"]["aid"] & survivor
    two = np.sum((assisted < 999) & t["ok"], 1) >= 2
    assert np.all(rescue + trade.astype(int) + double <= 1)
    t["target"] = dict(
        rescue=rescue,
        trade=trade,
        double=double,
        help_live=help_live,
        outside=outside,
        two=two,
        death=~survivor,
        win=t["win"],
    )
    t["lead"] = dict(
        rescue=killer_time,
        trade=killer_time,
        double=np.maximum(loss, gun_dead[row, v]),
        outside=np.maximum(np.where(t["ok"], other, 999).min(1), gun_dead[row, v]),
        help_live=t["first"],
    )
    t["stage"] = np.where(survivor, 0, np.where(finish < 999, 1, 2))
    t["helper_id"] = np.where(took, helper, -1)
    t["kills_by"] = first(kill, j)
    t["killer_by"] = np.full_like(dead, -1)
    hk = kill & (dt > 16)
    t["killer_by"][g[hk], j[hk]] = i[hk]
    t["assist"] = assisted
    t["loss"] = loss
    t["return_hit"] = np.zeros((n, 5))
    t["old_hit"] = np.zeros((n, 5))
    for a, b, k in [(-16, 0, "old_hit"), (0, 16, "return_hit")]:
        sel = hit & replied & (dt > a) & (dt <= b)
        np.add.at(t[k], (g[sel], i[sel] % 5), hp[sel] / 100)
    print("eligible", t["use"].sum(), {k: int(y[t["use"]].sum()) for k, y in t["target"].items()}, flush=True)


def total(a):
    return np.linalg.norm(a, axis=-1)


def state(t, j):
    row = np.arange(len(t["r"]))
    p = t["state"][:, :, j]
    h = t["state"][:, :, max(j - 2, 0)]
    view = t["geo"][:, j]
    s = t["shooter"]
    v = t["victim_id"]
    a, b = p[row, s], p[row, v]
    evidence = t["events"][:, :, j - 1 : j + 1].max(2)
    armed = ((p[:, :, 8] > 0) & (p[:, :, 9] == 0) & (p[:, :, 14] <= 0)).astype(float)
    loud = evidence[:, :, 0]
    # For a blocked line retain a small term for proximity and pre-aim.
    power = (view[..., 6] + 0.12 * view[..., 0] * view[..., 4]) * (0.35 + 0.65 * armed[:, :, None])
    power *= 1 + 0.15 * loud[:, :, None]
    rx = view[row, s, :5]
    tx = view[row, :5, s]
    heading = power[row, :5, s]
    back = power[row, s, :5]
    ok = t["ok"]
    attack = ok * heading
    other = np.arange(5)[None, :] + 5 != s[:, None]
    rival = power[:, 5:, :5].transpose(0, 2, 1) * other[:, None, :]
    den = power[:, :5, 5:] * other[:, None, :]
    pressure = rival.max(2)
    opposing = den.max(2)
    distance = total(p[:, :5, :3] - a[:, None, :3])
    motion = total(p[:, :, :3] - h[:, :, :3]) / 60
    step = evidence[:, :, 1]
    hp = p[:, :, 5] / 100
    helper = attack + 0.03 * ok * tx[:, :, 4] + 0.03 * ok * np.exp(-distance / 800)
    best = np.where(ok, helper, -1).argmax(1)
    recently = t["return_hit"] if j == 5 else t["old_hit"] if j == 3 else np.zeros_like(t["old_hit"])
    target = t["geo"][:, max(j - 2, 0)]
    recent = tx[:, :, 6] - target[row, :5, s, 6]
    oneway = tx[:, :, 3] * (1 - rx[:, :, 3])
    near = total(p[:, :5, :3] - b[:, None, :3])
    # Ring of ally bearings at the shooter's eye.
    diff = p[:, :5, :3] - a[:, None, :3]
    diff /= total(diff)[:, :, None].clip(min=1)
    ally = np.stack(
        [
            tx[:, :, 0],
            np.exp(-near / 500),
            tx[:, :, 1],
            tx[:, :, 3],
            tx[:, :, 4],
            tx[:, :, 5],
            tx[:, :, 6],
            heading,
            rx[:, :, 6],
            back,
            pressure,
            opposing,
            recent,
            oneway,
            hp[:, :5],
            recently,
            armed[:, :5],
            motion[:, :5],
            loud[:, :5],
            step[:, :5],
            heading * loud[:, :5],
        ],
        axis=-1,
    )
    # Condition on the actual pair, exposure to other enemies, team
    # resources and the same public clock. No future position enters.
    roster = np.c_[
        t["clock"] / 100,
        t["side"],
        t["size"] / 4,
        t["other"] / 5,
        (t["size"] + 1 == t["other"]),
        np.sign(t["size"] + 1 - t["other"]),
        hp[:, :5].sum(1) / 5,
        hp[:, 5:].sum(1) / 5,
        p[:, :5, 7].sum(1) / 16000,
        p[:, 5:, 7].sum(1) / 16000,
    ]
    core = np.c_[
        np.ones(len(v)),
        roster,
        t["damage"],
        a[:, 5:7] / 100,
        b[:, 5:7] / 100,
        a[:, 7] / 4000,
        b[:, 7] / 4000,
        a[:, 9:12],
        b[:, 9:12],
        armed[row, s],
        armed[row, v],
        evidence[row, s],
        evidence[row, v],
        motion[row, s],
        motion[row, v],
        rx[row, v],
        tx[row, v],
        heading[row, v],
        back[row, v],
        pressure[row, v],
        target[row, s, v, 6],
        target[row, v, s, 6],
        t["early"],
        t["vnow"][:, 6],
    ]
    lead = ally[row, best]
    # Preserve individual maximum incoming/outgoing threats, including
    # pairs unrelated to the shooter. Runner up excludes the lead helper.
    keep = ok & (np.arange(5) != best[:, None])
    extra = np.where(keep[:, :, None], ally, 0)
    pool = np.c_[extra.max(1), extra.sum(1) / 3]
    return dict(
        lead=lead,
        core=core,
        pool=pool,
        best=best,
        weight=heading,
        pressure=pressure,
        orientation=diff,
        back=back,
        rival=rival,
        den=den,
        sight=tx[:, :, 3],
        on=oneway,
        near=near,
        routine=loud[:, :5],
        armed=armed[:, :5],
    )


def interactions(t, current, previous, wrong=False, unbind=False):
    ok = t["ok"]
    row = np.arange(len(ok))
    v = t["victim_id"]
    now = current["weight"]
    before = previous["weight"]
    threat = current["rival"]
    direction = current["orientation"]
    if wrong:
        # Permute access from other opponents, preserving each player's
        # own alignment with the shooter and all marginal summaries.
        idx = np.broadcast_to(np.arange(5), ok.shape).copy()
        idx[t["g"], t["person"] % 5] = t["person"][t["wrong"]] % 5
        threat = threat[row[:, None], idx]
        direction = direction[row[:, None], idx]
    past = previous["rival"]
    if wrong:
        past = past[row[:, None], idx]
    if unbind:
        active = t["live"][:, 5:] & (np.arange(5)[None, :] + 5 != t["shooter"][:, None])
        change = np.broadcast_to(np.arange(5), active.shape).copy()
        r, c = np.where(active)
        num = active.sum(1)
        begin = num.cumsum() - num
        change[r, c] = c[begin[r] + (np.arange(len(c)) - begin[r] + 1) % num[r]]
        threat = np.take_along_axis(threat, change[:, None, :], axis=2)
        past = np.take_along_axis(past, change[:, None, :], axis=2)
    loud = current["routine"]
    inc = (now - before).clip(min=0)
    opening = (current["sight"] > 0) & (previous["sight"] == 0)
    # A second friendly could be the victim or another responder.
    pair = now[:, :, None] * now[:, None, :]
    sep = np.arccos((direction[:, :, None] * direction[:, None, :]).sum(-1).clip(-1, 1))
    angle = np.minimum(sep / (np.pi / 3), 1)
    helper = ok[:, :, None]
    vv = v[:, None, None] == np.arange(5)[None, None, :]
    groups = (helper & vv, helper & ok[:, None, :] & ~np.eye(5, dtype=bool))
    shot = loud[:, :, None] * loud[:, None, :]
    extra = []
    for choose in groups:
        values = [
            pair,
            pair * angle,
            pair * shot,
            pair * opening[:, :, None],
            inc[:, :, None] * inc[:, None, :],
            inc[:, :, None] * now[:, None, :],
            pair * angle * shot,
            pair * current["back"][:, None, :],
            pair * (1 - angle),
        ]
        extra.extend([np.max(q * choose, axis=(1, 2)) for q in values])
    # Which other opponent has THIS helper in their sights, and is
    # that particular rival covered by a different helper?
    reply = current["den"]
    teammate = groups[1]
    covering = np.max(reply[:, None, :, :] * teammate[:, :, :, None], axis=2)
    exposed = threat.max(2)
    loose = (threat * (1 - covering.clip(max=1))).max(2)
    guarded = (threat * covering).max(2)
    own = (threat * reply).max(2)
    fresh = (threat - past).clip(min=0).max(2)
    linked = [
        exposed * now,
        exposed * before,
        exposed * inc,
        now * (1 - exposed.clip(max=1)),
        guarded * now,
        own * now,
        loose * now,
        loose * inc,
        fresh * now,
        fresh * before,
        guarded,
        loose,
        own,
        exposed * loud,
        loose * loud,
        exposed * current["back"],
        fresh,
        guarded * opening,
    ]
    cross = np.column_stack(extra)
    shield = np.column_stack([np.max(q * ok, axis=1) for q in linked])
    return cross, shield


def features(t):
    prior = state(t, 1)
    first = state(t, 3)
    current = state(t, 5)
    core = current["core"]
    best = np.c_[core, current["lead"]]
    pool = np.c_[best, current["pool"]]
    cross, shield = interactions(t, current, first)
    relink = interactions(t, current, first, wrong=True)
    old = interactions(t, first, prior)
    early = interactions(t, current, prior)
    lead = current["best"]
    t["top"] = lead
    t["runner"] = np.where(t["ok"] & (np.arange(5) != lead[:, None]), current["weight"], 0).max(1)
    t["seen"] = (current["sight"] * t["ok"]).sum(1)
    t["strength"] = current["weight"][np.arange(len(lead)), lead]
    t["danger"] = current["pressure"][np.arange(len(lead)), lead]
    t["open"] = (t["ok"] & (current["sight"] > 0) & (first["sight"] == 0)).any(1)
    additional = interactions(t, current, first, unbind=True)[1]
    t["rival"] = current["rival"][np.arange(len(lead)), lead].argmax(1)
    t["rival_global"] = t["rival"] + 5 * (t["k"] // 5)
    # Explicit recent-damage and separate-fight control for the lead
    # helper. The underlying history includes any opposing gun exchange.
    update = t["events"][np.arange(len(lead)), lead, 3:6, :4]
    t["unhurt"] = update[:, :, 3].max(1) == 0
    active = np.c_[pool, update.reshape(len(lead), -1)]
    return dict(
        core=core,
        best=best,
        pool=pool,
        active=active,
        stress=np.c_[active, shield],
        exposure=np.c_[pool, shield[:, [0, 1, 2, 3, 5, 8, 9, 12, 13, 15, 16]]],
        rotate=np.c_[pool, relink[1]],
        unbind=np.c_[pool, additional],
        history=np.c_[pool, old[1]],
        cross=np.c_[pool, cross],
        shield=np.c_[pool, shield],
        linked=np.c_[pool, cross, shield],
        wrong=np.column_stack([pool, *relink]),
        old=np.column_stack([pool, *old]),
        early=np.column_stack([pool, *early]),
        stale=np.column_stack([core, first["lead"], first["pool"], *old]),
    )


def fit(t, table):
    y = np.column_stack(list(t["target"].values())).astype(float)
    bank = {}
    for label, x in table.items():
        assert np.isfinite(x).all()
        preds = ridge(x, y, t["use"], t["group"], t["folds"], 60, True)
        for s, law in preds.items():
            law = law.clip(0, 1)
            law[:, :3] /= np.maximum(1, law[:, :3].sum(1, keepdims=True))
            bank[s, label] = law
    # Integrate all possible outcomes of the principal duel.
    for key, name in [
        ("best", "lone"),
        ("pool", "split"),
        ("shield", "guarded"),
        ("rotate", "wrong_role"),
        ("unbind", "relabel"),
        ("history", "before"),
        ("exposure", "vulnerable"),
        ("linked", "coordinated"),
        ("active", "action"),
        ("stress", "busy"),
    ]:
        x = table[key]

        def solve(m, ys, x=x):
            return ridge(x, ys, m & t["use"], t["group"], t["folds"], 60, True)

        stage = t["stage"]
        mass = solve(t["use"], np.eye(3)[stage])
        pricing = [solve(stage == c, y) for c in range(3)]
        for s in t["folds"]:
            branch = mass[s].clip(0.0001, 1)
            branch /= branch.sum(1, keepdims=True)
            rates = np.stack([p[s].clip(0, 1) for p in pricing], axis=1)
            rates[:, :, :3] /= np.maximum(1, rates[:, :, :3].sum(2, keepdims=True))
            law = (branch[:, :, None] * rates).sum(1)
            bank[s, name] = law
    return bank


def joint(p):
    return np.c_[p[:, :3], 1 - p[:, :3].sum(1)]


def calibrate(t, y, p, task, label, rows):
    for cut in [0.1, 0.2, 0.35]:
        order = np.lexsort((-p, t["tick"], t["r"]))
        idx = order[t["use"][order] & (p[order] >= cut)]
        idx = idx[np.unique(t["r"][idx], return_index=True)[1]]
        if not len(idx):
            continue
        hit = idx[y[idx]]
        lead = t["lead"][task][hit] - 16
        assert (lead > 0).all() and (lead <= 128).all()
        rows.append(
            dict(
                scope="alert",
                split="strict",
                task=task,
                model=label,
                cut=cut,
                n=len(idx),
                events=len(hit),
                expected=p[idx].sum(),
                lead=np.median(lead) / 64 if len(hit) else np.nan,
                delayed=(lead >= 64).sum(),
                won=t["win"][idx].sum(),
            )
        )


def audit(t, p, rows):
    row = np.arange(len(t["r"]))
    top = t["top"]
    first = t["assist"].min(1)
    ready = t["strength"] > 0.25
    extra = t["runner"] > 0.15
    t["hero"] = (first < 999) & (t["assist"][row, top] == first)
    groups = dict(
        all=t["use"],
        none=t["seen"] == 0,
        one=t["seen"] == 1,
        two=t["seen"] >= 2,
        armed=ready,
        open=t["open"],
        held=(t["seen"] > 0) & ~t["open"],
        backup=ready & extra,
        solo=ready & ~extra,
        threat=ready & (t["danger"] > 0.1),
        free=ready & (t["danger"] <= 0.1),
        five=(t["size"] == 4) & (t["other"] == 5),
    )
    for scope, active in groups.items():
        m = active & t["use"]
        if not m.any():
            continue
        for j, (name, y) in enumerate(t["target"].items()):
            new = p["strict", "linked"][m, j]
            best = p["strict", "best"][m, j]
            gain = y[m] - best
            rows.append(
                dict(
                    scope=scope,
                    split="strict",
                    task=name,
                    model="audit",
                    n=m.sum(),
                    events=y[m].sum(),
                    expected=new.sum(),
                    baseline=best.sum(),
                    residual=gain.mean(),
                    hero=t["hero"][m].sum(),
                    holding=(first[m] < 999).sum(),
                    **stats(t["frame"].iloc[m], gain),
                )
            )
    return groups


def score(t, b, panel, rows):
    masks = audit(t, b, rows)
    y = np.column_stack(list(t["target"].values())).astype(float)
    names = list(t["target"])
    checks = [
        ("linked", "pool"),
        ("linked", "best"),
        ("best", "core"),
        ("pool", "best"),
        ("linked", "wrong"),
        ("linked", "early"),
        ("linked", "old"),
        ("linked", "stale"),
        ("cross", "pool"),
        ("shield", "pool"),
        ("linked", "shield"),
        ("linked", "cross"),
        ("shield", "rotate"),
        ("shield", "unbind"),
        ("shield", "exposure"),
        ("shield", "history"),
        ("guarded", "split"),
        ("guarded", "lone"),
        ("busy", "action"),
        ("busy", "guarded"),
        ("action", "split"),
        ("guarded", "before"),
        ("guarded", "vulnerable"),
        ("guarded", "relabel"),
        ("guarded", "coordinated"),
        ("guarded", "shield"),
        ("guarded", "wrong_role"),
        ("split", "pool"),
        ("guarded", "best"),
    ]
    for s in panel:
        for a, c in checks:
            est, ref = b[s, a], b[s, c]
            for j, name in enumerate([*names, "joint"]):
                if name == "joint":
                    old = ((joint(y) - joint(ref)) ** 2).sum(1)
                    new = ((joint(y) - joint(est)) ** 2).sum(1)
                    label = y[:, :3].sum(1)
                    pred = est[:, :3].sum(1)
                else:
                    label = y[:, j]
                    pred = est[:, j]
                    old = (label - ref[:, j]) ** 2
                    new = (label - pred) ** 2
                use = ["all"]
                if (
                    s == "strict"
                    and name in ("joint", "double", "rescue")
                    and (a, c)
                    in (("linked", "best"), ("linked", "pool"), ("guarded", "split"), ("guarded", "wrong_role"))
                ):
                    use += ["threat", "armed", "open", "five", "two"]
                for group in use:
                    ok = masks[group] & t["use"]
                    gain = (old - new)[ok]
                    rows.append(
                        dict(
                            scope=group,
                            split=s,
                            task=name,
                            model=a,
                            ref=c,
                            n=ok.sum(),
                            events=label[ok].sum(),
                            expected=pred[ok].sum(),
                            old=old[ok].mean(),
                            score=new[ok].mean(),
                            gain=gain.mean(),
                            **stats(t["frame"].iloc[ok], gain),
                        )
                    )
        if s == "strict":
            for task in t["lead"]:
                j = names.index(task)
                for name in ("best", "pool", "linked", "guarded", "shield"):
                    calibrate(t, t["target"][task], b[s, name][:, j], task, name, rows)
    frame = pd.DataFrame(rows)
    print(
        frame.query("task=='joint' and scope=='all' and split=='strict' and (model=='guarded' or ref=='pool')")[
            ["model", "ref", "score", "old", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


def examples(t, b):
    helper = t["person_id"][np.arange(len(t["r"])), t["top"]]
    for j, label in enumerate(TASKS):
        p = b["strict", "linked"][:, j]
        direct = b["strict", "best"][:, j]
        choices = t["use"] & t["target"][label]
        for key, m in [("success", choices), ("miss", t["use"] & ~t["target"][label])]:
            i = np.where(m)[0]
            if not len(i):
                continue
            priority = p[i] - direct[i] if key == "success" else p[i]
            k = i[priority.argmax()]
            f = t["frame"].iloc[k]
            act = t["helper_id"][k]
            print(
                label,
                key,
                f.demo,
                f["round"],
                t["r"][k],
                t["tick"][k],
                slot(t["v"][k]),
                slot(t["k"][k]),
                "best",
                slot(helper[k]),
                "finish",
                slot(act) if act >= 0 else "-",
                "probs",
                np.round([direct[k], p[k], b["strict", "guarded"][k, j]], 4),
                "threat",
                round(t["danger"][k], 3),
                "views",
                int(t["seen"][k]),
                "support",
                round(t["strength"][k], 3),
                round(t["runner"][k], 3),
                "first,saved,death,loss",
                [t[q][k].item() for q in ("first", "helper", "fatal", "loss")],
                "won",
                t["win"][k],
                flush=True,
            )


def contrast(t, b, rows):
    active = (t["strength"] > 0.25) & t["use"]
    code = pd.factorize(t["frame"].series)[0]
    w = draws(code.max() + 1)
    names = list(t["target"])
    outcomes = np.column_stack(list(t["target"].values()))
    first = np.zeros(len(active), bool)
    first[np.where(active)[0][np.unique(t["r"][active], return_index=True)[1]]] = True
    for scope, cut, select in [("contrast", c, active) for c in (0.05, 0.1, 0.2)] + [
        ("unhurt", 0.1, active & t["unhurt"]),
        ("once", 0.1, active & first),
    ]:
        m = (t["danger"] > cut) & select
        c = select & ~m
        for name in ["return", "double", "help_live", "win"]:
            j = [0, 1] if name == "return" else [names.index(name)]
            y = outcomes[:, j].sum(1)
            for model in ("raw", "best", "split", "guarded", "action", "busy"):
                pred = np.zeros_like(y) if model == "raw" else b["strict", model][:, j].sum(1)
                z = y - pred

                def mean(use, z=z):
                    weights = w @ np.bincount(code, weights=use)
                    return np.divide(
                        w @ np.bincount(code, weights=z * use), weights, out=np.full(len(w), np.nan), where=weights > 0
                    )

                low, high = np.nanquantile(mean(m) - mean(c), [0.025, 0.975])
                rows.append(
                    dict(
                        scope=scope,
                        task=name,
                        model=model,
                        split="strict",
                        n=m.sum(),
                        cut=cut,
                        events=y[m].sum(),
                        expected=pred[m].sum(),
                        free_n=c.sum(),
                        free_events=y[c].sum(),
                        free_expected=pred[c].sum(),
                        residual=z[m].mean() - z[c].mean(),
                        series_low=low,
                        series_high=high,
                    )
                )
    helper = t["person_id"][np.arange(len(active)), t["top"]]
    rival = t["rival_global"]
    src = t["killer_by"][np.arange(len(active)), helper]
    contested = active & (t["danger"] > 0.1)
    for name, mask in [
        ("covered", t["target"]["double"] & (src == rival)),
        ("unhurt", t["target"]["double"] & (src == rival) & t["unhurt"]),
        ("trade", t["target"]["trade"]),
        ("return", t["target"]["rescue"]),
    ]:
        idx = np.flatnonzero(contested & mask)
        if not len(idx):
            continue
        k = idx[t["danger"][idx].argmax()]
        f = t["frame"].iloc[k]
        print(
            "contest",
            name,
            f.demo,
            f["round"],
            t["r"][k],
            t["tick"][k],
            slot(t["v"][k]),
            slot(t["k"][k]),
            slot(helper[k]),
            slot(rival[k]),
            "split",
            b["strict", "split"][k, :3].round(4),
            "guarded",
            b["strict", "guarded"][k, :3].round(4),
            "helper loss",
            t["kills_by"][k, helper[k]],
            "victim death",
            t["fatal"][k],
        )


def main():
    t = load()
    table = features(t)
    b = fit(t, table)
    rows = []
    score(t, b, t["folds"], rows)
    examples(t, b)
    contrast(t, b, rows)
    pd.DataFrame(rows).to_csv(OUT / "ilmenitecue.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
