"""How much does a lost covering ally tell us after the first death?

Exact first opposing firearm death in development. Each of the victim's
four surviving teammates gets one forecast. Pick the most threatening
enemy solely from current pose and estimate whether the dead teammate
was the only ally covering that enemy one tick earlier. A clear line to a
threat with aim error under 45 degrees and no recorded flash is potential
coverage, not observed perception, defensive intent or a causal effect.
Retain short rounds, silent fights and deaths on either side.
Injury means any gun damage within 3s, fatal any opposing death
within 3s and next the unique next death by an opponent within 3s.
These include trades after the opening. Panel forecasts include all nine
survivors and no qualifying next death. Normalized direct scores divide
by their sum only when exceeding one. Reweighted direct scores instead
share the same total event mass as the exponential race model.
No outcomes
after the sampled tick are inputs. Series bootstrap treats fits as fixed.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays
from sklearn.linear_model import LogisticRegression
from startcover16 import bootstrap


def events(z):
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    n = len(z["r"])
    first = np.zeros((n, 10), bool)
    fatal = np.zeros_like(first)
    costs = np.full((n, 10, 10), 999, dtype=int)
    shots = np.zeros((n, 10), bool)
    hurt = np.zeros((n, 10, 10), bool)
    for a, r in enumerate(z["r"]):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, t, i, j, gun, kind, damage = log[lo:hi].T
        t = t - z["tick"][a]
        kill = kind == 1
        dead = np.full(10, 10**7)
        np.minimum.at(dead, j[kill & (j >= 0)], t[kill & (j >= 0)])
        assert dead[z["victim"][a]] == 0 and (dead <= 0).sum() == 1
        opp = (i >= 0) & (j >= 0) & (i // 5 != j // 5) & (dead[i] >= t)
        fatal[a, j[opp & kill & (t > 0) & (t <= 192)]] = True
        next_tick = t[kill & (t > 0)].min(initial=999)
        which = np.flatnonzero(kill & (t == next_tick))
        if next_tick <= 192 and len(which) == 1 and opp[which[0]]:
            first[a, j[which[0]]] = True
        valid = opp & (gun == 1) & (kind == 0) & (damage > 0)
        before = (t > -32) & (t <= 0)
        shot = before & (i >= 0) & (kind == 2) & (gun == 1)
        shots[a, i[shot]] = True
        h = valid & before
        hurt[a, i[h], j[h]] = True
        q = valid & (t > 0) & (t <= 192)
        np.minimum.at(costs[a], (i[q], j[q]), t[q])
    assert (first <= fatal).all()
    return first, costs, shots, hurt, fatal


def scene(d, z):
    path = OUT / "cascadehelp-local.npz"
    r = z["r"]
    ix = np.array([-32, -1, 0])
    x = z["x"][:, np.searchsorted(z["offsets"], ix)].copy()
    assert (x[:, 1, :, 5] > 0).all()
    valid = (x[:, 0, :, 5] > 0).all(1)
    x[~valid, 0] = x[~valid, 1]
    y = x.reshape(-1, 10, x.shape[-1])
    if not path.exists():
        wall, smoke = rays(d.iloc[np.repeat(r, 3)].reset_index(drop=True), y, (z["clock"][:, None] + ix / 64).ravel())
        np.savez_compressed(path, r=r, tick=z["tick"], wall=wall, smoke=smoke)
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["r"], r)
        np.testing.assert_array_equal(cache["tick"], z["tick"])
        clear = (cache["wall"] & ~cache["smoke"]).reshape(-1, 3, 10, 10)
    angle = degrees(y).reshape(clear.shape)
    cover = clear & (angle < 45) & (x[:, :, :, 14, None] <= 0)
    return x, angle, clear, cover, valid


def design(d, z):
    x, angle, clear, cover, valid = scene(d, z)
    first, costs, shots, hurt, fatal = events(z)
    n = len(z["r"])
    a = np.repeat(np.arange(n), 4)
    k, v = z["killer"][a], z["victim"][a]
    i = v // 5 * 5 + (v + np.tile(np.arange(1, 5), n)) % 5
    j = k[:, None] // 5 * 5 + np.arange(5)
    allies = i[:, None] // 5 * 5 + (i[:, None] + np.arange(1, 5)) % 5
    assert (allies == v[:, None]).sum() == len(a)
    u = x[:, 2]
    speed = np.linalg.norm(u[..., :3] - x[:, 0, :, :3], axis=-1).clip(0, 125) / 125
    dist = np.linalg.norm(u[:, :, None, :3] - u[:, None, :, :3], axis=3)
    closeness = np.exp(-dist / 800)
    aim = np.exp(-angle / 20)
    b = a[:, None]
    ii = i[:, None]
    gap = closeness[b, ii, j]
    open_in = clear[b, 2, j, ii]
    open_out = clear[b, 2, ii, j]
    face = aim[b, 2, j, ii]
    aligned = aim[b, 2, ii, j]
    # Threat assignment is deterministic and never uses future events or helper features.
    priority = gap * (0.25 + face) * (0.25 + open_in)
    order = priority.argmax(1)
    row = np.arange(len(a))

    def pick(v):
        return v[row, order]

    rival = pick(j)
    baseline = np.c_[
        i < 5,
        z["clock"][a] / 115,
        u[a, i, 13],
        u[a, i, 5] / 100,
        u[a, i, 6] / 100,
        u[a, i, 7] / 5000,
        u[a, i, 8] > 0,
        u[a, i, 9],
        u[a, i, 14] > 0,
        speed[a, i],
        shots[a, i],
        hurt[a, :, i].any(1),
        hurt[a, i, :].any(1),
        u[a, k, 5] / 100,
        u[a, k, 7] / 5000,
        closeness[a, k, i],
        aim[a, 2, k, i],
        aim[a, 2, i, k],
        clear[a, 2, k, i],
        clear[a, 2, i, k],
        rival == k,
    ]
    for f in (gap, face, aligned, priority, open_in, open_out, face * open_in, aligned * open_out):
        baseline = np.c_[baseline, pick(f), f.max(1)]
    baseline = np.c_[
        baseline,
        open_in.sum(1) / 5,
        open_out.sum(1) / 5,
        priority.sum(1),
        shots[a, rival],
        hurt[a, rival, i],
        hurt[a, i, rival],
        u[a, rival, 5] / 100,
        u[a, rival, 14] > 0,
        speed[a, rival],
    ]
    # Preserve potential threat and position of the dead player while testing
    # whether coverage adds more than proximity, spacing or ongoing fire.
    dx = x[a, 1, v, :3] - u[a, i, :3]
    adjacent = np.exp(-np.linalg.norm(dx, axis=1) / 800)
    pool = closeness[b, ii, allies] * (allies != v[:, None])
    pre = cover[a[:, None, None], 1, allies[:, :, None], j[:, None, :]]
    post = cover[a[:, None, None], 2, allies[:, :, None], j[:, None, :]]
    assert not post[allies == v[:, None]].any()
    count = pre.sum(1)
    alive = post.sum(1)
    # Hold prior cover counts fixed without supplying the loss implicitly
    # through the post-death count in the primary comparison.
    baseline = np.c_[baseline, pick(count) / 4, (count * priority).sum(1)]

    def details(slot):
        p = x[a, 1, slot, :3]
        distance = np.exp(-np.linalg.norm(p - u[a, i, :3], axis=1) / 800)
        threat_dist = np.exp(-np.linalg.norm(p - u[a, rival, :3], axis=1) / 800)
        return np.c_[
            distance,
            distance**2,
            threat_dist,
            shots[a, slot],
            hurt[a, slot, :].any(1),
            hurt[a, slot, rival],
            hurt[a, rival, slot],
        ]

    control = np.c_[baseline, details(v)]
    current = np.c_[control, pool.max(1), pool.sum(1), pick(alive) / 3, (alive * priority).sum(1)]
    # Cycle among the four possible helpers after excluding focal player.
    deadslot = (allies == v[:, None]).argmax(1)
    donor = allies[row, (deadslot + 1) % 4]

    def links(slot, t, enemy):
        here = cover[b, t, slot[:, None], enemy]
        total = cover[a[:, None, None], t, allies[:, :, None], enemy[:, None, :]].sum(1)
        only = here & (total == 1)
        strength = aim[b, t, slot[:, None], enemy]
        return np.c_[
            pick(here),
            pick(only),
            pick(strength),
            pick(strength * here),
            (here * priority).sum(1),
            (only * priority).sum(1),
            (strength * priority).sum(1),
            (strength * here * priority).sum(1),
            only.any(1),
            pick(only) * adjacent,
        ]

    true = links(v, 1, j)
    fake = links(donor, 1, j)
    rotated = links(v, 1, np.roll(j, 1, axis=1))
    past = links(v, 0, j)
    forms = dict(
        state=baseline,
        donor=np.c_[baseline, details(donor)],
        control=control,
        current=current,
        post=np.c_[current, true],
        lost=np.c_[control, true],
        wrong=np.c_[control, fake],
        rotated=np.c_[control, rotated],
        past=np.c_[control, past],
    )

    # Sensitivity to which surviving ally substitutes for the dead one.
    other = [links(allies[row, (deadslot + m) % 4], 1, j) for m in (2, 3)]
    forms.update(
        wrong2=np.c_[control, other[0]],
        wrong3=np.c_[control, other[1]],
        surviving=np.c_[control, np.mean([fake, *other], axis=0)],
        adjacent=np.c_[baseline, adjacent, adjacent**2],
    )
    # A teammate facing a different enemy can also become the next casualty.
    # Hold aggregate competing fights fixed and check same-opponent specificity.
    helpers = allies[allies != v[:, None]].reshape(len(a), 3)
    g = a[:, None, None]
    l = helpers[:, :, None]
    e = j[:, None, :]
    same = e == rival[:, None, None]
    kin = closeness[g, l, e]
    looming = kin * (0.25 + aim[g, 2, e, l]) * (0.25 + clear[g, 2, e, l])
    watching = kin * (0.25 + aim[g, 2, l, e]) * (0.25 + clear[g, 2, l, e])
    livecover = cover[g, 2, l, e]
    facing = cover[g, 2, e, l]
    assert (livecover.sum(1) == alive).all()

    def cluster(values, match):
        return np.column_stack([(v * match).max((1, 2)) for v in values])

    fight = [looming, watching, livecover, facing]
    all_fights = cluster(fight, True)
    shared = cluster(fight, same)
    rivals = cluster(fight, ~same)
    alt = cluster(fight, np.roll(same, 1, axis=2))
    activity = shots[b, helpers] | hurt.any(1)[b, helpers]
    competition = np.c_[control, activity.sum(1) / 3, all_fights, all_fights * pick(priority)[:, None]]
    forms.update(
        competition=competition,
        same=np.c_[competition, shared, shared * pick(priority)[:, None]],
        elsewhere=np.c_[competition, rivals, rivals * pick(priority)[:, None]],
        placebo=np.c_[competition, alt, alt * pick(priority)[:, None]],
    )

    any_in = costs[a, :, i].min(1)
    any_out = costs[a, i, :].min(1)
    lab = dict(
        injury=any_in <= 192,
        next=first[a, i],
        deal=any_out <= 192,
        focused=costs[a, rival, i] <= 192,
        other=costs[a, rival, i] > 192,
        loses=(any_in <= 192) & (any_in < any_out),
        late=(any_in >= 32) & (any_in <= 192),
    )
    lab["other"] &= lab["injury"]
    lone = pick(count) == 1
    lost = pick(cover[b, 1, v[:, None], j]) & lone
    retained = lone & ~lost
    prior = cover[a, 0, v, rival]
    mask = dict(
        adjacent=adjacent,
        lost=lost,
        retained=retained,
        none=pick(count) == 0,
        many=pick(count) > 1,
        still=lost & prior,
        new=lost & ~prior,
        absent=lost & (pick(alive) == 0),
        threatening=cover[a, 2, rival, i],
        opener=rival == k,
        active=shots[a, i] | hurt[a, :, i].any(1),
        close=adjacent > np.exp(-0.5),
        visible=pick(open_in),
        not_opener=rival != k,
        wrong=fake[:, 1] > 0,
    )
    mask.update(
        live=shared[:, 2] > 0,
        live_other=rivals[:, 2] > 0,
        exposed=all_fights[:, 3] > 0,
        combat=activity.any(1),
        any_else=(rivals[:, 2] > 0) | (rivals[:, 3] > 0),
        threatened=facing.any((1, 2)),
    )
    lab.update(
        next_ally=first[b, helpers].any(1),
        next_enemy=first[b, j].any(1),
        opener_hit=costs[a, k, i] <= 192,
        deal_only=(any_out <= 192) & (any_in > 192),
        injured_only=(any_in <= 192) & (any_out > 192),
    )
    assert valid.all()
    assert (lost | retained | (pick(count) != 1)).all()
    lab["fatal"] = fatal[a, i]
    mask["isolated"] = ~mask["exposed"]
    race = entrants(x, angle, clear, z, shots, hurt, first, fatal, a, i)
    return a, forms, lab, mask, race


def forecast(d, r, a, forms, y):
    """Train excluding test event, both test teams and test map."""
    n = len(load_forecasts()[0])
    p = {name: np.full(len(y), np.nan) for name in forms}
    for tr, te in partners(d, r, n, "both", True):
        f = tr[a]
        g = te[a]
        for name, x in forms.items():
            clf = LogisticRegression(C=0.25, solver="newton-cholesky", max_iter=50)
            clf.fit(x[f], y[f])
            assert clf.n_iter_.max() < 50 and np.isnan(p[name][g]).all()
            p[name][g] = clf.predict_proba(x[g])[:, 1]
    assert all(np.isfinite(x).all() for x in p.values())
    return p


def scores(d, r, a, lab, mask, target, p):
    ref = dict(
        wrong2="control",
        wrong3="control",
        surviving="control",
        adjacent="state",
        competition="control",
        same="competition",
        elsewhere="competition",
        placebo="competition",
        state="state",
        control="state",
        donor="state",
        lost="control",
        wrong="control",
        rotated="control",
        past="control",
        current="control",
        post="current",
    )
    y = lab[target]
    series = d.series.to_numpy()[r]
    for scope, use in dict(
        all=a >= 0,
        lost=mask["lost"],
        opener=mask["opener"],
        other=mask["not_opener"],
        close=mask["close"],
        hidden=~mask["visible"],
        quiet=~mask["active"],
    ).items():
        compare = bootstrap(series[a[use]])
        for name, pred in p.items():
            if scope != "all" and name not in ["control", "lost", "competition", "same"]:
                continue
            q = pred[use]
            z = y[use]
            old = p[ref[name]][use]
            loss = (z - q) ** 2
            yield dict(
                task=target,
                scope=scope,
                model=name,
                ref=ref[name],
                n=len(z),
                events=z.sum(),
                mean=q.mean(),
                rate=z.mean(),
                brier=loss.mean(),
                **compare((z - old) ** 2 - loss),
            )
    compare = bootstrap(series)
    # One call per round among four surviving teammates.
    row = np.arange(len(r)) * 4
    top = {k: row + x.reshape(-1, 4).argmax(1) for k, x in p.items()}
    top["closest"] = row + mask["adjacent"].reshape(-1, 4).argmax(1)
    for name, idx in top.items():
        base = top[ref.get(name, "control")]
        yield dict(
            task=target + "_pick",
            scope="all",
            model=name,
            ref=ref.get(name, "control"),
            n=len(r),
            events=y[idx].sum(),
            rate=y[idx].mean(),
            changed=(base != idx).sum(),
            **compare(y[idx].astype(int) - y[base]),
        )
    for k in ["donor", "wrong", "past", "rotated", "state", "surviving", "adjacent", "placebo"]:
        test = "control" if k in ("donor", "state", "adjacent") else ("same" if k == "placebo" else "lost")
        compare = bootstrap(series[a])
        yield dict(
            task=target + "_check",
            scope="all",
            model=test,
            ref=k,
            n=len(y),
            events=y.sum(),
            **compare((y - p[k]) ** 2 - (y - p[test]) ** 2),
        )


def categorical(d, r, slot, x, y):
    """Joint direct fit over the nine survivor slots and no qualifying kill.
    Equal raw-feature shrinkage to binary fits (C=.25); reference logit zero.
    """
    from scipy.optimize import minimize

    n = len(load_forecasts()[0])
    out = np.full(len(slot), np.nan)
    for tr, te in partners(d, r, n, "both", True):
        train = x[tr[slot]].astype(float)
        z = y[tr[slot]].astype(float)

        def loss(w, train=train, z=z):
            linear = train @ w[:-1] + w[-1]
            odds = np.exp(linear.reshape(-1, 9))
            norm = 1 + odds.sum(1)
            delta = (odds / norm[:, None]).ravel() - z
            value = np.log(norm).sum() - linear @ z + 2 * (w[:-1] @ w[:-1])
            return value, np.r_[train.T @ delta + 4 * w[:-1], delta.sum()]

        fit = minimize(
            loss, np.zeros(x.shape[1] + 1), method="L-BFGS-B", jac=True, options=dict(ftol=1e-8, maxiter=180, maxcor=20)
        )
        assert fit.success, fit.message
        test = te[slot]
        odds = np.exp((x[test] @ fit.x[:-1] + fit.x[-1]).reshape(-1, 9))
        out[test] = (odds / (1 + odds.sum(1, keepdims=True))).ravel()
    assert np.isfinite(out).all()
    return out.reshape(-1, 9)


def entrants(x, angle, clear, z, shots, hurt, first, fatal, source, slot):
    """Symmetric controls for each of nine survivors. Include opening roles
    and own exposure, leave other participants' direct fights out.
    """
    u = x[:, 2]
    a, i = np.where(u[..., 5] > 0)
    n = len(u)
    assert len(a) == 9 * n
    lookup = np.full((n, 10), -1)
    lookup[a, i] = np.arange(len(i))
    index = lookup[source, slot]
    assert (index >= 0).all()
    k, v = z["killer"][a], z["victim"][a]
    enemy = ((i[:, None] // 5) != (np.arange(10) // 5)) & (u[a, :, 5] > 0)
    before = x[a, 1, v, :3]
    near = np.exp(-np.linalg.norm(u[a, i, :3] - before, axis=1) / 800)
    gap = np.exp(-np.linalg.norm(u[a, :, :3] - u[a, i, None, :3], axis=2) / 800)
    face = np.exp(-angle[a, 2, :, i] / 20)
    aligned = np.exp(-angle[a, 2, i, :] / 20)
    line = clear[a, 2, :, i]
    back = clear[a, 2, i, :]
    priority = gap * (0.25 + face) * (0.25 + line)
    rival = (priority * enemy).argmax(1)
    speed = np.linalg.norm(u[a, i, :3] - x[a, 0, i, :3], axis=1).clip(0, 125) / 125
    base = np.c_[
        i < 5,
        i == k,
        i // 5 == v // 5,
        z["clock"][a] / 115,
        u[a, i, 13],
        u[a, i, 5] / 100,
        u[a, i, 6] / 100,
        u[a, i, 7] / 5000,
        u[a, i, 8] > 0,
        u[a, i, 9],
        u[a, i, 14] > 0,
        speed,
        shots[a, i],
        hurt[a, :, i].any(1),
        hurt[a, i, :].any(1),
        near,
        near**2,
        shots[a, rival],
        rival == k,
        hurt[a, rival, i],
        hurt[a, i, rival],
        u[a, rival, 5] / 100,
        u[a, rival, 14] > 0,
        (enemy * priority).sum(1),
        (enemy * line).sum(1),
        (enemy * back).sum(1),
    ]
    for f in (gap, face, aligned, priority, line, back, face * line, aligned * back):
        base = np.c_[base, (f * enemy).max(1), f[np.arange(len(a)), rival]]
    return a, base, index, first[a, i], fatal[a, i]


def compete(d, r, a, lab, bank, race, mask):
    """No post-hoc fitting. Treat each eventual 3s risk as a constant
    independent hazard, then assign the first event by hazard share.
    Comparisons use the same entrant features, same evaluation players.
    """
    slot, x, index, immediate, eventual = race
    direct = forecast(d, r, slot, {"entrant": x}, immediate)["entrant"]
    later = forecast(d, r, slot, {"entrant": x}, eventual)["entrant"]
    rate = -np.log1p(-later).reshape(-1, 9)
    total = rate.sum(1, keepdims=True)
    hazard = (rate / total) * (-np.expm1(-total))
    assert (hazard.sum(1) <= 1).all()
    assert np.array_equal(immediate[index], lab["next"])
    series = d.series.to_numpy()[r]
    labels = lab["next"]
    unscaled = direct.reshape(-1, 9)
    normalized = unscaled / unscaled.sum(1, keepdims=True).clip(min=1)
    joint = categorical(d, r, slot, x, immediate)
    reweighted = unscaled / unscaled.sum(1, keepdims=True) * hazard.sum(1, keepdims=True)
    scores0 = dict(
        categorical=joint.ravel()[index],
        normalized=normalized.ravel()[index],
        reweighted=reweighted.ravel()[index],
        direct=direct[index],
        hazard=hazard.ravel()[index],
        competition=bank["next"]["competition"],
        control=bank["next"]["control"],
    )
    top = np.arange(len(r)) * 4
    for name, p in scores0.items():
        for ref in (
            ["direct", "competition", "categorical", "normalized", "reweighted"] if name == "hazard" else ["direct"]
        ):
            q = scores0[ref]
            for scope, m in dict(
                all=a >= 0, lost=mask["lost"], exposed=mask["exposed"], isolated=~mask["exposed"]
            ).items():
                compare = bootstrap(series[a[m]])
                loss = (p[m] - labels[m]) ** 2
                yield dict(
                    task="race",
                    model=name,
                    scope=scope,
                    ref=ref,
                    n=m.sum(),
                    events=labels[m].sum(),
                    rate=labels[m].mean(),
                    mean=p[m].mean(),
                    brier=loss.mean(),
                    **compare((q[m] - labels[m]) ** 2 - loss),
                )
            best = top + p.reshape(-1, 4).argmax(1)
            old = top + q.reshape(-1, 4).argmax(1)
            yield dict(
                task="race_pick",
                model=name,
                scope="all",
                ref=ref,
                n=len(r),
                events=labels[best].sum(),
                rate=labels[best].mean(),
                changed=(best != old).sum(),
                **bootstrap(series)(labels[best].astype(int) - labels[old]),
            )

    # Sum classwise squared error including a no-qualifying-death category.
    truth = immediate.reshape(-1, 9)

    def loss9(p):
        return ((p - truth) ** 2).sum(1) + (truth.sum(1) - p.sum(1)) ** 2

    all_models = dict(normalized=normalized, categorical=joint, race=hazard, reweighted=reweighted)
    n = len(load_forecasts()[0])
    for scope, ix in dict(all=r >= 0, core=r < n, extra=r >= n).items():
        comp = bootstrap(series[ix])
        for name, p in all_models.items():
            assert (p.sum(1) <= 1 + 1e-8).all()
            ref = "categorical" if name != "categorical" else "normalized"
            yield dict(
                task="panel",
                model=name,
                scope=scope,
                ref=ref,
                n=ix.sum(),
                events=truth[ix].sum(),
                rate=truth[ix].sum(1).mean(),
                mean=p[ix].sum(1).mean(),
                brier=loss9(p)[ix].mean(),
                clipped=(unscaled[ix].sum(1) > 1).sum(),
                **comp((loss9(all_models[ref]) - loss9(p))[ix]),
            )


def diagnostics(d, r, a, lab, mask, bank):
    series = d.series.to_numpy()[r[a]]
    subsets = dict(
        all=a >= 0,
        opener=mask["opener"],
        other=~mask["opener"],
        near=mask["close"],
        far=~mask["close"],
        visible=mask["visible"],
        quiet_hidden=~mask["visible"] & ~mask["active"],
    )
    names = [
        "lost",
        "retained",
        "none",
        "many",
        "still",
        "new",
        "absent",
        "threatening",
        "active",
        "visible",
        "close",
        "live",
        "live_other",
        "exposed",
        "combat",
        "any_else",
    ]
    for label in names:
        groups = subsets if label in ("lost", "retained", "none", "live", "any_else") else {"all": a >= 0}
        for scope, group in groups.items():
            flag = group & mask[label]
            if not flag.any():
                continue
            compare = bootstrap(series[flag])
            stats = {t: y[flag].sum() for t, y in lab.items()}
            for target, p in bank.items():
                y = lab[target][flag]
                q = p["control"][flag]
                yield dict(
                    task=target + "_gap",
                    scope=scope,
                    model=label,
                    ref="control",
                    n=len(y),
                    events=y.sum(),
                    rate=y.mean(),
                    mean=q.mean(),
                    **stats,
                    **compare(y - q),
                )


def main():
    d = development()[0]
    with np.load(OUT / "exactgrid-local.npz") as f:
        z = dict(f)
    a, forms, lab, mask, race = design(d, z)
    r = z["r"]
    rows = []
    bank = {}
    for target in ("injury", "next", "fatal"):
        p = forecast(d, r, a, forms, lab[target])
        bank[target] = p
        rows.extend(scores(d, r, a, lab, mask, target, p))
        print(target, flush=True)
    rows.extend(diagnostics(d, r, a, lab, mask, bank))
    rows.extend(compete(d, r, a, lab, bank, race, mask))
    table = pd.DataFrame(rows)
    table.round(9).to_csv(OUT / "cascadehelp.csv", index=False)
    print(
        table.query("scope=='all' and task in ['race','panel','fatal']")[
            ["task", "model", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
