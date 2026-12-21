"""Couple the first support exchange and the two original players' survival.

Development only, at the initial preplant impact on the inlethelp cohort.
Use the five held deltahelp roles (no resolution, guard hits helper,
shooter hits helper, helper hits shooter, helper hits guard). Resolve within
128 ticks, through and including the shooter's death tick. Estimate the
joint distribution of this race with four possible two-second death sets
for the shooter and victim. All deaths after impact count, regardless
of cause and order. A victim dead on impact cannot die a second time.
The role can occur before or after another death. This is a statistical
factorization. It cannot establish awareness, intention or causality.

Exclude either team, event and map together. Ground-truth roles, fates
and casualty margins enter regression targets and training-only branch
indicators. Held rows average over every possible branch. Compare the
product of the same marginals to isolate role/fate dependence and the
product of individual death probabilities to isolate joint survival.
Score round winner from the victim's side. Deficit means that side loses
more players after the landmark. Retain short rounds. Repeated injuries
can overlap. Weight series, rounds and their impacts equally except for
the clocks check giving every impact equal mass. Series intervals hold
the cross-fitted predictions fixed.

Split reproduces the single Newton update in estuaryvalue16, with
separate predictors for the original pair and all others. Pair adds
two signed terms for their deaths, joint also adds response roles
and role-by-death interactions. Stakes also varies the price of each
death with relative gear, HP and remaining live players. Fit prefixes
indicate converged refits at the same regularization. Coupled uses
the modeled joint distribution. Independent keeps joint survival but
breaks its dependence on support. Broken uses the product of all
three marginal distributions from that model. Single instead fits
survival without support labels. Personal uses individual deltarisk
forecasts. The multiple comparisons here are exploratory.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from competition16 import degrees
from deltagrid16 import read
from exactbridge16 import partners
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights
from reefhelp16 import flash
from tidehelp16 import fit_heads, pressure


def cached(z):
    data = {}
    for name in ("deltahelp", "deltavalue-strict", "deltarisk-strict"):
        with np.load(OUT / (name + "-local.npz")) as f:
            for key in ("r", "tick"):
                np.testing.assert_array_equal(f[key], z[key])
            data[name.split("-")[0]] = dict(f)
    dg = data["deltahelp"]
    for key in ("i", "j", "chosen"):
        np.testing.assert_array_equal(dg[key], z[key])
    assert ((z["died"] <= 128) == (dg["death"] <= 128)).all()
    return dg, data["deltarisk"], data["deltavalue"]


def inputs(d, z):
    r = z["r"]
    a, v = z["i"], z["j"]
    u = np.arange(len(r))
    live = z["live"]
    own = z["ours"]
    ok = live[u, v]
    x = z["x"][:, -1]
    hp = x[:, :, 5] / 100
    gear = x[:, :, 7] / 5000
    speed = np.linalg.norm(x[:, :, :3] - z["x"][:, -2, :, :3], axis=-1)
    loc = x[:, :, :3]
    time = (z["tick"] - z["start"]) / 64
    late = np.exp((time.clip(max=115) - 115) / 18)
    near = np.exp(-np.linalg.norm(loc[:, :, None] - loc[:, None], axis=-1) / 800)
    aim = np.exp(-degrees(x) / 17)
    old = np.exp(-degrees(z["x"][:, 1]) / 17)
    visible = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    advance = z["line"][:, :2].mean(1)
    shot = z["emit"][:, 1, :, 0]
    step = z["emit"][:, 1, :, 1]
    risk = (0.1 + 0.9 * aim) * (0.3 + 0.7 * ready[:, :, None]) * (0.4 + 0.6 * near)
    ours = live & own
    other = live & ~own
    helpers = ours & (np.arange(10) != v[:, None])
    guards = z["guard"]

    def team(w):
        return np.c_[(w * ours).sum(1), (w * other).sum(1)]

    roster = team(1)
    site = pressure(d, r, x)
    state = np.c_[
        v < 5,
        time,
        late,
        roster,
        roster == 1,
        roster[:, 0] - roster[:, 1],
        team(hp),
        team(gear),
        team(hp * gear),
        team(ready),
        team(shot),
        team(step),
        site,
        site * (v[:, None] < 5),
        site[:, [0, 2, 6]] * late[:, None],
    ]
    high = []
    for bad, good in [(helpers, guards), (guards, helpers)]:
        pair = bad[:, :, None] & good[:, None, :]
        for val in (near, aim, visible * risk, advance * risk):
            high.extend([(pair * val).max((1, 2)), (pair * val).sum((1, 2))])
    active = np.c_[ok, z["dmg"]]
    for p, o, foes in ((a, v, helpers), (v, a, guards)):
        item = [
            hp[u, p],
            gear[u, p],
            ready[u, p],
            flash(z)[u, p],
            speed[u, p],
            shot[u, p],
            step[u, p],
            z["damage"][:, 1].sum(1)[u, p],
        ]
        for val in (near, aim, risk * visible, risk * advance):
            item.extend([(val[u, p, :] * foes).max(1), (val[u, :, p] * foes).max(1), (val[u, :, p] * foes).sum(1)])
        active = np.c_[active, np.column_stack(item) * live[u, p, None]]
        contact = [val[u, p, o] for val in (aim, near, old, visible, advance, risk * visible, risk * advance)]
        active = np.c_[active, np.column_stack(contact) * ok[:, None]]
    return np.c_[state, active, np.column_stack(high)].astype(float)


def truth(d, z):
    r = z["r"]
    a, v = z["i"], z["j"]
    u = np.arange(len(r))
    gone = z["died"] <= 128
    alive = z["live"][u, v]
    fate = gone[u, a].astype(int) + 2 * gone[u, v]
    assert (fate[~alive] < 2).all()
    sign = np.where(z["ours"], 1, -1)
    y = np.c_[
        ((gone * sign).sum(1) > 0), (((z["died"] <= 320) * sign).sum(1) > 0), d.win.to_numpy()[r] == (v < 5)
    ].astype(float)
    return alive, fate, y


def product(p):
    pa = p[:, 1] + p[:, 3]
    pv = p[:, 2] + p[:, 3]
    return np.c_[(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv]


def branches(d, z, dg, x, alive, fate, y):
    # Separate direct and conditional survival equations for each
    # current victim status. Share downstream values across statuses.
    r = z["r"]
    n = len(r)
    role = np.eye(5)[dg["cls"]]
    ticket = np.eye(20)[4 * dg["cls"] + fate]
    joint = np.zeros((n, 5, 4))
    pay = np.zeros((n, 5, 4, y.shape[1]))
    direct = np.zeros_like(y)
    free = np.zeros((n, 4))
    empty = np.column_stack((np.ones(n), np.zeros(n)))
    for it, (a, b) in enumerate(partners(d, r, 0, "both", True)):
        direct[b] = fit_heads(x, a, b, y, empty, True)[:, 0, :]
        pay[b] = fit_heads(x, a, b, y, ticket, True).reshape(-1, 5, 4, y.shape[1])
        for status, k in ((False, 2), (True, 4)):
            tr = a & (alive == status)
            te = b & (alive == status)
            if not te.any():
                continue
            # No outcome vector in the conditional categorical head.
            outcome = np.eye(k)[np.minimum(fate, k - 1)]
            none = y[:, :0]
            free[te, :k] = fit_heads(x, tr, te, none, outcome, False)[1]
            joint[te, :, :k] = fit_heads(x, tr, te, none, outcome, False, role)
        if it % 20 == 0:
            print(it, flush=True)
    np.testing.assert_allclose(free.sum(1), 1)
    np.testing.assert_allclose(joint.sum(2), 1)
    return direct, pay, free, joint


def transplant(d, h, z, risk, dv, scenarios, values):
    """Replace only the original pair in the existing 1024-state model.

    Reconstruct the strict two-second personal payoff. Clamp the original
    shooter and victim to each death pattern in turn, leaving other eight
    risks independent and unchanged. Compare the prior, own correlated
    forecasts, and odds transfer preserving all original marginal risks.
    Also compute two-second loss imbalance from those same 1024 states.
    """
    from deltavalue16 import context, payoff
    from inletrole16 import fit, intercept
    from scipy.special import expit

    r = z["r"]
    n = len(r)
    a, v = z["i"], z["j"]
    u = np.arange(n)
    raw, here, geo, vital, terms = context(d, h, z)
    cost = payoff(z)
    loss = z["died"] <= 128
    winner = d.win.to_numpy(float)
    mark = np.zeros(n)
    step = np.zeros((n, 10))
    for aa, bb in partners(d, np.arange(len(d)), 0, "both", True):
        tr, te = aa[r], bb[r]
        mu = raw[aa].mean(0)
        sd = raw[aa].std(0).clip(0.05)
        beta = fit(intercept((raw[aa] - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ beta

        def std(x, tr=tr):
            return ((x - x[tr].mean(0)) / x[tr].std(0).clip(0.06)).clip(-5, 5)

        direct = intercept(np.c_[prior, 0.45 * std(here), 0.55 * std(geo), 0.35 * std(vital), 0.2 * std(terms)])
        real = (cost[tr] * loss[tr, :, None]).sum(1)
        co = fit(np.c_[direct[tr], real], winner[r[tr]], 140, prior[tr])
        mark[te] = prior[te] + direct[te] @ co[:-9]
        step[te] = cost[te] @ co[-9:]
    # Eight independent players x four choices of A/V.
    other = np.where((np.arange(10) != a[:, None]) & (np.arange(10) != v[:, None]))[1].reshape(n, 8)
    bits = (np.arange(256)[:, None] >> np.arange(8)) & 1
    pr = risk["cover"][:, :, 0].astype(float)
    mass = np.ones((n, 1))
    for p in pr[u[:, None], other].T:
        mass = np.c_[mass * (1 - p[:, None]), mass * p[:, None]]
    np.testing.assert_allclose(mass.sum(1), 1)
    score = mark[:, None] + step[u[:, None], other] @ bits.T
    sign = np.where(v < 5, 1, -1)
    balance = np.where(z["ours"][u[:, None], other], 1, -1) @ bits.T
    conditional = np.empty((n, 4, 2))
    for k in range(4):
        da, dvct = k % 2, k // 2
        adjustment = da * step[u, a] + dvct * step[u, v]
        conditional[:, k, 0] = (mass * (balance + dvct - da > 0)).sum(1)
        conditional[:, k, 1] = (mass * expit(sign[:, None] * (score + adjustment[:, None]))).sum(1)

    def attach(name, p):
        out = np.einsum("nka,nk->na", conditional, p)
        values["table_" + name] = np.c_[out[:, 0], np.full(n, np.nan), out[:, 1]]

    initial = scenarios["personal"].sum(1)
    attach("prior", initial)
    old = np.where(sign > 0, dv["personal2_cover"], 1 - dv["personal2_cover"])
    np.testing.assert_allclose(values["table_prior"][:, -1], old, atol=2e-7)

    # Unique table matching prior marginals and the proposed odds ratio.
    def reweight(odds):
        pa = pr[u, a]
        pv = pr[u, v]
        lo = np.maximum(0, pa + pv - 1)
        hi = np.minimum(pa, pv)
        for _ in range(36):
            x = (lo + hi) / 2
            left = x * (1 - pa - pv + x)
            right = odds * (pa - x) * (pv - x)
            lo, hi = np.where(left < right, x, lo), np.where(left < right, hi, x)
        both = (lo + hi) / 2
        tab = np.c_[1 - pa - pv + both, pa - both, pv - both, both]
        np.testing.assert_allclose(product(tab), initial, atol=1e-9)
        assert tab.min() > -1e-8
        return tab

    for name in ("coupled", "standalone", "broken", "phase", "current"):
        p = scenarios[name].sum(1)
        attach(name, p)
        if name not in ("broken",):
            odds = p[:, 0] * p[:, 3] / (p[:, 1] * p[:, 2]).clip(min=1e-14)
            attach("odds_" + name, reweight(odds))
    attach("quarter", reweight(0.25))
    fresh = scenarios["coupled"].sum(1)
    team_a = pr[u, a]
    team_v = pr[u, v]
    for name, sa, sv in [("shooter", fresh[:, 1] + fresh[:, 3], team_v), ("victim", team_a, fresh[:, 2] + fresh[:, 3])]:
        attach(name, np.c_[(1 - sa) * (1 - sv), sa * (1 - sv), (1 - sa) * sv, sa * sv])
    print("table", flush=True)


def split_value(d, h, z, dg, fate, scenarios, values):
    """Replicate the strict one-step focal/away update of estuaryvalue16.

    Hold its raw data, regularization and update point fixed. Fit the
    original players' survival as two extra signed training indicators
    (pair) or add signed role and pair-by-role effects too (joint).
    At inference average all 20 possible scenarios, never substituting a
    realized casualty, censoring label or supporting response.
    """
    from deltavalue16 import context
    from estuaryvalue16 import standard, variants
    from inletrole16 import fit, intercept
    from scipy.special import expit

    with np.load(OUT / "estuaryvalue-strict-local.npz") as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(f[key], z[key])
        saved = f["split"]
    raw, here, geo, vital, _ = context(d, h, z)
    pool, _ = variants(z)
    r = z["r"]
    n = len(r)
    winner = d.win.to_numpy(float)
    sign = np.where(z["j"] < 5, 1.0, -1.0)
    role, f = np.indices((5, 4))
    pair = np.stack([f % 2, f // 2], axis=2)
    support = np.eye(5)[role][:, :, 1:]
    cross = (pair[:, :, :, None] * support[:, :, None, :]).reshape(5, 4, -1)
    costs = np.concatenate([3 * pair, 2 * support, cross], axis=2).astype(float)

    # Add actor-specific costs conditional on the current equipment,
    # remaining health and living teammates of the two combatants.
    take = np.c_[z["i"], z["j"]]
    u = np.arange(n)
    live = z["live"]

    def relative(field, scale):
        val = z["x"][:, -1, :, field] / scale
        count = live.reshape(n, 2, 5).sum(2)
        avg = (val * live).reshape(n, 2, 5).sum(2) / count.clip(min=1)
        return val[u[:, None], take] - avg[u[:, None], take // 5]

    small = live.reshape(n, 2, 5).sum(2)[u[:, None], take // 5] <= 2
    joint_width = costs.shape[-1]
    costs = np.concatenate(
        [np.broadcast_to(costs, (n, *costs.shape))]
        + [pair[None] * effect[:, None, None, :] for effect in (2 * relative(5, 100), 2 * relative(7, 5000), small)],
        axis=-1,
    )
    actual = sign[:, None] * costs[u, dg["cls"], fate]

    out = {}
    for step, (aa, bb) in enumerate(partners(d, np.arange(len(d)), 0, "both", True)):
        a, b = aa[r], bb[r]
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], winner[r[a]], 140, prior[a])
        x = np.c_[base, 0.2 * standard(pool["focal"], a), 0.2 * standard(pool["away"], a)]
        train = np.c_[x[a], actual[a]]
        eta = prior + base @ beta
        p = expit(eta[a])
        grad = train.T @ (winner[r[a]] - p)
        grad[: base.shape[1]] = 0
        fisher = train.T @ (train * (p * (1 - p))[:, None])
        fisher.flat[:: len(grad) + 1] += 140
        fisher[0, 0] -= 140
        width = x.shape[1]
        for name, k in (("split", 0), ("pair", 2), ("joint", joint_width), ("stakes", costs.shape[-1])):
            size = width + k
            change = np.linalg.solve(fisher[:size, :size], grad[:size])

            def save(prefix, delta, b=b, width=width, x=x, k=k, eta=eta, sign=sign):
                mark = sign[b] * (eta[b] + x[b] @ delta[:width])
                if k == 0:
                    out.setdefault(prefix, np.full(n, np.nan))[b] = expit(mark)
                    return
                branch = expit(mark[:, None, None] + costs[b, :, :, :k] @ delta[width:])
                for path, mass in scenarios.items():
                    out.setdefault(prefix + "_" + path, np.full(n, np.nan))[b] = (mass[b] * branch).sum((1, 2))

            save(name, change)
            if name == "pair":
                continue
            # Use the first Hessian as preconditioner and check the effect
            # of fully fitting unequal and large survival coefficients.
            from scipy.optimize import minimize

            xtr = np.ascontiguousarray(train[:, :size])
            origin = np.zeros(size)
            origin[: len(beta)] = beta
            reg = np.full(size, 140.0)
            reg[0] = 0
            pre = np.linalg.inv(np.linalg.cholesky(fisher[:size, :size])).T

            def obj(w, pre=pre, origin=origin, xtr=xtr, reg=reg, a=a, eta=eta):
                dc = pre @ w
                fitted = dc + origin
                logit = eta[a] + xtr @ dc
                target = winner[r[a]]
                value = np.logaddexp(0, logit).sum() - target @ logit + 0.5 * ((fitted * reg) @ fitted)
                grad = xtr.T @ (expit(logit) - target) + reg * fitted
                return value, grad @ pre

            opt = minimize(obj, np.zeros(size), jac=True, method="L-BFGS-B", options=dict(ftol=1e-10, maxiter=50))
            assert opt.success and np.abs(opt.jac).max() < 0.01
            save("fit_" + name, pre @ opt.x)
        if step % 30 == 0:
            print("split", step, flush=True)
    np.testing.assert_allclose(out["split"], np.where(sign > 0, saved, 1 - saved), atol=1e-8, rtol=0)
    for name, v in out.items():
        assert np.isfinite(v).all()
        values[name] = np.c_[np.full((n, 2), np.nan), v]


def report(d, z, dg, alive, fate, y, scenarios, values):
    frame = d.iloc[z["r"]].reset_index(drop=True)
    n = len(frame)
    eye = np.eye(4)[fate]
    truth = np.eye(5)[dg["cls"]][:, :, None] * eye[:, None]
    keep = np.zeros(n, bool)
    keep[first(alive | ~alive, z["r"], z["tick"])] = True
    rows = []
    a, v = z["i"], z["j"]
    u = np.arange(n)
    # A gun trade on A requires V actually killed by A (including on
    # this tick), later gun kill by H, and H survives that kill tick.
    with np.load(OUT / "inlethelp-local.npz") as f:
        for key in ("r", "tick", "i", "j"):
            np.testing.assert_array_equal(f[key], z[key])
        Tv = f["tv"]
    ta = z["died"][u, a]
    killer = z["killer"][u, a]
    trade = (ta <= 128) & (killer >= 0) & dg["helper"][u, killer] & (z["died"][u, killer] > ta) & (ta > Tv)
    # An opposing A gun death of V at this tick follows from the
    # injury only after checking the explicit death event.
    fatal = np.zeros(n, bool)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    subset = log[(log[:, 5] == 1) & (log[:, 4] == 1)]
    killed = set(map(tuple, subset[:, :4]))
    for t in np.flatnonzero(~alive):
        fatal[t] = (z["r"][t], z["tick"][t], a[t], v[t]) in killed
    trade &= fatal | (alive & (z["killer"][u, v] == a))
    for state in (False, True):
        for role in range(5):
            sel = (dg["cls"] == role) & (alive == state)
            rows.append(
                dict(
                    section="counts",
                    scope="live" if state else "fatal",
                    role=role,
                    n=sel.sum(),
                    shooter_dead=(ta[sel] <= 128).sum(),
                    both=(fate[sel] == 3).sum(),
                    trades=trade[sel].sum(),
                    deficit=y[sel, 0].sum(),
                    victory=y[sel, 2].sum(),
                )
            )
    comparisons = [
        ("personal", "coupled"),
        ("standalone", "coupled"),
        ("broken", "coupled"),
        ("current", "coupled"),
        ("wrong", "coupled"),
        ("reverse", "coupled"),
        ("coupled", "phase"),
    ]
    valuepairs = comparisons + [
        ("direct", "coupled"),
        ("independent", "coupled"),
        ("direct", "standalone"),
        ("direct", "personal"),
    ]
    tables = [
        ("table_prior", "table_coupled"),
        ("table_prior", "table_broken"),
        ("table_prior", "table_odds_coupled"),
        ("table_quarter", "table_odds_coupled"),
        ("table_broken", "table_coupled"),
        ("table_standalone", "table_coupled"),
        ("table_current", "table_coupled"),
        ("table_odds_coupled", "table_coupled"),
        ("table_prior", "table_shooter"),
        ("table_prior", "table_victim"),
        ("table_coupled", "table_phase"),
    ]
    losses = {}
    for name, p in scenarios.items():
        pair = p.sum(1)
        loss = dict(
            joint=((p - truth) ** 2).sum((1, 2)),
            pair=((pair - eye) ** 2).sum(1),
            shooter=((pair[:, 1] + pair[:, 3]) - (fate % 2)) ** 2,
            victim=((pair[:, 2] + pair[:, 3]) - (fate // 2)) ** 2,
            both=(pair[:, 3] - eye[:, 3]) ** 2,
        )
        losses[name] = loss
    for name, val in values.items():
        losses.setdefault(name, {}).update(
            {key: (val[:, idx] - y[:, idx]) ** 2 for idx, key in enumerate(("two", "five", "win"))}
        )
    for scope, sel in dict(rounds=u >= 0, clocks=u >= 0, first=keep, live=alive, fatal=~alive).items():
        sub = frame[sel]
        w = np.full(len(sub), 1 / len(sub)) if scope == "clocks" else weights(sub)
        for name in ("coupled", "personal", "broken", "standalone"):
            pair = scenarios[name].sum(1)
            rows.append(
                dict(
                    section="calibration",
                    scope=scope,
                    n=sel.sum(),
                    model=name,
                    both=w @ eye[sel, 3],
                    forecast_both=w @ pair[sel, 3],
                    forecast_neither=w @ pair[sel, 0],
                    neither=w @ eye[sel, 0],
                )
            )
        for task in ("joint", "pair", "shooter", "victim", "both", "two", "five", "win"):
            if scope == "fatal" and task in ("both", "victim"):
                continue
            if task in ("two", "five", "win"):
                tests = valuepairs + (tables if task != "five" else [])
                if task == "win":
                    tests = tests + [
                        ("inc_direct", "table_coupled"),
                        ("inc_direct", "table_broken"),
                        ("inc_direct", "coupled"),
                    ]

                    tests.extend(
                        [
                            ("split", "table_coupled"),
                            ("split", "table_broken"),
                            ("split", "pair_coupled"),
                            ("split", "joint_coupled"),
                            ("pair_coupled", "joint_coupled"),
                            ("pair_personal", "pair_coupled"),
                            ("joint_current", "joint_coupled"),
                            ("joint_wrong", "joint_coupled"),
                            ("joint_standalone", "joint_coupled"),
                            ("joint_independent", "joint_coupled"),
                            ("joint_broken", "joint_coupled"),
                            ("joint_coupled", "joint_phase"),
                        ]
                    )

                    tests.extend(
                        [
                            ("split", "fit_split"),
                            ("split", "fit_joint_coupled"),
                            ("split", "joint_broken"),
                            ("fit_split", "fit_joint_coupled"),
                            ("fit_split", "fit_joint_broken"),
                            ("fit_split", "fit_stakes_coupled"),
                            ("fit_joint_coupled", "fit_stakes_coupled"),
                            ("fit_joint_broken", "fit_joint_coupled"),
                            ("fit_joint_independent", "fit_joint_coupled"),
                            ("fit_joint_current", "fit_joint_coupled"),
                            ("fit_joint_wrong", "fit_joint_coupled"),
                            ("joint_coupled", "fit_joint_coupled"),
                            ("stakes_coupled", "fit_stakes_coupled"),
                        ]
                    )
                    tests.extend(
                        [
                            ("split", "fit_joint_broken"),
                            ("inc_direct", "fit_joint_broken"),
                            ("fit_joint_personal", "fit_joint_broken"),
                            ("fit_joint_single", "fit_joint_broken"),
                            ("fit_joint_broken_current", "fit_joint_broken"),
                            ("fit_joint_broken_wrong", "fit_joint_broken"),
                            ("fit_joint_broken_reverse", "fit_joint_broken"),
                        ]
                    )
            else:
                tests = comparisons + [("independent", "coupled")] if task == "joint" else comparisons
            for ref, name in tests:
                if scope != "rounds" and ref not in (
                    "direct",
                    "table_prior",
                    "inc_direct",
                    "personal",
                    "standalone",
                    "broken",
                    "split",
                    "pair_coupled",
                    "fit_split",
                ):
                    continue
                if task in ("shooter", "victim") and ref == "broken":
                    continue
                old, new = losses[ref][task][sel], losses[name][task][sel]
                assert np.isfinite(new + old).all()
                gain = old - new
                rows.append(
                    dict(
                        section="score",
                        scope=scope,
                        n=sel.sum(),
                        task=task,
                        ref=ref,
                        model=name,
                        base=w @ old,
                        brier=w @ new,
                        gain=w @ gain,
                        **compare(sub, gain, w),
                    )
                )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "estuaryhelp.csv", index=False, float_format="%.9f")
    print(
        table.loc[
            (table.scope == "rounds")
            & table.ref.isin(
                [
                    "split",
                    "fit_split",
                    "fit_joint_coupled",
                    "fit_joint_broken",
                    "fit_joint_independent",
                    "fit_joint_current",
                ]
            ),
            ["task", "ref", "model", "base", "brier", "gain", "series_low", "series_high"],
        ]
        .round(7)
        .to_string(index=False)
    )


def models(z, dg, risk, dv, direct, pay, free, conditional):
    a, v = z["i"], z["j"]
    u = np.arange(len(a))
    primary = dg["full"][:, :, None]
    scenarios = {
        name: dg[key][:, :, None] * conditional
        for name, key in [
            ("coupled", "full"),
            ("current", "base"),
            ("reverse", "reverse"),
            ("wrong", "wrong"),
            ("phase", "phase"),
        ]
    }
    marg = scenarios["coupled"].sum(1)
    scenarios["independent"] = primary * marg[:, None]
    scenarios["broken"] = primary * product(marg)[:, None]
    for key in ("current", "wrong", "reverse"):
        scenarios["broken_" + key] = (
            dg[{"current": "base"}.get(key, key)][:, :, None] * product(scenarios[key].sum(1))[:, None]
        )
    scenarios["standalone"] = primary * free[:, None]
    scenarios["single"] = primary * product(free)[:, None]
    personal = risk["cover"][:, :, 0].astype(float)
    assert np.max(personal[~z["live"]]) < 1e-5
    pa, pv = personal[u, a], personal[u, v]
    scenarios["personal"] = primary * np.c_[(1 - pa) * (1 - pv), pa * (1 - pv), (1 - pa) * pv, pa * pv][:, None]
    values = dict(direct=direct)
    for name, p in scenarios.items():
        np.testing.assert_allclose(p.sum((1, 2)), 1, atol=1e-6)
        values[name] = (pay * p[:, :, :, None]).sum((1, 2))
    for name in ("direct", "personal2_cover", "personal5_cover"):
        values["inc_" + name] = np.column_stack([np.full((len(v), 2), np.nan), np.where(v < 5, dv[name], 1 - dv[name])])
    return scenarios, values


def main():
    d, h = development()[:2]
    z = read()
    dg, risk, dv = cached(z)
    alive, fate, y = truth(d, z)
    print("fates", np.bincount(fate), alive.sum(), flush=True)
    x = inputs(d, z)
    direct, pay, free, conditional = branches(d, z, dg, x, alive, fate, y)
    scenarios, values = models(z, dg, risk, dv, direct, pay, free, conditional)
    transplant(d, h, z, risk, dv, scenarios, values)
    split_value(d, h, z, dg, fate, scenarios, values)
    np.savez_compressed(
        OUT / "estuaryhelp-local.npz",
        r=z["r"],
        tick=z["tick"],
        fate=fate,
        y=y,
        **{"p_" + k: p for k, p in scenarios.items()},
        **values,
    )
    report(d, z, dg, alive, fate, y, scenarios, values)


if __name__ == "__main__":
    main()
