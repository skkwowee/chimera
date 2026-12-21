"""Development only. Past-round diagnostics for Rowanblend Online.

All preplant clocks in 83 demos. Earlier rounds in the current demo
only. Reconstruct each round's entering score in anonymous club order.
Use no final length, future survival or current outcome at prediction.
Score_narrow, Lineup_gate and Online are retrospective candidates.
The data support exploratory comparisons, not independent testing.

Credit is Rowanblend before earlier-round adjustment. Online adds
0.10 times the cumulative excess survival of low-equipment players
(T minus CT), divided by 20 plus summed Bernoulli variance. Each
previous live actor at equipment value below 3000 contributes Wake
five-second death probability minus realized death. Club follows
the same five players through side swaps by reversing older signs.
Freeze uses only rounds 1-12, Reset keeps just the current half or
three-round overtime side period. Team thresholds the mean among
living teammates instead of each player. Lineup_gate doubles Team
if the current first observed total live equipment difference is
below 5000 in absolute value. Three first pauses are later than 10s.
Confidence multiplies Lineup_gate by 1.5. Score_narrow reverts to
Credit when either side enters on match point. Retain_narrow instead
uses Online there. Score_taper scales Confidence by distance from
match point divided by three, capped at one. All probability shifts
start from Credit and use Rowan's feasible bounds. The stream audit
checks the two basic offsets against one-round-at-a-time updates.

An independent calibration uses a linear risk model for past exposure
trained by series cross-fitting within each outer fold. It sums signed
weak-side death residuals and uses 0.9 times expected deaths in place
of variance. Its second stage estimates a first-clock win price jointly
with current economics, roster and score using one row per round.
Fit12 restricts only that price fit to rounds 1-12. Short restricts both
stages and Trained does the same with the team threshold. Apply uses the
learned multipliers for balanced and other starts clipped to [0,2] on
the Wake team offset. Historical held outcomes enter online state only.
No held forecasts calibrate any learned coefficient.

Clock weights pauses equally. Review balances series, rounds and pauses.
At_risk uses one first pause per round and equal weight per round number
in 13-24. Standardized restores the initial distribution of absolute
halftime margin (0-2, 4, 6+) among demos still observed at each number.
Only rounds with all nonempty initial strata retained are compared.
Front is 13-18, back 19-24. This scoring sensitivity cannot identify
what would have happened in games already over. First scopes use
exactly 10 seconds. R1-12 and R1-14 include every demo before attrition.
Positive gain reduces T-win Brier. ECE uses ten bins, slope is linear.
Intervals resample series at fixed weights and forecasts, omitting
refitting and selection among over 150 adjustments. Panels overlap.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from history16 import OUT
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from tarnearly16 import compare
from zephyrflow16 import calibrate


def setup(z, ix):
    f = z["frame"].iloc[ix].reset_index(drop=True)
    ids = z["ids"][ix]
    rd = f["round"].to_numpy()
    r = z["r"][ix]
    live = z["live"][ix]
    clock = f.seconds.to_numpy()
    y = f.win.to_numpy()
    group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    _, first, inv = np.unique(group, return_index=True, return_inverse=True)
    a = f.iloc[first].reset_index(drop=True)
    rev = ids[first, 0] // 5
    assert (rev[inv] == ids[:, 0] // 5).all()
    assert np.all(clock[first][inv] <= clock)
    code = a.groupby(["series", "demo"]).ngroup().to_numpy()
    demo = code[:, None] == code
    rr = rd[first]
    past = demo & (rr[:, None] > rr)
    np.testing.assert_array_equal(past.sum(1), rr - 1)
    orientation = np.where(rev[:, None] == rev, 1.0, -1.0)
    assert (rev[rr <= 12] == 0).all() and (rev[(rr > 12) & (rr <= 24)] == 1).all()
    lead = past * orientation @ (2.0 * y[first] - 1.0)
    wins = (rr - 1 + lead) / 2
    other = (rr - 1 - lead) / 2
    score = np.maximum(wins, other)
    critical = (score == 12) & (rr <= 24)
    # At round 25 regulation ends tied. Later OT blocks alternate in threes.
    critical |= (rr >= 25) & (score == 15 + 3 * ((rr - 25) // 6))
    gear = z["x"][ix, :, 7]
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)
    hp = z["x"][ix, :, 5]

    def diff(v):
        return np.sum(v * live * sign, 1)

    leadall = lead[inv]
    starting = diff(gear)[first] / 25000
    return dict(
        r=r,
        live=live,
        gear=gear,
        hp=hp,
        frame=f,
        rd=rd,
        first=first,
        idx=inv,
        code=code,
        past=past,
        orient=orientation,
        lead=leadall,
        critical=critical[inv],
        dead=z["dead"][ix],
        clock=clock,
        y=y,
        sign=sign,
        starting=starting,
        current=diff(gear) / 25000,
        net=diff(hp) / 500,
        count=diff(live) / 5,
    )


def rolls(g, s):
    risk = load(f"wakesite-{s}-readout", g["r"], "fate")[0][:, :, 0].astype(float)
    inv = g["idx"]
    first = g["first"]

    def total(v):
        return np.bincount(inv, v)

    p = g["past"]
    orient = g["orient"]
    rr = g["rd"][first]
    v = g["live"]
    gear = g["gear"]
    dead = g["dead"]
    sign = g["sign"]
    weak = (gear < 3000) & v

    def pair(mask):
        return np.column_stack([total(((risk - dead) * mask) @ sign), total((risk * (1 - risk) * mask).sum(1))])

    residual = pair(weak)
    alt = pair(~weak & v)
    alive = v.reshape(len(v), 2, 5)
    avg = (gear * v).reshape(len(v), 2, 5).sum(2) / alive.sum(2).clip(1)
    team = pair(np.repeat(avg < 3000, 5, 1) & v)
    scale = weak.sum(1)
    count = total(scale)
    elapsed = total(np.ones(len(v)))
    out = {}
    same = orient == 1
    segment = (rr - 1) // 12 + np.maximum(0, (rr - 25) // 3)
    phase = segment[:, None] == segment
    prefix = rr <= 12

    def price(name, mask, acc=residual, mult=1):
        a = np.asarray(p & mask, float)
        value = (a * mult) @ acc[:, 0]
        den = 20 + a @ acc[:, 1]
        out[name] = 0.10 * value / den

    for name, mask in dict(
        raw=True,
        freeze=prefix,
        opening=rr <= 6,
        skip=rr[:, None] - rr > 1,
        reset=phase,
        same=same,
        opposite=~same,
        within=~prefix,
        previous=(rr[:, None] - rr <= 6),
        new=(rr > 12) & (rr <= 24),
        reg=rr <= 24,
        only_ot=rr > 24,
        nonpistol=~np.isin(rr, [1, 13]),
        homogeneous=abs(g["starting"]) < 0.2,
        uneven=abs(g["starting"]) >= 0.2,
        pistol=np.isin(rr, [1, 13]),
    ).items():
        price(name, mask)
    price("club", True, mult=orient)
    price("other_club", ~same, mult=orient)
    price("freeze_club", prefix, mult=orient)
    price("team", True, team)
    price("strong", True, alt)
    price("all", True, residual + alt)
    price("equalround", True, residual * (14 / elapsed[:, None]))
    price("balanced", True, residual * (32 / count[:, None].clip(16)))
    price("capped", True, np.c_[residual[:, 0].clip(-1, 1), residual[:, 1]])
    for name, tag in dict(mapwin=1, clubwin=orient).items():
        out[name] = 0.10 * ((p * tag) @ (g["y"][first] - 0.5)) / (6 + p.sum(1) * 0.25)
    for name, w in dict(buy=g["starting"], weak=total(weak @ sign) / 64, delay=elapsed / 14 - 1).items():
        out["context_" + name] = 0.1 * (p @ w) / (20 + p @ residual[:, 1])
    out["oppose"] = -out["raw"]
    out["higher"] = 1.5 * out["raw"]
    out["double"] = 2 * out["raw"]
    out["half"] = 0.5 * out["raw"]
    out["cross"] = out["raw"] + 0.5 * out["freeze"] * (rr > 12)
    out["phase"] = out["raw"] * np.where(rr <= 12, 1.5, 0.75)
    assert all(np.isfinite(v).all() for v in out.values())
    return {k: v[inv] for k, v in out.items()}


def sample(g):
    rd = g["rd"]
    sec = g["clock"]
    return dict(
        all=rd >= 1,
        r1_12=rd <= 12,
        r1_6=rd <= 6,
        r7_12=(rd > 6) & (rd <= 12),
        r13_14=(rd >= 13) & (rd <= 14),
        r1_14=rd <= 14,
        r13=rd == 13,
        r13_24=(rd >= 13) & (rd <= 24),
        r15_24=(rd >= 15) & (rd <= 24),
        r15_18=(rd >= 15) & (rd <= 18),
        r19_24=(rd >= 19) & (rd <= 24),
        ot=rd > 24,
        reg=rd <= 24,
        point=g["critical"],
        ordinary=(~g["critical"]) & (rd <= 24),
        first=sec == 10,
        first12=(sec == 10) & (rd <= 12),
        first14=(sec == 10) & (rd <= 14),
        level=abs(g["lead"]) <= 2,
        ahead=g["lead"] >= 3,
        behind=g["lead"] <= -3,
        balanced=abs(g["starting"][g["idx"]]) < 0.1,
        other_map=~g["frame"]["map"].isin(["ancient", "mirage"]).to_numpy(),
    )


def design(z, team=False, chop=False):
    g = setup(z, np.ones(len(z["r"]), bool))
    first = g["first"]
    ix = g["idx"]
    n = len(first)
    f = g["frame"]
    demos = g["code"]
    s = f.series.to_numpy()[first]
    r = g["rd"][first]
    # Features at the prior pauses. Sum predicted risk on weak live actors.
    avg = (g["gear"] * g["live"]).reshape(-1, 2, 5).sum(2) / g["live"].reshape(-1, 2, 5).sum(2).clip(1)
    eligible = np.repeat(avg < 3000, 5, 1) if team else g["gear"] < 3000
    a, i = np.where(g["live"] & eligible)
    side = i // 5

    def halves(v):
        return (v * g["live"]).reshape(len(ix), 2, 5).sum(2)

    xyz = z["x"][a, i, :3]
    other = np.arange(10) // 5 != side[:, None]
    gap = np.linalg.norm(z["x"][a, :, :3] - xyz[:, None], axis=2)
    near = np.exp(-np.where(other & g["live"][a], gap, 1e6).min(1) / 650)
    elapsed = g["clock"][a] / 100
    health = g["hp"][a, i] / 100
    value = g["gear"][a, i] / 3000
    group = halves(g["gear"]) / 25000
    strength = halves(g["hp"]) / 500
    size = halves(g["live"]) / 5
    risk = z["geom"][a, i]
    pos = z["x"][a, i, 9]
    own = group[a, side]
    enemy = group[a, 1 - side]
    current = g["rd"][a]
    now = np.c_[
        np.ones_like(a),
        elapsed,
        elapsed**2,
        health,
        value,
        near,
        near**2,
        risk,
        risk**2,
        pos,
        own,
        enemy,
        size[a, side],
        size[a, 1 - side],
        strength[a, side],
        strength[a, 1 - side],
        own * near,
        enemy * near,
        near * health,
        risk * enemy,
        risk * health,
        np.isin(current, [1, 13]),
    ]
    x = np.c_[now, side[:, None] * now].astype(float)
    y = g["dead"][a, i]
    assert np.isfinite(x).all()
    # Group sufficient statistics by demo so held rows can never train either stage.
    series = pd.factorize(s)[0]
    nd = demos.max() + 1
    st = []
    for d in range(nd):
        mask = demos[ix[a]] == d
        if chop:
            mask &= current <= 12
        t = x[mask]
        st.append(np.c_[t.T @ t, t.T @ y[mask]])
    cov = np.stack(st)
    signed = np.zeros((n, 2, x.shape[1] + 1))
    np.add.at(signed, (ix[a], side), np.c_[x, y])
    phase = g["rd"][first]
    econ = np.c_[
        np.ones(n),
        g["starting"],
        group[first],
        group[first] ** 2,
        g["lead"][first] / 10,
        phase / 24,
        phase > 12,
        np.isin(phase, [1, 13]),
        g["critical"][first],
        size[first],
        strength[first],
        g["starting"] ** 3,
    ]
    past = g["past"].astype(float)
    # Avoid a full square matrix product inside the outer loops.
    ii, jj = np.where(past)
    same = g["orient"][ii, jj]
    use_12 = r[jj] <= 12

    def cumulative(v, weights=1.0):
        return np.bincount(ii, v[jj] * weights, minlength=n)

    def direct(spec, active, label):
        u = spec[active]
        ridge = np.eye(u.shape[1]) * 0.4
        ridge[0, 0] = 0
        return np.linalg.solve(u.T @ u + ridge, u.T @ label[active])

    demos_first = np.unique(demos, return_index=True)[1]
    raw = {}
    for split, (train, test) in z["flags"].items():
        bank = {}

        def put(key, flag, values, bank=bank):
            if key not in bank:
                bank[key] = np.full(n, np.nan)
            bank[key][flag] = values[flag]

        for tr0, te0 in zip(train, test, strict=True):
            if not te0.any():
                continue
            tr = tr0[first]
            te = te0[first]
            assert np.array_equal(tr[ix], tr0) and np.array_equal(te[ix], te0)
            assert not np.intersect1d(series[tr], series[te]).size
            fitted = np.zeros((n, 2))
            for inner in range(-1, 4):
                keep = tr if inner == -1 else tr & (series % 4 != inner)
                dest = te if inner == -1 else tr & (series % 4 == inner)
                if not dest.any():
                    continue
                assert keep.any() and (keep[demos_first][demos] == keep).all()
                ab = cov[keep[demos_first]].sum(0)
                theta = np.linalg.solve(ab[:, :-1] + 3 * np.eye(x.shape[1]), ab[:, -1])
                fitted[dest] = np.maximum(signed[dest, :, :-1] @ theta, 0)
            losses = signed[:, :, -1]
            residual = fitted - losses
            excess = residual[:, 0] - residual[:, 1]

            def tendency(mult, excess=excess, fitted=fitted):
                return 0.1 * cumulative(excess, mult) / (20 + 0.9 * cumulative(fitted.sum(1), abs(mult)))

            role = tendency(1.0)
            club = tendency(same)
            pre = tendency(use_12.astype(float))
            reset = tendency((same > 0).astype(float))
            put("internal", te, role)
            # Round-limited training slopes against initial context. No held estimates supplied to the fit.
            target = g["y"][first]
            balance = abs(g["starting"]) < 0.2
            for key, new in dict(effect=role, clubs=club, early=pre, again=reset).items():
                obs = np.c_[econ, 20 * new]
                beta = direct(obs, tr, target)[-1]
                put(key, te, new * beta * 20)
                if key == "effect":
                    put("slope", te, np.full(n, beta * 20))
                    put("damped", te, role * np.clip(beta * 20, 0, 3))
                    put("fit12", te, new * direct(obs, tr & (r <= 12), target)[-1] * 20)
                    put("fit14", te, new * direct(obs, tr & (r <= 14), target)[-1] * 20)
                    put("early_slope", te, np.full(n, direct(obs, tr & (r <= 12), target)[-1] * 20))
                    put("after", te, new * direct(obs, tr & (r > 12), target)[-1] * 20)
            period = r <= 12
            design0 = np.c_[econ, balance]
            for key, source in dict(tune=role, wide=club).items():
                layer = np.c_[source * balance, source * (~balance)] * 20
                stage = np.c_[design0, layer]
                b = direct(stage, tr & period, target)[-2:]
                put(key, te, layer @ b)
                if key == "tune":
                    put("late_tune", te, layer @ direct(stage, tr, target)[-2:])
                    put("multiplier", te, 20 * np.where(balance, *b))
                    put("honest", te, source * np.clip(20 * np.where(balance, *b), 0, 2))
                    put("prior", te, source * (1 + balance))
            state = np.c_[econ, 20 * role, 20 * club]
            put("joint", te, state[:, -2:] @ direct(state, tr, target)[-2:])
        choose = test.any(0)
        raw[split] = {k: v[ix][choose] for k, v in bank.items()}
        assert all(np.isfinite(v).all() for v in raw[split].values())
    return raw


def mechanisms(g, s):
    idx = g["idx"]
    first = g["first"]
    p = g["past"].astype(float)
    axis = g["orient"]
    rd = g["rd"][first]
    y = g["y"][first]
    risk = load(f"wakesite-{s}-readout", g["r"], "fate")[0][:, :, 0].astype(float)
    gear = g["gear"]
    live = g["live"]
    dead = g["dead"]
    sign = g["sign"]
    raw = (gear < 3000) & live

    def values(v):
        return (v * live).reshape(len(v), 2, 5).sum(2)

    own = values(gear) / values(live).clip(1)
    other = own[:, ::-1]
    won = np.where(sign > 0, y[idx, None], 1 - y[idx, None])
    count = np.repeat(own < 3000, 5, 1) & live

    def total(v):
        return np.bincount(idx, v)

    out = {}

    def estimate(k, flag):
        a = total(((risk - dead) * flag) @ sign)
        b = total((risk * (1 - risk) * flag).sum(1))
        out[k] = 0.1 * (p @ a) / (20 + p @ b)
        return a, b

    err, unc = estimate("low", raw)
    terr, tunc = estimate("buy", count)
    for key, flag in dict(
        previous_win=won,
        previous_loss=1 - won,
        adv=np.repeat(own > other, 5, 1),
        behind=np.repeat(own < other, 5, 1),
        duel=np.repeat(other >= 3000, 5, 1),
        light=np.repeat(other < 3000, 5, 1),
        own=np.repeat(own < 3000, 5, 1),
        carry=np.repeat(own >= 3000, 5, 1),
        mirror=np.repeat((own < 3000) & (other < 3000), 5, 1),
        balanced=np.repeat(abs(own - other) < 1000, 5, 1),
        force=np.repeat((own > 1500) & (own < 3000), 5, 1),
        full=np.repeat(own < 1500, 5, 1),
    ).items():
        estimate("budget_" + key, raw * flag)
    for key, flag in dict(
        half=(own < other),
        diff=(other - own >= 1500),
        loser=(own < 3000) & (other >= 3000),
        eco=own <= 1500,
        force=(own > 1500) & (own < 3000),
        both=(own < 3000) & (other < 3000),
    ).items():
        estimate("relative_" + key, live * np.repeat(flag, 5, 1))
    for tag, u, v in (("individual", err, unc), ("lineup", terr, tunc)):
        base = 20 + p @ v
        low = 0.1 * (p @ u) / base
        for key, prior in dict(small=4, mid=10, large=40).items():
            out[tag + "_" + key] = 0.2 * (p @ u) / (prior + p @ v)
        out[tag + "_clip"] = 0.055 * np.tanh(2 * low / 0.055)
        out[tag + "_handicap"] = 2 * low - 0.12 * (p @ (y - 0.5)) / (10 + rd * 0.25)
        out[tag + "_close"] = low * (2 - 0.10 * abs(g["lead"][first]))
        out[tag + "_point"] = low * (2 - g["critical"][first])
        out[tag + "_warm"] = low * np.sqrt(60 / base)
        out[tag + "_soft"] = 2 * low * np.sqrt(20 / base)
        out[tag + "_age"] = low * 2 / (1 + (rd - 1) / 24)
        out[tag + "_twice"] = 2 * low
        out[tag + "_tripled"] = 3 * low
        out[tag + "_turn"] = 0.15 * ((p * axis) @ u) / base
        out[tag + "_flat"] = 0.2 * (p @ u) / (20 + rd)
        out[tag + "_gate"] = low * (1 + (abs(g["starting"]) < 0.2))
        out[tag + "_common"] = low * (1 + (rd <= 12))
        out[tag + "_extra"] = low * (1 + (rd > 12))
        out[tag + "_hold"] = low * 1.5
    return {k: v[idx] for k, v in out.items()}


def availability(g, b, s, rows):
    """Scoring-only risk sets at first observed preplant clock of each round."""
    from tidetail16 import intervals

    a = g["first"]
    rd = g["rd"][a]
    demo = g["code"]
    half = np.flatnonzero(rd == 13)
    np.testing.assert_array_equal(demo[half], np.arange(len(half)))
    # Stratify second-half comparisons using only completed first-half scores.
    gap = np.abs(g["lead"][a[half]])
    labels = np.digitize(gap, [3, 5])
    original = np.bincount(labels, minlength=3)
    std = np.zeros(len(a))
    available = np.zeros_like(std)
    allowed = np.zeros(len(a), bool)
    for k in range(13, 25):
        at = np.flatnonzero(rd == k)
        if not len(at):
            continue
        code = labels[demo[at]]
        count = np.bincount(code, minlength=3)
        if ((count == 0) & (original > 0)).any():
            continue
        allowed[at] = True
        available[at] = 1 / len(at)
        std[at] = (original[code] / len(half)) / count[code]
    loss = {k: (g["y"][a] - v[a]) ** 2 for k, v in b.items()}
    tests = [
        ("credit", "online"),
        ("credit", "freeze"),
        ("freeze_club", "freeze"),
        ("club", "online"),
        ("online", "lineup_gate"),
        ("online", "confidence"),
        ("online", "score_taper"),
        ("online", "score_narrow"),
    ]
    for name, k in dict(half=rd >= 13, front=rd <= 18, back=rd > 18).items():
        m = allowed & k
        if not m.any():
            continue
        frame = g["frame"].iloc[a[m]]
        if frame.series.nunique() < 2:
            continue
        for tag, weight in dict(at_risk=available, standardized=std).items():
            w = weight[m] / weight[m].sum()
            dif = np.column_stack([loss[j][m] - loss[t][m] for j, t in tests])
            ci = intervals(frame, w, dif)
            for j, (ref, model) in enumerate(tests):
                rows.append(
                    dict(
                        split=s,
                        policy=tag,
                        scope=name,
                        n=m.sum(),
                        series=frame.series.nunique(),
                        demos=len(np.unique(demo[m])),
                        rounds=m.sum(),
                        ref=ref,
                        model=model,
                        base=w @ loss[ref][m],
                        score=w @ loss[model][m],
                        gain=w @ dif[:, j],
                        low=ci["series_low"][j],
                        high=ci["series_high"][j],
                        omit=ci["series_omit_min"][j],
                        up=ci["series_up"][j],
                        round_numbers=len(np.unique(rd[m])),
                        mean_gap=w @ gap[demo[m]],
                        big_lead=w @ (gap[demo[m]] >= 6),
                        effective=1 / (w @ w),
                    )
                )


def audit(g, s, offset):
    # Stream only earlier observations for the two primary forecasts.
    r = g["r"]
    risk = load(f"wakesite-{s}-readout", r, "fate")[0][:, :, 0].astype(float)
    for ix in g["frame"].groupby(["series", "demo"]).indices.values():
        numerator = np.zeros(2)
        denominator = np.full(2, 20.0)
        for rd in np.unique(g["rd"][ix]):
            now = ix[g["rd"][ix] == rd]
            v = g["live"][now]
            total = (v * g["gear"][now]).reshape(len(now), 2, 5).sum(2)
            mean = total / v.reshape(len(now), 2, 5).sum(2).clip(1)
            gate = 1 + int(abs(total[g["clock"][now].argmin()] @ np.array([1, -1])) < 5000)
            est = 0.1 * numerator / denominator
            assert np.max(abs(offset["raw"][now] - est[0])) < 1e-8
            assert np.max(abs(offset["lineup_gate"][now] - est[1] * gate)) < 1e-8
            for j, use in enumerate((g["gear"][now] < 3000, np.repeat(mean < 3000, 5, axis=1))):
                k, i = np.where(v & use)
                q = risk[now[k], i]
                death = g["dead"][now[k], i]
                numerator[j] += ((q - death) * np.where(i < 5, 1, -1)).sum()
                denominator[j] += (q * (1 - q)).sum()


def bank(g, s, policy, offset):
    r = g["r"]
    c, online = load(f"rowanblend-{s}-{policy}", r, "credit", "online")
    prior = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
    score = {k: (c + d).clip(prior[:, 3], 1 - prior[:, 2]) for k, d in offset.items()}
    np.testing.assert_allclose(online, score.pop("raw"), atol=1e-8)
    score.update(credit=c, online=online)
    return score


def tests(g, s, policy, b, rows):
    f = g["frame"]
    y = g["y"]
    loss = {k: dict(win=(v - y) ** 2) for k, v in b.items()}
    for label, mask in sample(g).items():
        if f.series[mask].nunique() < 2:
            continue
        if s != "strict" and label not in ("all", "r1_12", "r13_24"):
            continue
        if policy == "review" and label not in ("all", "r1_12", "r13_24", "r1_14", "ot", "ordinary", "other_map"):
            continue
        pairs = [
            ("credit", "online"),
            ("online", "fit12"),
            ("online", "lineup_gate"),
            ("credit", "lineup_gate"),
            ("online", "confidence"),
            ("online", "score_taper"),
            ("online", "score_narrow"),
        ]
        if label in ("all", "r1_12", "r13_24", "r1_14", "ot", "other_map", "ordinary"):
            pairs += [("credit", k) for k in ["club", "reset", "freeze", "double", "internal", "fit12"]]
            if s == "strict" and policy == "clock":
                pairs += [("online", k) for k in ["double", "ext12", "joint", "damped", "blend"]]
        if label in ("r13", "r13_14", "r13_24", "r15_24", "r15_18", "r19_24", "ot", "all"):
            pairs += [("online", k) for k in ("club", "freeze", "reset", "freeze_club", "team")]
            pairs.extend([("club", "online"), ("freeze_club", "freeze")])
        if label == "all":
            pairs += [(k, "score_narrow") for k in ["score_taper", "confidence", "retain_narrow", "lineup_gate"]]
            pairs += [
                (k, "lineup_gate")
                for k in [
                    "team",
                    "individual_gate",
                    "gate_inverse",
                    "lineup_hold",
                    "lineup_twice",
                    "gate_current",
                    "trained_prior",
                    "trained_apply",
                    "trained_honest",
                ]
            ]
            pairs += [
                ("online", k)
                for k in b
                if k not in ("credit", "online")
                and (
                    (s == "strict" and policy == "clock")
                    or k
                    in (
                        "higher",
                        "pool",
                        "short_fit12",
                        "trained_honest",
                        "trained_apply",
                        "trained_use",
                        "trained_prior",
                        "gate_smooth",
                        "gate_inverse",
                        "individual_gate",
                        "lineup_twice",
                        "lineup_hold",
                        "lineup_point",
                        "equal_high",
                        "retain_taper",
                        "score_inverse",
                        "score_phase",
                        "score_narrow",
                        "score_soft",
                        "budget_previous_loss",
                        "budget_previous_win",
                        "team_stack",
                    )
                )
            ]
        pairs = list(dict.fromkeys(pairs))
        temp = []
        compare(temp, s, policy, label, f, loss, pairs, mask)
        w = weights(f[mask]) if policy == "review" else np.full(mask.sum(), 1 / mask.sum())
        sel = y[mask]
        summary = {}
        for name in set(a for pair in pairs for a in pair):
            p = b[name][mask]
            cal = calibrate(sel, p, w)
            residual = p - cal["mean"]
            slope = w @ (residual * sel) / max(w @ (residual**2), 1e-8)
            summary[name] = dict(bias=cal["bias"], ece=cal["ece10"], slope=slope)
        for a in temp:
            rows.append(
                dict(
                    split=s,
                    policy=policy,
                    scope=label,
                    n=a["n"],
                    series=a["series_n"],
                    demos=len(np.unique(g["code"][g["idx"][mask]])),
                    rounds=len(np.unique(g["idx"][mask])),
                    ref=a["ref"],
                    model=a["model"],
                    base=a["base"],
                    score=a["score"],
                    gain=a["gain"],
                    low=a["series_low"],
                    high=a["series_high"],
                    omit=a["series_omit_min"],
                    up=a["series_up"],
                    **{"ref_" + k: v for k, v in summary[a["ref"]].items()},
                    **summary[a["model"]],
                )
            )


def main():
    z = read()
    z["ids"] = roster()[z["r"]]
    d = design(z)
    t = design(z, team=True, chop=True)
    short = design(z, chop=True)
    rows = []
    for s, (_tr, te) in z["flags"].items():
        g = setup(z, te.any(0))
        offset = rolls(g, s)
        offset.update(mechanisms(g, s))
        h = d[s]
        offset["external"] = offset["raw"] * h.pop("slope")
        early = h.pop("early_slope")
        offset["ext12"] = offset["raw"] * early
        offset["team12"] = offset["team"] * early
        gate = h.pop("multiplier")
        offset.update(h)
        offset["flex"] = gate * offset["team"]
        for k, q in (("trained", t[s]), ("short", short[s])):
            for name in ("tune", "fit12", "prior", "honest", "wide", "internal"):
                offset[k + "_" + name] = q[name]
            offset[k + "_apply"] = q["multiplier"].clip(0, 2) * offset["team"]
            offset[k + "_use"] = q["multiplier"].clip(0, 3) * offset["team"]
        budget = abs(g["starting"][g["idx"]])
        team = offset["team"]
        mask = budget < 0.2
        for name, v in dict(
            inverse=~mask,
            small=budget < 0.1,
            wide=budget < 0.3,
            curve=np.exp(-((budget / 0.2) ** 2)),
            smooth=np.maximum(0, 1 - budget / 0.4),
            narrow=budget < 0.15,
            incremental=np.clip(1.5 - budget * 2, 0, 1),
            match=~g["critical"],
            current=abs(g["current"]) < 0.2,
        ).items():
            offset["gate_" + name] = team * (1 + v)
        offset["gate_regular"] = team * (1 + mask * (g["rd"] <= 24))
        offset["paired"] = 0.5 * (offset["trained_honest"] + offset["lineup_gate"])
        offset["pooled"] = 0.5 * (offset["short_fit12"] + offset["lineup_gate"])
        offset["pooled_gate"] = 0.5 * (offset["short_fit12"] + team) * (1 + mask)
        offset["equal"] = 0.5 * (offset["trained_prior"] + offset["lineup_gate"])
        offset["confidence"] = offset["lineup_gate"] * 1.5
        offset["short_blend"] = 0.5 * (offset["trained_fit12"] + offset["short_fit12"])
        offset["equal_high"] = offset["equal"] * 1.5
        offset["blend"] = 0.5 * (offset["raw"] + offset["fit12"])
        offset["pool"] = 0.5 * (offset["fit12"] + offset["lineup_twice"])
        offset["steady"] = 0.5 * (offset["fit12"] + offset["lineup_clip"])
        offset["limited"] = 0.5 * (offset["fit12"] + offset["team12"]).clip(-0.12, 0.12)
        offset["shrink"] = 0.5 * (offset["fit12"] + offset["team12"]) * np.sqrt(8 / (7 + g["rd"]))
        offset["stack"] = 0.5 * (offset["fit12"] + offset["ext12"])
        offset["team_stack"] = 0.5 * (offset["fit12"] + offset["team12"])
        audit(g, s, offset)
        # Distance from match point uses the score entering this round only.
        rd = g["rd"]
        high = (rd - 1 + abs(g["lead"])) / 2
        limit = np.where(rd <= 24, 12, 15 + 3 * ((rd - 25) // 6))
        away = limit - high
        assert np.all(away >= 0)
        np.testing.assert_array_equal(away == 0, g["critical"])
        for k, w in dict(
            taper=np.clip(away / 3, 0, 1),
            narrow=away > 0,
            soft=(away + 1) / (away + 3),
            inverse=1 - np.clip(away / 3, 0, 1),
            phase=np.clip((24 - rd) / 6, 0, 1),
            even=abs(g["lead"]) < 5,
        ).items():
            offset["score_" + k] = offset["confidence"] * w
            offset["retain_" + k] = offset["raw"] + w * (offset["confidence"] - offset["raw"])
        for policy in ("clock", "review"):
            b = bank(g, s, policy, offset)
            np.savez(OUT / f"lindenstart-{s}-{policy}-local.npz", r=g["r"], **b)
            tests(g, s, policy, b, rows)
            if policy == "clock":
                availability(g, b, s, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "lindenstart.csv", index=False, float_format="%.9f")
    print(
        f[(f.split == "strict") & (f.scope == "all") & (f.policy == "clock") & (f.ref == "online")]
        .sort_values("gain", ascending=False)[["model", "score", "gain", "low", "high"]]
        .head(15)
    )


if __name__ == "__main__":
    main()
