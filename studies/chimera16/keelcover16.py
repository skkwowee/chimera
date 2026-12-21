"""Inverse-frequency round forecasts and post-injury handoffs, development only.

Part one refits the fordhelp two-second ten-player count payoff. The
ordinary-clock prior, standardization, frozen held support and mortality
models stay fixed. Only the final logistic regression weights change.
Train with unit weights, inverse square-root event count per round,
inverse count per round or equal series then rounds. Normalize training
weights to mean one so the ridge penalty keeps the same total scale.
Future eligible event counts are training weights and evaluation weights
only. Never use the held round's eventual count as an input. Every fit
excludes both teams, the event and map, intervals resample held series.

The online count is the number of distinct eligible injury ticks observed
through the current tick. Running uses inverse online count. Gate keeps
the unit fit for the first clock and the round fit afterward. Gate is
an exploratory response to a first-clock deterioration in this data.

Part two forecasts at +16 ticks. A wounds V at time zero. Require V
alive, round in progress, no plant and a live ally J of A who neither
fired nor took opposing firearm damage from -31 through +16 inclusive.
Keep all qualifying candidates, even if A is now dead. Fire is any gun
discharge before or on V's death tick in ticks 17 through 128. First is
unique first among qualifying teammates. Hits, kills and trades require
that J damages or kills V, or kills V after V killed A. Trade can include
A's death by the +16 clock. Delayed kills require 32 ticks of lead. Rank
scores one nomination per anchor, counting absent events as misses. Calls
are the highest personal forecast at first crossing per round.

Base updates positions, sight and health at +16 with J's heading frozen
at zero. Turn adds J's actual 16-tick turn, including change to frozen
bearing. Swap borrows another candidate's turn when available. Lag uses
the previous 16 ticks, reverse negates the turn. Earliest requires no prior
eligible impact in the support cohort. Contact means V fired in ticks
-31..0, step means a reported V footstep without firing then. Unknown
hearing, intent and visual attention. Smoke and flash checks are proxies.
Win16 is T win after updating the training-only roster offset with +16
state and candidate features. Injury benchmark sees only tick zero.

"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from deltavalue16 import context
from estuaryvalue16 import standard, variants
from exactbridge16 import partners
from fordhelp16 import away, load, mass, role_mass
from history16 import OUT, development
from inletrole16 import fit, intercept
from leanwarn16 import first
from order16 import weights
from scipy.optimize import minimize
from scipy.special import expit


def refit(x, y, w, eta, beta):
    w = w / w.mean()
    p = expit(eta)
    ridge = np.full(x.shape[1], 140.0)
    ridge[0] = 0
    start = np.zeros_like(ridge)
    start[: len(beta)] = beta
    fisher = x.T @ (x * (w * p * (1 - p))[:, None]) + np.diag(ridge)
    pre = np.linalg.inv(np.linalg.cholesky(fisher)).T

    def loss(t):
        change = pre @ t
        co = start + change
        logit = eta + x @ change
        val = w @ (np.logaddexp(0, logit) - y * logit) + 0.5 * ((co * ridge) @ co)
        grad = x.T @ (w * (expit(logit) - y)) + co * ridge
        return val, grad @ pre

    opt = minimize(loss, np.zeros_like(start), method="L-BFGS-B", jac=True, options=dict(ftol=1e-10, maxiter=60))
    assert opt.success and np.abs(opt.jac).max() < 0.01
    return pre @ opt.x


def counts(d, h, z):
    _, role, probs, nets = load(z)
    raw, here, geo, vital, _ = context(d, h, z)
    pool, _ = variants(z)
    r = z["r"]
    u = np.arange(len(r))
    winner = d.win.to_numpy(float)
    sign = np.where(z["j"] < 5, 1.0, -1.0)
    rr, f = np.indices((5, 4))
    pair = np.stack([f % 2, f // 2], axis=2)
    support = np.eye(5)[rr][:, :, 1:]
    cross = (pair[:, :, :, None] * support[:, :, None, :]).reshape(5, 4, -1)
    costs = np.concatenate([3 * pair, 2 * support, cross], axis=2)
    dead = z["died"] <= 128
    fate = dead[u, z["i"]].astype(int) + 2 * dead[u, z["j"]]
    terms = away(z)[:, :, :4]
    actual = np.c_[sign[:, None] * costs[role, fate], (terms * dead[:, :, None]).sum(1)]
    net = nets["mechanics"]
    table = role_mass(z, probs, net)
    grid = (np.arange(256)[:, None] >> np.arange(8)) & 1
    inverse = 1 / np.bincount(r)[r]
    options = dict(
        running=1 / spells(z),
        unit=np.ones(len(r)),
        root=np.sqrt(inverse),
        round=inverse,
        series=weights(d.iloc[r].reset_index(drop=True)),
    )
    out = {k: np.full(len(r), np.nan) for k in options}
    for n, (aa, bb) in enumerate(partners(d, np.arange(len(d)), 0, "both", True)):
        a = aa[r]
        b = bb[r]
        train = raw[aa]
        mu = train.mean(0)
        sd = train.std(0).clip(0.05)
        co = fit(intercept((train - mu) / sd), winner[aa], 120)
        prior = intercept(((here - mu) / sd).clip(-8, 8)) @ co
        base = intercept(np.c_[prior, 0.45 * standard(here, a), 0.55 * standard(geo, a), 0.35 * standard(vital, a)])
        beta = fit(base[a], winner[r[a]], 140, prior[a])
        x = np.c_[base, 0.2 * standard(pool["focal"], a), 0.2 * standard(pool["away"], a)]
        train = np.ascontiguousarray(np.c_[x[a], actual[a]])
        eta = prior + base @ beta
        width = x.shape[1]
        end = width + costs.shape[-1]
        index = z["index"][b]
        ids = u[b]
        other = mass(net[ids[:, None], index])
        away_terms = terms[ids[:, None], index]
        for name, w in options.items():
            change = refit(train, winner[r[a]], w[a], eta[a], beta)
            local = sign[b] * (eta[b] + x[b] @ change[:width])
            focal = local[:, None, None] + costs @ change[width:end]
            burden = sign[b, None] * ((away_terms @ change[end:]) @ grid.T)
            val = expit(focal[:, :, :, None] + burden[:, None, None, :])
            score = np.einsum("ijk,ijkl,il->i", table[b], val, other)
            out[name][b] = np.where(sign[b] > 0, score, 1 - score)
        if n % 20 == 0:
            print("round", n, flush=True)
    with np.load(OUT / "fordhelp-local.npz") as f:
        for key in ("r", "tick"):
            np.testing.assert_array_equal(z[key], f[key])
        ref = np.where(sign > 0, f["count"], 1 - f["count"])
        print("check", np.max(np.abs(ref - out["unit"])), flush=True)
        np.testing.assert_allclose(ref, out["unit"], atol=2e-7)
    out["gate"] = np.where(spells(z) == 1, out["unit"], out["round"])
    return out


def initial(mask, r, t):
    flag = np.zeros(len(mask), bool)
    flag[first(mask, r, t)] = True
    return flag


def scores(rows, frame, scope, sel, label, pairs, task, pred):
    f = frame.loc[sel].reset_index(drop=True)
    w = weights(f)
    y = label[sel].astype(float)
    for ref, key in pairs:
        old = pred[ref][sel]
        new = pred[key][sel]
        a = (y - old) ** 2
        b = (y - new) ** 2
        ci = compare(f, a - b, w)
        rows.append(
            dict(
                task=task,
                scope=scope,
                ref=ref,
                key=key,
                n=len(y),
                rate=w @ y,
                forecast=w @ new,
                base=w @ a,
                brier=w @ b,
                gain=w @ (a - b),
                low=ci["series_low"],
                high=ci["series_high"],
                abs_change=w @ np.abs(old - new),
                up=ci["series_up"],
                series=ci["series_n"],
                worst_omit=ci["series_omit_min"],
            )
        )


def describe(d, z, p, rows):
    r = z["r"]
    tick = z["tick"]
    all_rows = r >= 0
    alive = z["live"][np.arange(len(r)), z["j"]]
    start = initial(all_rows, r, tick)
    when = (tick - z["start"]) / 64
    frame = d.iloc[r].reset_index(drop=True)
    y = frame.win.to_numpy(float)
    for scope, mask in dict(
        all=all_rows,
        first=start,
        alive=alive,
        first_alive=initial(alive, r, tick),
        later=~start,
        lethal=~alive,
        early=when < 45,
        late=when >= 75,
    ).items():
        scores(
            rows,
            frame,
            scope,
            mask,
            y,
            [("unit", name) for name in ("root", "round", "series", "running", "gate")],
            "round",
            p,
        )


def spells(z):
    # Strictly earlier distinct injury clocks. Tied injuries share an index.
    d = pd.DataFrame({"r": z["r"], "t": z["tick"]})
    return d.groupby("r").t.rank(method="dense").to_numpy(int)


def geometry(d, z):
    from competition16 import degrees
    from gapfresh16 import rotate
    from recoverfield16 import rays
    from reefhelp16 import flash
    from refugegrid16 import read as wounds

    raw = wounds()

    def index(v):
        return pd.MultiIndex.from_arrays([v[k] for k in ("r", "tick", "i", "j")])

    take = index(raw).get_indexer(index(z))
    assert (take >= 0).all()
    pose = raw["x"][take]
    offsets = raw["off"]

    def at(t):
        return pose[:, np.flatnonzero(offsets == t).item()]

    old, cur, later = at(-16), at(0), at(16)
    np.testing.assert_array_equal(cur, z["x"][:, -1])
    a = z["i"]
    v = z["j"]
    u = np.arange(len(a))
    # Fire and gun damage by each attacker, before and after the +16 clock.
    log = np.load(OUT / "popfire-local.npz")["events"]
    pre = np.zeros((len(a), 10), bool)
    hit = np.full(pre.shape, 999)
    fire = np.full(pre.shape, 999)
    exposed = np.zeros(pre.shape, bool)
    for k, (r, t) in enumerate(zip(z["r"], z["tick"], strict=True)):
        l, h = np.searchsorted(log[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, val = log[l:h].T
        dt = tick - t
        shot = (gun == 1) & (kind == 2) & (i >= 0)
        past = (dt >= -31) & (dt <= 16)
        pre[k, i[past & shot]] = True
        dmg = (kind == 0) & (i >= 0) & (j >= 0) & (gun == 1) & (val > 0) & (i // 5 != j // 5)
        exposed[k, j[dmg & past]] = True
        after = (dt > 16) & (dt <= 128)
        f = after & shot
        np.minimum.at(fire[k], i[f], dt[f])
        f = after & dmg & (j == v[k])
        np.minimum.at(hit[k], i[f], dt[f])
    live = later[:, :, 5] > 0
    eligible = (
        z["guard"]
        & live
        & ~pre
        & live[u, v, None]
        & (raw["plant"][take, None] > z["tick"][:, None] + 16)
        & (z["remaining"][:, None] > 16)
    )
    eligible &= ~exposed
    ix = np.flatnonzero(eligible.any(1))
    print("usable", len(ix), eligible.sum(), flush=True)
    frame = d.iloc[z["r"][ix]].reset_index(drop=True)
    clock = (z["tick"][ix] + 16 - z["start"][ix]) / 64
    wall, smoke = rays(frame, later[ix], clock)
    ray0 = z["wall"][:, 1] & ~z["screen"][:, 1] & ~flash(z)[:, :, None]
    # Positive flash reports can be stale. Require a change and duration.
    blind = (later[:, :, 14] != cur[:, :, 14]) & (later[:, :, 14] > 0.25)
    blind |= flash(z) & (later[:, :, 14] > 0.25)
    now = np.zeros_like(ray0)
    now[ix] = wall & ~smoke & ~blind[ix, :, None]
    i, j = np.where(eligible)
    peer = rotate(eligible)[i, j]
    r = z["r"][i]
    target = v[i]
    shooter = a[i]

    def norm(t):
        return np.linalg.norm(t, axis=-1)

    def aim(x):
        return np.exp(-degrees(x)[i, j, target] / 18)

    before = aim(cur)
    current = aim(later)
    oldaim = aim(old)
    dist = norm(later[i, j, :3] - later[i, target, :3])
    dist0 = norm(cur[i, j, :3] - cur[i, target, :3])
    dv = dist0 - dist
    near = np.exp(-dist / 800)
    ray = now[i, j, target]
    prev = ray0[i, j, target]
    recent = z["emit"][i, 1, target]
    wait = eligible.sum(1)
    baseline = np.column_stack(
        [
            clock[np.searchsorted(ix, i)],
            shooter < 5,
            later[i, target, 5] / 100,
            later[i, shooter, 5] > 0,
            later[i, j, 5] / 100,
            later[i, j, 7] / 5000,
            later[i, j, 8].clip(0, 30),
            later[i, j, 9],
            wait[i],
            live[i].sum(1),
            dist / 1200,
            near,
            ray,
            prev,
            before,
            oldaim,
            before * near,
            before * ray,
            before * prev,
            dv / 100,
            near * dv / 100,
            norm(later[i, j, :3] - cur[i, j, :3]) / 60,
            recent[:, 0] > 0,
            recent[:, 1] > 0,
            blind[i, j],
            z["emit"][i, 1, j, 1] > 0,
            now[i, target, j],
            np.exp(-degrees(later)[i, target, j] / 18),
            norm(later[i, j, :3] - cur[i, shooter, :3]) / 1500,
        ]
    )
    fixed = later.copy()
    fixed[i, j, 3:5] = cur[i, j, 3:5]
    still = aim(fixed)
    baseline = np.c_[baseline, still, still * near, still * ray, still * near * ray]
    X = {"base": baseline}

    def angle_delta(post, pre, idx):
        return (post[i, idx, 3:5] - pre[i, idx, 3:5] + 180) % 360 - 180

    actual = angle_delta(later, cur, j)
    wrong = angle_delta(later, cur, peer)
    lag = angle_delta(cur, old, j)
    epsilon = (z["emit"][i, 1, target, 0] > 0) * np.exp(-dist0 / 1200) + (z["emit"][i, 1, target, 1] > 0) * np.exp(
        -dist0 / 440
    )
    improved = None
    for key, delta in [("turn", actual), ("swap", wrong), ("lag", lag), ("reverse", -actual)]:
        snap = cur.copy()
        snap[i, j, 3:5] += delta
        frozen = aim(snap)
        after = later.copy()
        after[i, j, 3:5] = snap[i, j, 3:5]
        face = aim(after)
        change = frozen - before
        if key == "turn":
            np.testing.assert_allclose(face, current, atol=3e-5)
            improved = change > 0.05
        X[key] = np.column_stack(
            [
                baseline,
                face,
                face * near,
                face * ray,
                face * near * ray,
                change,
                change * ray,
                change * near,
                change * epsilon,
                np.abs(change),
                norm(delta) / 90,
            ]
        )
    outcome = {}
    loss = z["died"][i, target]
    killer = z["killer"][i, target]
    first_fire = np.where(eligible, fire, 999)
    event = first_fire.min(1)
    unique = ((first_fire == event[:, None]).sum(1) == 1) & (event < 999)
    outcome["fire"] = (fire[i, j] <= loss) & (fire[i, j] <= 128)
    outcome["first"] = outcome["fire"] & unique[i] & (fire[i, j] == event[i])
    outcome["hit"] = hit[i, j] <= 128
    outcome["kill"] = (killer == j) & (loss <= 128)
    outcome["delayed"] = outcome["kill"] & (loss >= 48)
    outcome["trade"] = outcome["kill"] & (z["killer"][i, shooter] == target) & (z["died"][i, shooter] < loss)
    flags = dict(
        multiple=wait[i] > 1,
        blocked=~ray,
        new=ray & ~prev,
        contact=recent[:, 0] > 0,
        step=(recent[:, 1] > 0) & (recent[:, 0] == 0),
        turning=improved,
        silent=(recent[:, 1] == 0) & (recent[:, 0] == 0),
        earliest=spells(z)[i] == 1,
    )
    roster = np.column_stack(
        [
            live[:, :5].sum(1),
            live[:, 5:].sum(1),
            later[:, :5, 5].sum(1) / 100,
            later[:, 5:, 5].sum(1) / 100,
            live[u, a],
            later[u, a, 5] / 100,
            later[u, v, 5] / 100,
            spells(z),
        ]
    )
    return (
        X,
        outcome,
        flags,
        dict(
            i=i,
            j=j,
            r=r,
            peer=peer,
            loss=loss,
            move=actual,
            owner=shooter,
            v=target,
            fire=fire[i, j],
            hurt=hit[i, j],
            roster=roster[i],
            tick=z["tick"][i] + 16,
        ),
    )


def handoff(d, z, rows, baseline):
    from havenbomb16 import logistic

    X, y, groups, meta = geometry(d, z)
    i, j, r = [meta[k] for k in ["i", "j", "r"]]
    Y = np.column_stack(list(y.values())).astype(float)
    outputs = {k: np.zeros(Y.shape) for k in X}
    for n, (tr, te) in enumerate(partners(d, r, 0, "both", True)):
        for key, x in X.items():
            outputs[key][te] = logistic(x[tr], Y[tr], x[te])
        if n % 25 == 0:
            print("rows", n, flush=True)
    frame = d.iloc[r].reset_index(drop=True)
    for name, sel in dict(all=r >= 0, **groups).items():
        rows.append(
            dict(
                scope=name,
                task="audit",
                n=sel.sum(),
                rounds=len(np.unique(r[sel])),
                events=len(np.unique(i[sel])),
                **{key: flag[sel].sum() for key, flag in y.items()},
            )
        )
        for col, (task, target) in enumerate(y.items()):
            if name not in ("all", "multiple", "earliest") and task not in ("fire", "hit", "kill"):
                continue
            p = {key: x[:, col] for key, x in outputs.items()}
            scores(rows, frame, name, sel, target, [(k, "turn") for k in ("base", "swap", "lag", "reverse")], task, p)
    tactical(d, z, X, y, groups, meta, outputs, baseline, rows)
    np.savez_compressed(OUT / "keelcover-reply-local.npz", **meta, Y=Y, **outputs)


def tactical(d, z, X, y, groups, meta, outputs, baseline, rows):
    # Use one row per injury for selection. For each task name a single
    # player among all quiet eligible teammates. Missing events are misses.
    i, j, r = [meta[k] for k in ["i", "j", "r"]]
    start, loc = np.unique(i, return_index=True)
    frame = d.iloc[r[loc]].reset_index(drop=True)
    multi = np.bincount(i)[start] > 1
    first_eligible = initial(np.ones(len(loc), bool), r[loc], meta["tick"][loc])
    cases = dict(
        all=start >= 0,
        earliest=groups["earliest"][loc],
        first_available=first_eligible,
        contact=groups["contact"][loc],
        step=groups["step"][loc],
        multiple=multi,
    )

    def best(scores):
        table = np.full((len(z["r"]), 10), -np.inf)
        table[i, j] = scores
        ix = np.full(table.shape, -1)
        ix[i, j] = np.arange(len(i))
        return ix[start, table[start].argmax(1)]

    for col, (task, truth) in enumerate(y.items()):
        if task not in ("first", "hit", "kill"):
            continue
        picks = {k: best(vals[:, col]) for k, vals in outputs.items()}
        valid = np.bincount(i, weights=truth)[start] > 0
        for name, sub in cases.items():
            f = frame[sub]
            w = weights(f)
            for k in ("base", "swap", "lag"):
                new = truth[picks["turn"][sub]]
                old = truth[picks[k][sub]]
                delta = new.astype(float) - old
                ci = compare(f, delta, w)
                rows.append(
                    dict(
                        task="rank_" + task,
                        scope=name,
                        n=sub.sum(),
                        available=valid[sub].sum(),
                        correct=new.sum(),
                        previous=old.sum(),
                        ref=k,
                        key="turn",
                        gain=w @ delta,
                        low=ci["series_low"],
                        high=ci["series_high"],
                    )
                )
        for key, selected in picks.items():
            if key not in ("base", "turn"):
                continue
            peak = outputs[key][selected, col]
            for threshold in (0.15, 0.3):
                ix = first(peak >= threshold, r[loc], meta["tick"][loc])
                if not len(ix):
                    continue
                ids = selected[ix]
                correct = truth[ids]
                time = meta[{"kill": "loss", "first": "fire", "hit": "hurt"}[task]][ids][correct] - 16
                rows.append(
                    dict(
                        task="call_" + task,
                        scope="all",
                        n=len(ids),
                        correct=correct.sum(),
                        key=key,
                        threshold=threshold,
                        rate=correct.mean(),
                        forecast=peak[ix].mean(),
                        half=(time >= 32).sum(),
                        one=(time >= 64).sum(),
                        median=np.median(time) / 64 if correct.any() else np.nan,
                    )
                )
    # At +16, evaluate both models on identical live clocks and the same
    # current health and roster. Compare the turning of likely responders.
    with np.load(OUT / "estuarybank-local.npz") as f:
        train, test, offset = [f["strict_" + k][:, start] for k in ("train", "test", "offset")]

    def scene(x):
        out = []
        for col in x.T:
            tmp = np.full(len(z["r"]), -np.inf)
            np.maximum.at(tmp, i, col)
            out.append(tmp[start])
        return np.column_stack(out)

    owner = z["i"][start]
    flag = np.where(owner < 5, 1, -1)
    base = scene(X["base"])
    features = {key: scene(x[:, base.shape[1] :]) for key, x in X.items() if key != "base"}
    win = frame.win.to_numpy(float)
    changed = meta["roster"][loc]
    pred = {k: np.zeros(len(start)) for k in X}
    for a, b, eta in zip(train, test, offset, strict=True):
        if not b.any():
            continue
        prior = eta * flag
        fixed = intercept(np.c_[prior, 0.35 * standard(base, a), 0.6 * standard(changed, a)])
        for k in X:
            card = fixed if k == "base" else np.c_[fixed, 0.2 * standard(features[k], a)]
            coef = fit(card[a], (win[a] == (flag[a] > 0)).astype(float), 145, prior[a])
            pred[k][b] = expit(flag[b] * (prior[b] + card[b] @ coef))
    pred["injury"] = baseline[start]
    for name, mask in cases.items():
        scores(
            rows,
            frame,
            name,
            mask,
            win,
            [("injury", "base"), ("base", "turn"), ("swap", "turn"), ("lag", "turn")],
            "win16",
            pred,
        )


def main():
    d, h = development()[:2]
    z = read()
    p = counts(d, h, z)
    rows = []
    describe(d, z, p, rows)
    handoff(d, z, rows, p["unit"])
    np.savez_compressed(OUT / "keelcover-local.npz", r=z["r"], tick=z["tick"], **p)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "keelcover.csv", index=False, float_format="%.9f")
    print(table.head(12).round(6).to_string(index=False))


if __name__ == "__main__":
    main()
