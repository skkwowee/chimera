"""Bayberry. Assign two roles after an injury near in time to an unheld C4.

Development only. Primary endpoint is the first distinct T doing firearm HP
to a CT from 128 ticks before to 128 ticks after a pickup, strictly after
the pause. Pickup must occur in 1..320 ticks and collector survive through
128 more ticks or round end. A simultaneous first helper tie is negative.
This is a coincidence in time, not proof of intent or protection.
Score every known ground pause, including lone players and inactivity.
Primary comparison is the summed helper Brier loss of the marginalized
collector model (branch) versus direct helper modeling (full). Both use
ridge. Branch conditions the helper model on each possible safe collector
in turn with access to both players' attributes and relative geometry.
The collector is known only in training. Weight each branch by predicted
safe collector probability and sum. Lone players cannot fill both roles.
Pair full directly forecasts each combo with that same pair geometry.
Log uses logistic regression. Joint and simple use logistic in both
stages, simple drops collector covariates from the second stage except
relative geometry. Branchlog uses logistic only for the first stage.
Independent multiplies secure logistic by marginal first gun damage by
+192 without requiring timing around pickup, for a naive comparison.
Sumlog marginalizes a direct joint logistic over ordered pairs. All
methods scale probabilities down if mutually exclusive mass exceeds one.
Positive gain favors the row model. Secondary scores
name both players, collector, safe collector or first independent gun hit
regardless of a pickup. Exploratory comparisons use fixed-fit series
intervals and grouped refits excluding test teams, map and event.

The pause is externally supplied by the replay injury sampler. Not every
injury is known to the team. Separately restrict scoring to a T injured.
Inputs assume access to synchronized friendly telemetry and marker history.
No future information, enemy locations, identities or aim enter predictors.
Anonymous gun and footfall pulses indicate possible audibility in a simple
2000/1100 unit distance model, not actual perception. Suppress bins with
an in-range teammate pulse of that type. Reassign private pulses cyclically
among living teammates or delay by half a second, keeping team counts.
Static includes pooled motion. Move adds own recent half-second movement.
Full adds personal pulse features. Prior and swap substitute previous
half-second or peer motion. Lag and peer reassign personal pulses.
Exact dropped item coordinates unavailable,
use Asterbank's last release and projected marker, wall-only probe.

First calls select earliest crossing per round for each threshold and model.
Ties go to the lowest eligible slot combination. Own limits to T victims.
Lead is median seconds for correct calls, long is count correct with at least
one second of lead. Pair requires both names, lead to earlier of the two.
Error intervals for calls use observed minus predicted. Coverage measured
against distinct rounds in that scope. Quiet repeats first pair alerts
excluding proposed helpers with a firearm discharge in the past 32 ticks.
Remote additionally requires a proposed collector at least 250 units
from the projected release marker, a straight-line heuristic. No causal or tactical prescriptions.
"""

import numpy as np
import pandas as pd
from bayview16 import fit
from cedarviewlink16 import conditional
from exactbridge16 import partners
from history16 import OUT, development
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def data():
    with np.load(OUT / "asterbank-local.npz") as f:
        m = f["active"] & ~f["held"]
        t = {k: f[k][m] for k in ("r", "e", "acquire", "who", "safe", "target", "reach", "record", "end")}
    with np.load(OUT / "refugegrid-local.npz") as f:
        e = t["e"]
        np.testing.assert_array_equal(t["r"], f["r"][e])
        t.update(tick=f["tick"][e], elapsed=(f["tick"][e] - f["start"][e]) / 64, x=f["x"][e, :6], hurt=f["j"][e] < 5)
        np.testing.assert_array_equal(f["off"][:6], [-64, -32, -16, -8, -1, 0])
    live = t["x"][:, 5, :5, 5] > 0
    # Never translate a missing prior sample into teleportation. The sole
    # affected living T is missing at -32, bracketed by -64 and -16.
    row, slot = np.where(live & (t["x"][:, 1, :5, 5] == 0))
    print("interpolated living T at -32", len(row))
    for k, j in zip(row, slot, strict=True):
        before, after = t["x"][k, [0, 2], j]
        assert before[5] > 0 and after[5] > 0
        fix = before.copy()
        fix[:3] += (after[:3] - before[:3]) * 2 / 3
        fix[3] += ((after[3] - before[3] + 180) % 360 - 180) * 2 / 3
        t["x"][k, 1, j] = fix
    e, i = np.where(live)
    order = (i[:, None] + np.arange(1, 6)) % 5
    alt = order[np.arange(len(i)), live[e[:, None], order].argmax(1)]
    slot = np.full(live.shape, -1)
    slot[e, i] = np.arange(len(i))
    k, j = np.where(live[e] & (np.arange(5) != i[:, None]))
    t.update(live=live, row=e, i=i, peer=slot[e, alt], a=k, b=slot[e[k], j])
    return t


def events(t):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    n = len(t["r"])
    pulses = np.zeros((n, 5, 2, 8), bool)
    shots = np.zeros((n, 5, 2))
    times = np.full((n, 5), 999)
    contact = times.copy()
    team = np.arange(5)
    for k, r in enumerate(t["r"]):
        lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, i, j, gun, kind, amount = raw[lo:hi].T
        dt = tick - t["tick"][k]
        issued = (kind == 2) & (gun == 1) & (i >= 0)
        friendly = (i >= 0) & (i < 5)
        hit = (kind == 0) & (gun == 1) & (amount > 0) & friendly & (j >= 5) & (dt > 0) & (dt <= t["end"][k])
        hp = hit & (dt <= 192)
        np.minimum.at(contact[k], i[hp], dt[hp])
        cover = hit & (i != t["who"][k]) & (abs(dt - t["acquire"][k]) <= 128) & t["safe"][k]
        np.minimum.at(times[k], i[cover], dt[cover])
        prior = (dt <= 0) & (dt > -64)
        own = prior & issued & friendly
        np.add.at(shots[k], (i[own], -dt[own] // 32), 1)
        use = prior & ((kind == 3) | issued) & (i >= 0)
        a = -dt[use]
        src = i[use]
        step = (kind[use] == 3).astype(int)
        knots = np.array([0, 1, 8, 16, 32, 64])
        high = np.maximum(1, np.searchsorted(knots, a))
        frac = ((a - knots[high - 1]) / (knots[high] - knots[high - 1]))[:, None, None]
        pose = t["x"][k, ::-1, :, :3]
        pos = (1 - frac) * pose[high - 1] + frac * pose[high]
        dist = norm(pos[:, :5] - pos[np.arange(len(src)), src, None])
        near = (dist <= np.where(step, 1100, 2000)[:, None]) & (team != src[:, None])
        event, observer = np.where(near)
        bits = np.zeros((2, 5, 2, 8), bool)
        bits[(src[event] < 5).astype(int), observer, step[event], a[event] // 8] = True
        pulses[k] = bits[0] & ~bits[1]

    def unique(x):
        first = (x == x.min(1, keepdims=True)) & (x < 999)
        assert not (first & ~t["live"]).any()
        print("hits,ties", first.any(1).sum(), (first.sum(1) > 1).sum())
        return first & (first.sum(1, keepdims=True) == 1)

    pick = t["who"][:, None] == team
    assert not (pick & ~t["live"]).any()
    t.update(
        shots=shots,
        pulses=pulses,
        times=times,
        contact=contact,
        help=unique(times),
        deal=unique(contact),
        pick=pick,
        secure=pick & t["safe"][:, None],
    )


def design(t):
    e, i = t["row"], t["i"]
    r = np.arange(len(e))
    x = t["x"][e, :, :, :][r, :, i, :].astype(float)
    cur = x[:, -1]
    mark = t["target"][e, 1]
    route, _, wall, _ = t["reach"][e, 1, i].T
    raw = t["reach"][e, 0, i, 0]
    loc = cur[:, :3]
    diff = mark - loc
    dist = norm(diff)
    direction = diff / np.maximum(1, dist[:, None])
    yaw = np.deg2rad(cur[:, 3])
    aim = np.c_[np.cos(yaw), np.sin(yaw), 0 * yaw]
    dot = (aim * direction).sum(1)
    team = t["live"].sum(1)[e]

    def other(v):
        z = np.full(t["live"].shape, np.inf)
        z[e, i] = v
        return np.where(team > 1, np.where(np.arange(5) == i[:, None], np.inf, z[e]).min(1), 4000)

    def pool(v):
        out = np.zeros((len(t["r"]), v.shape[1]))
        np.add.at(out, e, v)
        return out[e] / team[:, None]

    best = other(route)
    ratio = np.minimum(2, route / np.maximum(40, best))
    ready = (cur[:, 8] > 0) & (cur[:, 9] == 0)
    shot = t["shots"][e, i]
    static = np.c_[
        np.ones(len(e)),
        team / 5,
        t["elapsed"][e] / 100,
        t["record"][e, 2:4],
        np.log1p(t["record"][e, 1]),
        cur[:, 5] / 100,
        cur[:, 6] / 100,
        cur[:, 7] / 5000,
        ready,
        cur[:, 9:12],
        cur[:, 14] > 0,
        dist / 1500,
        route / 1500,
        raw / 1500,
        wall,
        dot,
        diff[:, 2] / 300,
        ratio,
        best / 1500,
        route <= best,
        shot / 4,
        shot > 0,
        (x[:, 1, 5] - cur[:, 5]) / 100,
    ]
    for v in [route, raw, best, dist]:
        static = np.c_[static, np.exp(-v / 120), np.exp(-v / 550), v < 600, v < 1000]

    def motion(start, end):
        v = ((x[:, end, :3] - x[:, start, :3]) / 110).clip(-2, 2)
        pre = x[:, start, :3]
        delta = np.deg2rad(x[:, end, 3] - x[:, start, 3])
        speed = norm(v)
        close = (norm(mark - pre) - norm(mark - x[:, end, :3])) / 110
        align = (direction * v).sum(1)
        close = close.clip(-2, 2)
        return np.c_[
            speed,
            close,
            align,
            (aim * v).sum(1),
            np.sin(delta),
            np.cos(delta),
            speed < 0.15,
            close * np.exp(-route / 550),
            close * (route <= best),
            close * dot,
            norm(diff - v * 220) / 1100,
        ]

    now = motion(1, 5)
    oldv = motion(0, 1)
    cue = t["pulses"][e, i]

    def audio(start):
        b = cue[:, :, start : start + 4]
        return np.c_[b.any(-1), b.sum(-1) / 4, b[:, :, :2].any(-1), b.any(-1) * ready[:, None]]

    fresh = audio(0)
    stale = audio(4)
    base = np.c_[static, pool(np.c_[shot > 0, now[:, :2], fresh[:, :2], stale[:, :2], ready, cur[:, 5] / 100])]
    peer = t["peer"]
    forms = {}
    x = np.c_[base, now, oldv, now[peer], fresh, stale, fresh[peer]]
    a, b, c = base.shape[1], now.shape[1], fresh.shape[1]
    move = np.r_[0:a, a : a + b]
    sound = a + 3 * b
    forms.update(
        static=np.arange(a),
        move=move,
        full=np.r_[move, sound : sound + c],
        prior=np.r_[0:a, a + b : a + 2 * b, sound : sound + c],
        swap=np.r_[0:a, a + 2 * b : sound, sound : sound + c],
        lag=np.r_[move, sound + c : sound + 2 * c],
        peer=np.r_[move, sound + 2 * c : sound + 3 * c],
    )
    assert np.isfinite(x).all()
    t.update(route=route, loc=loc, aim=aim)
    return x, forms


def logit(d, r, x, y, mask=None):
    """Fixed ridge logistic regression with Newton steps and common folds."""
    out = np.zeros(len(r))
    for tr, te in partners(d, r, 0, "both", True):
        keep = tr if mask is None else tr & mask
        v = x[keep]
        b = y[keep].astype(float)
        beta = np.zeros(v.shape[1])
        penalty = np.eye(len(beta)) * 4
        penalty[0, 0] = 0
        beta[0] = np.log((1 + b.sum()) / (1 + len(b) - b.sum()))
        for _ in range(12):
            p = 1 / (1 + np.exp(np.clip(-v @ beta, -40, 40)))
            grad = v.T @ (p - b) + penalty @ beta
            h = (v.T * (p * (1 - p))) @ v + penalty
            step = np.linalg.solve(h, grad)
            beta -= step / max(1, np.max(np.abs(v @ step)) / 5)
            if abs(step).max() < 1e-6:
                break
        out[te] = 1 / (1 + np.exp(np.clip(-x[te] @ beta, -40, 40)))
    return out


def training(d, t):
    x, forms = design(t)
    e, i = t["row"], t["i"]
    r = t["r"][e]
    a, b = t["a"], t["b"]  # a collector candidate, b helper candidate
    outcomes = ["pick", "secure", "help", "deal"]
    y = np.column_stack([t[k][e, i] for k in outcomes]).astype(float)

    def names(p):
        z = np.zeros(t["live"].shape)
        z[e, i] = p
        return z

    def normalize(z, axis=1):
        return z / np.maximum(1, z.sum(axis, keepdims=True))

    scores = {k: {} for k in [*outcomes, "pair"]}
    for name, v in fit(d, r, x, y, forms).items():
        for col, key in enumerate(outcomes):
            scores[key][name] = normalize(names(v[:, col]))
    t["pair"] = t["secure"][:, :, None] & t["help"][:, None, :]
    label = t["pair"][e[a], i[a], i[b]].astype(float)

    def matrix(v):
        p = np.zeros_like(t["pair"], float)
        p[e[a], i[a], i[b]] = v
        return p

    def combine(name, conditional, collector):
        pred = normalize(matrix(conditional), 2) * collector[:, :, None]
        scores["pair"][name] = pred
        scores["help"][name] = pred.sum(1)

    for key in ("pick", "secure", "help"):
        scores[key]["log"] = normalize(names(logit(d, r, x[:, forms["full"]], y[:, outcomes.index(key)])))
    full = x[:, forms["full"]]
    relative = t["loc"][a] - t["loc"][b]
    distance = norm(relative)
    dot = (relative * t["aim"][b]).sum(1) / np.maximum(1, distance)
    cross = np.c_[
        distance / 1100,
        np.exp(-distance / 500),
        dot,
        (t["aim"][a] * t["aim"][b]).sum(1),
        t["route"][a] <= t["route"][b],
    ]
    pair_x = np.c_[full[b], full[a, 1:], cross]
    train = y[a, 1] > 0
    pair_y = label[:, None]
    spec = {"full": np.arange(pair_x.shape[1])}
    direct = fit(d, r[a], pair_x, pair_y, spec)["full"][:, 0]
    first = conditional(d, r[a], pair_x, spec, pair_y, train, ["full"])["full"][:, 0]
    scores["pair"]["full"] = normalize(matrix(direct), (1, 2))
    combine("branch", first, scores["secure"]["full"])
    combine("branchlog", first, scores["secure"]["log"])
    scores["pair"]["log"] = normalize(matrix(logit(d, r[a], pair_x, label)), (1, 2))
    scores["help"]["sumlog"] = scores["pair"]["log"].sum(1)
    given = logit(d, r[a], pair_x, label, train)
    combine("joint", given, scores["secure"]["log"])
    # Low-dimensional alternative, same first stage and all probable collectors.
    compact = np.c_[full[b], cross]
    combine("simple", logit(d, r[a], compact, label, train), scores["secure"]["log"])
    independent = scores["secure"]["log"][:, :, None] * scores["deal"]["full"][:, None, :]
    independent[:, np.arange(5), np.arange(5)] = 0
    scores["pair"]["independent"] = independent
    scores["help"]["independent"] = independent.sum(1)
    # Repeat both stages using actor and timing controls.
    for key in ["move", "prior", "swap", "lag", "peer"]:
        z = x[:, forms[key]]
        q = np.c_[z[b], z[a, 1:], cross]
        given = conditional(d, r[a], q, {"full": np.arange(q.shape[1])}, pair_y, train, ["full"])["full"][:, 0]
        combine("branch_" + key, given, scores["secure"][key])
    # Structural impossibility applies to direct methods too.
    for z in scores["help"].values():
        z[t["live"].sum(1) == 1] = 0
    return scores


def evaluate(d, t, scores):
    rows = []
    n = len(t["r"])

    def first(selection):
        k = np.flatnonzero(selection)
        k = k[np.argsort(t["tick"][k], kind="stable")]
        return k[np.unique(t["r"][k], return_index=True)[1]]

    scopes = {
        "all": np.ones(n, bool),
        "multi": t["live"].sum(1) > 1,
        "own": t["hurt"],
        "first": np.isin(np.arange(n), first(np.ones(n, bool))),
    }

    def unpack(endpoint, p):
        prob = p.reshape(n, -1)
        truth = t[endpoint].reshape(n, -1)
        valid = t["live"]
        if endpoint == "pair":
            valid = (valid[:, :, None] & valid[:, None, :] & ~np.eye(5, dtype=bool)).reshape(n, -1)
        arg = np.where(valid, prob, -1.0).argmax(1)
        ix = np.arange(n)
        call = prob[ix, arg]
        ok = truth[ix, arg]
        if endpoint == "pair":
            lag = np.minimum(t["acquire"], t["times"][ix, arg % 5])
        elif endpoint in ("help", "deal"):
            lag = t["times" if endpoint == "help" else "contact"][ix, arg]
        else:
            lag = t["acquire"]
        return arg, call, ok, lag, ((prob - truth) ** 2).sum(1)

    for scope, mask in scopes.items():
        stats = bootstrap(d, t["r"][mask])
        for endpoint, variants in scores.items():
            best = [("full", list(variants))]
            if endpoint in ["help", "pair"]:
                best += [("log", ["joint", "simple", "branchlog"])]
            if endpoint in ("help", "pair"):
                best += [
                    (
                        "branch",
                        ["branch_move", "branch_prior", "branch_swap", "branch_lag", "branch_peer", "independent"],
                    )
                ]
                best[0] = ("full", [k for k in best[0][1] if not k.startswith("branch_")])
            for base, models in best:
                ref = unpack(endpoint, variants[base])[-1]
                for model in models:
                    if scope != "all" and model not in ("full", "move", "joint", "log", "branch", "branchlog"):
                        continue
                    arg, call, ok, lag, loss = unpack(endpoint, variants[model])
                    rows.append(
                        dict(
                            test="brier",
                            scope=scope,
                            task=endpoint,
                            model=model,
                            control=base,
                            n=mask.sum(),
                            rounds=len(np.unique(t["r"][mask])),
                            actual=t[endpoint][mask].sum(),
                            correct=ok[mask].sum(),
                            p=call[mask].mean(),
                            rate=ok[mask].mean(),
                            brier=loss[mask].mean(),
                            **stats((ref - loss)[mask]),
                        )
                    )
                    if (
                        base != "full"
                        or scope not in ("own", "all")
                        or model not in ("full", "log", "branch", "joint", "simple")
                        or endpoint == "deal"
                    ):
                        continue
                    cutoffs = [0.03, 0.06, 0.1] if endpoint in ("help", "pair") else [0.3, 0.5, 0.7]
                    for cutoff in cutoffs:
                        k = first(mask & (call >= cutoff))
                        if len(k) < 8:
                            continue
                        hits = k[ok[k]]
                        rows.append(
                            dict(
                                test="calls",
                                scope=scope,
                                task=endpoint,
                                model=model,
                                cutoff=cutoff,
                                n=len(k),
                                rounds=len(np.unique(t["r"][mask])),
                                actual=t[endpoint][k].sum(),
                                correct=len(hits),
                                p=call[k].mean(),
                                rate=ok[k].mean(),
                                lead=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                                long=(lag[hits] >= 64).sum(),
                                **bootstrap(d, t["r"][k])(ok[k] - call[k]),
                            )
                        )
                        if scope == "all" and (endpoint, model, cutoff) in [
                            ("pair", "joint", 0.06),
                            ("secure", "log", 0.5),
                        ]:
                            for flag in [ok & (lag >= 64), ~ok]:
                                subset = k[flag[k]]
                                if len(subset):
                                    u = subset[call[subset].argmax()]
                                    print(
                                        "case",
                                        endpoint,
                                        "r,tick,arg,p,ok,lag,who,pick,times",
                                        t["r"][u],
                                        t["tick"][u],
                                        arg[u],
                                        call[u],
                                        ok[u],
                                        lag[u],
                                        t["who"][u],
                                        t["acquire"][u],
                                        t["times"][u],
                                    )
    for model in ("full", "branch", "joint"):
        arg, call, ok, lag, _ = unpack("pair", scores["pair"][model])
        quiet = t["shots"][np.arange(n), arg % 5, 0] == 0
        gap = norm(t["x"][np.arange(n), 5, arg // 5, :3] - t["target"][:, 1])
        for key, avail in {"quiet": quiet, "remote": quiet & (gap >= 250)}.items():
            for cutoff in [0.03, 0.06, 0.10]:
                k = first(avail & (call >= cutoff))
                if len(k) < 8:
                    continue
                hits = k[ok[k]]
                rows.append(
                    dict(
                        test="calls",
                        scope=key,
                        task="pair",
                        model=model,
                        cutoff=cutoff,
                        n=len(k),
                        rounds=len(np.unique(t["r"])),
                        actual=t["pair"][k].sum(),
                        correct=len(hits),
                        p=call[k].mean(),
                        rate=ok[k].mean(),
                        lead=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                        long=(lag[hits] >= 64).sum(),
                        **bootstrap(d, t["r"][k])(ok[k] - call[k]),
                    )
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "bayberryview.csv", index=False, float_format="%.8f")
    print(
        frame.query("test=='brier' and scope=='all' and task in ('help','pair','secure')")[
            ["task", "model", "control", "correct", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )


def main():
    d = development()[0]
    t = data()
    events(t)
    evaluate(d, t, training(d, t))


if __name__ == "__main__":
    main()
