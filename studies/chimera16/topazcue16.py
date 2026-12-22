"""Topaz. Can a spectator identify two ordered gun kills before either happens?

Development only. Sapphire's 1,840 nonfatal firearm impacts on a side with
a one-player lead. Both shooter and victim are alive. Require an opposing
gun kill on the next death tick to tie the teams, then another opposing
gun kill restoring the original lead, both by +192 ticks or round end.
Both decisive ticks must have a single casualty. Follow Sapphire's rule
for skipping tied ticks after the equalizer. Every other episode has a
null outcome, even if the first attack succeeded. Keep overlapping clocks.
No lookahead at whether the victim, shooter or anyone else survives.

A chain names four slots. E kills V to tie, then H kills W to regain.
E and W belong to the trailing side, H and V to the leading side. Trade
means E=W. Separate means E differs from W. This distinction is based
on identity, not physical separation, awareness or the players' intent.
Predict the Sapphire motion probability of regaining, times each training
fold's fraction of regains with both deaths nameable. Then multiply this
mass by a distribution over live E,V pairs, and a distribution over H,W
pairs given that hypothetical first pair. Remove V before assigning the
reply. Score EVERY possible ordered pair of edges plus a null state.
Held labels never choose who, when or what branch to price.

Primary: strict, summed Brier of all 626 outcomes on every impact clock,
comparing Motion to Static at identical chain probability. Static sees
health, equipment, positions, cues, movement, current sight, readiness,
involvement in this injury, identities relative to each other, and
overlap after removing V. Motion adds four joint, wall-clipped extrapolations
from the last 16 ticks of velocity in XY through +1s, holding smoke,
stance and aim from this tick. These are opportunity estimates only.
Choice models are ridge softmax over legal combinations using scaling
fit in each training fold. Models learn assignments from training chains.
The second choice is trained only on actual training first pairs but
evaluated for ALL possible first pairs. No test response enters a fit.

Other analyses are exploratory. Independent keeps the removal constraint
but omits all first-pair link features for the response. Marker keeps
also the trade indicator only. Back negates the projected velocities.
Wrong cycles projection links over living teammates. First and Second
change only that assignment head relative to Static. Pooled fits the first
pair on all nameable equalizers. Base also uses static occurrence.
Late replaces event mass with the Sapphire probability of regaining
at least 64 ticks after impact times the train-only named fraction among
delayed regains, retaining assignment. Any earlier regain scores null.
First lead and second lead in seconds are measured separately from the
initial injury. The first may give almost no time to react.

After initial results, test a trade gate. For each hypothetical E,V
learn the probability W=E among training chains with a choice. Assign
one when only the equalizer survives on that side. Within each branch
retain Motion assignment ratios. Route uses projected access to E and
other rivals versus Pose using static access. Weighted estimates the
chance of a nameable lead recovery for each possible E,V pair, learned
on all training gun equalizers. Use this to reweight Pooled before
normalizing back to Motion mass. Cascade additionally uses these
probabilities to forecast chain mass, integrating over predicted
equalizers. Both use the original Motion response distribution. These
checks individually compare against Motion, so positive favors Motion.

Activated is a separate spectator alert at the actual equalizer. Across
all observed gun ties, including those with no lead change, use the last
eligible impact before that equalizer. Retrieve the cached probability
for that particular first edge and compare second-pair choices at fixed
estimated recovery probability. Activated_match calls the first clock with either forecast over the
threshold in a round. No fresh pose, duration or later event
enters that lookup. Lead time for Activated starts at the tie. This is
not evidence for lead time from the original injury. Remote counts a
subset of Separate requiring every cross-encounter pair of players to
be over 800 three-dimensional game units apart at impact.

Path rows score all four player roles. Conditional rows restrict to actual
ordered outcomes and normalize away the event probability. Given_first
on actual chains only shows the conditional second prediction for the
realized first edge. It is diagnostic and never a live forecast.
Actor and victim labels use 1-based slots in printed replay examples.
Calls at the first crossing per round use the highest probability at a
tick, then lower original shooter and victim slots. Matched takes the
first crossing of either Base or Motion. Volume100 uses thresholds from
held round peaks as a retrospective check. Intervals resample series at
fixed held predictions. Positive gains lower Brier or log loss. Refits
overlap. Spectator research only. Examples illustrate selected calls.
"""

import numpy as np
import pandas as pd
from quartzcue16 import SLOT, paths, slot
from quincecue16 import odds
from redbudcue16 import identity
from sapphirecue16 import OUT, cohort, features, fit, outcomes, stats

PAIR = np.arange(25)
TRADE = PAIR[:, None] // 5 == PAIR[None, :] % 5


def prepare(t):
    n = len(t["r"])
    row = np.arange(n)
    live = t["live"]
    b = t["j"]
    a = t["i"]
    home = b // 5
    lead = home[:, None] * 5 + np.arange(5)
    trail = (1 - home[:, None]) * 5 + np.arange(5)
    x = t["x"][:, 5]
    past = t["x"][:, 2]
    both = (t["result"] == 2) & (t["src"] >= 0) & (t["who"] >= 0)
    tie = (t["result"] > 0) & (t["src"] >= 0)
    ev = 5 * (t["src"] % 5) + t["dst"] % 5
    hw = 5 * (t["who"] % 5) + t["lost"] % 5
    assert both.sum() == 275 and (t["reply"] > 0).sum() == 182
    assert (t["src"][tie] // 5 == a[tie] // 5).all()
    assert (t["dst"][tie] // 5 == b[tie] // 5).all()
    assert (t["who"][both] // 5 == b[both] // 5).all()
    assert (t["lost"][both] // 5 == a[both] // 5).all()
    np.testing.assert_array_equal(both & TRADE[ev, hw], t["reply"].astype(bool))
    # Absolute slots for each of the 25 first and 25 second edges.
    e = trail[:, PAIR // 5]
    v = lead[:, PAIR % 5]
    h = lead[:, PAIR // 5]
    w = trail[:, PAIR % 5]
    can = live[row[:, None], e] & live[row[:, None], v]
    q, pair = np.where(can)
    ee = e[q, pair]
    vv = v[q, pair]
    eligible = live[row[:, None], h] & live[row[:, None], w]
    after = eligible[q] & (h[q] != vv[:, None])
    assert (after.sum(1) > 0).all()
    actual = both[q] & (ev[q] == pair)
    assert actual.sum() == both.sum() and after[actual, hw[q[actual]]].all()
    # Current and projected shot lines. Poses only through impact.
    grid = np.stack([past, past, x, x], axis=1)
    rays = paths(dict(grid=grid), dict(frame=t["frame"], risk=np.ones((n, 1), bool), h=row))[:, 0]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    near = np.exp(-dist / 550)
    turn = np.linalg.norm((x[:, :, 3:5] - past[:, :, 3:5] + 180) % 360 - 180, axis=2)
    speed = np.linalg.norm(x[:, :, :2] - past[:, :, :2], axis=2)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    body = np.stack(
        [
            x[:, :, 5],
            x[:, :, 7],
            ready,
            speed,
            turn,
            t["audio"][:, 1, :, 0],
            t["audio"][:, 1, :, 1],
            t["audio"][:, 1, :, 2],
            t["audio"][:, 1, :, 3],
            a[:, None] == SLOT,
            b[:, None] == SLOT,
        ],
        2,
    )
    rr = row[:, None]

    def core(i, j):
        return np.concatenate(
            [
                body[rr, i],
                body[rr, j],
                np.stack(
                    [
                        near[rr, i, j],
                        near[rr, i, a[:, None]],
                        near[rr, i, b[:, None]],
                        near[rr, j, a[:, None]],
                        near[rr, j, b[:, None]],
                    ],
                    2,
                ),
            ],
            2,
        ).astype("f")

    t.update(
        home=home,
        both=both,
        tie=tie,
        ev=ev,
        hw=hw,
        can=can,
        after=after,
        actual=actual,
        q=q,
        pair=pair,
        E=e,
        V=v,
        H=h,
        W=w,
        ee=ee,
        vv=vv,
        near=near,
        base1=core(e, v),
        base2=core(h, w),
    )
    print("valid", both.sum(), "edges", len(q), "hypotheses", after.sum(), "ties", tie.sum(), flush=True)
    peer = np.broadcast_to(SLOT, live.shape).copy()
    for side in (0, 1):
        ok = live & (side == SLOT // 5)
        r, j = np.where(ok)
        size = ok.sum(1)
        peer[r, j] = j[size.cumsum()[r] - size[r] + ok.cumsum(1)[r, j] % size[r]]
    fwd = rays[:, 1:5]
    wrong = fwd[
        row[:, None, None, None], np.arange(4)[None, :, None, None], peer[:, None, :, None], peer[:, None, None, :]
    ]
    return dict(static=sight(rays[:, :1]), motion=sight(fwd), back=sight(rays[:, 5:]), wrong=sight(wrong))


def sight(ray):
    visible, armed, look = np.moveaxis(ray, -1, 0)
    danger = armed.swapaxes(2, 3)
    return np.stack(
        [visible.mean(1), armed.max(1), look.mean(1), danger.max(1), (armed * (1 - danger)).max(1), armed.mean(1)], 3
    ).astype("f")


def matrix(t, fields, key):
    q = t["q"]
    ee = t["ee"][:, None]
    vv = t["vv"][:, None]
    hh = t["H"][q]
    ww = t["W"][q]
    ix = np.arange(len(t["r"]))[:, None]
    r = q[:, None]
    link = key not in ("independent", "marker")
    first = [t["base1"]]
    second = [t["base2"][q]]
    if key != "independent":
        second.append((ww == ee)[:, :, None])
    if link:
        dist = t["near"]
        second.append(np.stack([dist[r, hh, vv], dist[r, hh, ee], dist[r, ww, vv], dist[r, ww, ee]], 2))
    method = key if key in fields else "motion"
    for f in [fields["static"]] + ([fields[method]] if method != "static" else []):
        first.append(f[ix, t["E"], t["V"]])
        second.append(f[r, hh, ww])
        if not link:
            continue
        fire = f[:, :, :, 1]
        # Remove V. W may face H and other surviving allies of H.
        # W may shoot back at H or threaten someone else.
        extra = fire.sum(1)[r, ww] - fire[r, vv, ww] - fire[r, hh, ww]
        occupied = fire.sum(2)[r, ww] - fire[r, ww, vv] - fire[r, ww, hh]
        cross = fire.sum(1)[r, hh] - fire[r, ww, hh]
        conflict = fire.sum(2)[r, hh] - fire[r, hh, ww]
        second.append(
            np.stack(
                [
                    fire[r, hh, ee],
                    fire[r, ee, hh],
                    extra,
                    occupied,
                    cross,
                    conflict,
                    fire[r, hh, ww] * (ww == ee),
                    fire[r, hh, ww] * fire[r, ee, vv],
                ],
                2,
            )
        )
    return np.concatenate(first, 2).astype("f"), np.concatenate(second, 2).astype("f")


def forecast(t, fields):
    n = len(t["r"])
    q = t["q"]
    # Exactly reproduce Sapphire's predicted leading side regain mass.
    _, state = features(t, np.arange(n), 0)
    result = {}
    for split, (train, test) in t["folds"].items():
        active, pred = fit(t, np.arange(n), 0, {k: state[k] for k in ("static", "motion")}, split)
        mass = {}
        for mode in ("motion", "static", "late_motion", "late_static"):
            event = t["result"] == 2
            if mode.startswith("late"):
                event &= t["second"] >= 64
            held = np.zeros(n)
            for a, b in zip(train, test, strict=True):
                if not b.any():
                    continue
                fraction = (t["both"] & event & a).sum() / (event & a).sum()
                held[b] = fraction * (pred[mode][b, 0] if mode.startswith("late") else pred[mode][b, 2])
            mass[mode] = held
        eligible = np.zeros(n)
        for a, b in zip(train, test, strict=True):
            if b.any():
                frac = t["tie"][a].sum() / (t["result"][a] > 0).sum()
                eligible[b] = (1 - pred["motion"][b, 0]) * frac
        result[split] = dict(held=active, mass=mass, first={}, second={}, tie=eligible)
    for key in ("static", "motion", "independent", "marker", "back", "wrong"):
        a, b = matrix(t, fields, key)
        for split, (train, test) in t["folds"].items():
            if split != "strict" and key in ("marker", "wrong"):
                continue
            output = result[split]
            if key not in ("independent", "marker"):
                output["first"][key] = np.zeros((n, 25))
            if key == "motion":
                output["first"]["pooled"] = np.zeros((n, 25))
            answer = np.zeros((len(q), 25))
            for train_rows, test_rows in zip(train, test, strict=True):
                if not test_rows.any():
                    continue
                if key not in ("independent", "marker"):
                    for variant in (key, "pooled") if key == "motion" else (key,):
                        c = dict(yes=t["tie"] if variant == "pooled" else t["both"], outcome=t["ev"], ok=t["can"])
                        output["first"][variant][test_rows] = identity(a, train_rows, test_rows, c)
                yes = dict(yes=t["actual"], ok=t["after"], outcome=t["hw"][q])
                answer[test_rows[q]] = identity(b, train_rows[q], test_rows[q], yes)
            output["second"][key] = answer
        print("fitted", key, flush=True)
    roles(t, fields, result)
    return result


def roles(t, fields, result):
    """Transfer the equalizer law from 940 ties and score conditional branches."""
    q = t["q"]
    p = t["pair"]
    n = len(t["r"])
    raw = np.load(OUT / "popfire-local.npz")["events"]
    gun = raw[(raw[:, 5] == 0) & (raw[:, 4] == 1) & (raw[:, 2] >= 0) & (raw[:, 3] >= 0) & (raw[:, 6] > 0)]
    cues = np.zeros((n, 10, 10), "f")
    for k, (r, tick) in enumerate(zip(t["r"], t["tick"], strict=True)):
        l, h = np.searchsorted(gun[:, 0], [r, r + 1])
        _, when, i, j, *_ = gun[l:h].T
        ok = (when > tick - 32) & (when <= tick) & (i // 5 != j // 5)
        cues[k, i[ok], j[ok]] = 1
    same = TRADE[p]
    ok = t["after"]
    free = ok & ~same
    possible = free.any(1)
    src = t["H"]
    dst = t["W"]
    x = t["x"][:, 5]
    r = np.arange(n)[:, None]
    near = t["near"][r, src, dst]
    hp = x[r, dst, 5] / 100
    pair = t["base2"]
    prefix = np.stack([near, hp, pair[:, :, 2], cues[r, src, dst], cues[r, dst, src]], 2)
    blocks = []
    for f in ("static", "motion"):
        link = fields[f][r, src, dst]
        blocks.append(link)
    marker = t["i"][q] == t["ee"]
    tag = t["j"][q] == t["vv"]

    def make(motion):
        feat = np.concatenate([prefix, *blocks[: 1 + motion]], 2)[q]
        same_max = (feat * (ok & same)[:, :, None]).max(1)
        other_max = (feat * free[:, :, None]).max(1)
        return np.c_[
            same_max,
            other_max,
            marker,
            tag,
            t["live"][q].sum(1),
            cues[q, t["ee"], t["vv"]],
            cues[q, t["vv"], t["ee"]],
            t["dmg"][q],
        ].astype(float)

    mats = {mode: make(mode == "motion") for mode in ("motion", "static")}
    choices = t["tie"][q] & (t["ev"][q] == p)
    true = t["actual"] & possible
    # Score every first edge in each held fold. No fitting on held marginals.
    for split, (train, test) in t["folds"].items():
        out = result[split]
        use = out["held"][q]
        trade_rate = {mode: np.ones(len(q)) for mode in mats}
        response = np.zeros(len(q))
        for a, b in zip(train, test, strict=True):
            if not b.any():
                continue
            for mode, m in mats.items():
                target = b[q] & possible
                if target.any():
                    trade_rate[mode][target] = odds(m, true & a[q], target, t["reply"][q])
            conditional = odds(mats["motion"], choices & a[q], b[q], t["both"][q])
            response[b[q]] = conditional
        out["response"] = response
        assign = out["second"]["motion"]
        for mode, prob in trade_rate.items():
            adjusted = np.zeros_like(assign)
            for mask, mass in [(same, prob), (~same, 1 - prob)]:
                retained = assign * mask
                adjusted += retained / retained.sum(1, keepdims=True).clip(min=1e-30) * mass[:, None]
            np.testing.assert_allclose(adjusted[use].sum(1), 1)
            out["second"]["route" if mode == "motion" else "pose"] = adjusted
        # Every possible first killer and victim, including the actual
        # injured player as potential regainer when somebody else dies.
        weighted = np.zeros((n, 25))
        weighted[q, p] = out["first"]["pooled"][q, p] * response
        out["first"]["weighted"] = weighted / weighted.sum(1, keepdims=True).clip(min=1e-30)
        # Weight estimated unique tie probability by expected continuation.
        out["mass"]["cascade"] = out["tie"] * weighted.sum(1)


def combine(t, out):
    first, second = out["first"], out["second"]
    ix = t["q"]
    j = t["pair"]
    names = {
        "base": ("static", "static"),
        "static": ("static", "static"),
        "motion": ("motion", "motion"),
        "first": ("motion", "static"),
        "second": ("static", "motion"),
        "back": ("back", "back"),
        "pooled": ("pooled", "motion"),
        "weighted": ("weighted", "motion"),
        "cascade": ("weighted", "motion"),
        "route": ("motion", "route"),
        "pose": ("motion", "pose"),
        "independent": ("motion", "independent"),
    }
    for key in ("wrong", "marker"):
        if key in second:
            names[key] = ("motion" if key == "marker" else key, key)
    result = {}
    for variant, (a, b) in names.items():
        q = np.zeros((len(t["r"]), 25, 25))
        q[ix, j] = first[a][ix, j, None] * second[b]
        np.testing.assert_allclose(q.sum((1, 2)), out["held"].astype(float))
        assert not q[ix, j][~t["after"]].any()
        result[variant] = q
    return result


def loss(p, active, choice):
    ix = np.arange(len(p))
    named = p[ix, choice]
    correct = active & (p.argmax(1) == choice)
    miss = np.where(active, -named, 0)
    null = 1 - p.sum(1)
    joint = 1 + null**2 + (p * p).sum(1) + 2 * np.where(active, miss, -null)
    assert (joint >= -1e-8).all()
    return joint, correct


def evaluate(t, p, mass, active):
    n = len(p)
    row = np.arange(n)
    ev = t["ev"]
    hw = t["hw"]
    truth = 25 * ev + hw
    q = p * mass[:, None, None]
    flat = q.reshape(n, -1)
    conditional = p.reshape(n, -1)
    names = dict(path=loss(flat, active, truth), conditional=loss(conditional, active, truth))
    # All held observations. Realized identities are used for scoring only.
    prob = np.where(active, flat[row, truth], 1 - mass)
    names["nll"] = (-np.log(prob.clip(min=1e-14)), names["path"][1])
    names["first_pair"] = loss(q.sum(2), active, ev)
    names["last_pair"] = loss(q.sum(1), active, hw)
    actors = q.reshape(n, 5, 5, 5, 5).sum((2, 4)).reshape(n, 25)
    names["shooters"] = loss(actors, active, (ev // 5) * 5 + hw // 5)
    names["regainer"] = loss(actors.reshape(n, 5, 5).sum(1), active, hw // 5)
    response = p[row, ev]
    response = response / response.sum(1, keepdims=True).clip(min=1e-14)
    names["given_first"] = loss(response, active, hw)
    trade = (q * TRADE).sum((1, 2))
    sep = mass - trade
    ytrade = active & TRADE[ev, hw]
    others = active & ~TRADE[ev, hw]
    names["trade"] = ((trade - ytrade) ** 2, ytrade)
    names["separate"] = ((sep - others) ** 2, others)
    names["role"] = ((trade / mass.clip(min=1e-14) - ytrade) ** 2, (trade >= sep) == ytrade)
    for flag, cls, kind in [(TRADE, ytrade, "direct_path"), (~TRADE, others, "separate_path")]:
        names[kind] = loss((q * flag).reshape(n, -1), cls, truth)
    return names


def scores(t, out, law, split, rows):
    held = out["held"]
    event = t["both"]
    lead = t["second"]
    first = np.zeros(len(held), bool)
    first[np.unique(t["group"], return_index=True)[1]] = True
    for horizon in ("full", "late"):
        yes = event & ((lead >= 64) if horizon == "late" else True)
        mass = out["mass"]
        prefix = "" if horizon == "full" else "late_"
        result = {}
        for key, p in law.items():
            if horizon == "late" and key not in ("base", "motion", "static", "independent"):
                continue
            prob = mass["cascade"] if key == "cascade" else mass[prefix + ("static" if key == "base" else "motion")]
            result[key] = evaluate(t, p, prob, yes)
        for ref, values in result.items():
            if ref == "motion":
                continue
            for task, (before, old) in values.items():
                if horizon == "late" and task not in (
                    "path",
                    "conditional",
                    "direct_path",
                    "separate_path",
                    "shooters",
                ):
                    continue
                if ref not in ("static", "base", "independent", "route", "pose", "cascade") and task not in (
                    "path",
                    "conditional",
                    "given_first",
                    "role",
                ):
                    continue
                if ref == "base" and task in ("conditional", "given_first", "role"):
                    continue
                if split != "strict" and task not in (
                    "path",
                    "conditional",
                    "trade",
                    "separate",
                    "given_first",
                    "shooters",
                ):
                    continue
                if split != "strict" and ref not in ("static", "base", "independent") and task != "path":
                    continue
                actual = task in ("conditional", "given_first", "role")
                m = held & yes if actual else held
                after, correct = result["motion"][task]
                for scope, k in [("all", m), ("first", m & first)]:
                    if scope == "first" and (ref != "static" or task != "path" or horizon != "full"):
                        continue
                    a, b = before[k], after[k]
                    eligible = yes
                    if task in ("trade", "direct_path"):
                        eligible = yes & t["reply"].astype(bool)
                    elif task in ("separate", "separate_path"):
                        eligible = yes & ~t["reply"].astype(bool)
                    rc = dict(
                        task=task,
                        model="motion",
                        ref=ref,
                        split=split,
                        horizon=horizon,
                        scope=scope,
                        n=k.sum(),
                        events=(k & eligible).sum(),
                        trades=(k & yes & t["reply"].astype(bool)).sum(),
                        score=b.mean(),
                        base=a.mean(),
                        gain=(a - b).mean(),
                        **stats(t["frame"].loc[k], a - b),
                    )
                    if task not in ("trade", "separate", "nll"):
                        rc.update(correct=(k & yes & correct).sum(), old=(k & yes & old).sum())
                    rows.append(rc)
                    if (
                        task in ("path", "given_first")
                        and scope == "all"
                        and horizon == "full"
                        and (ref == "static" or split == "strict")
                    ):
                        print(
                            "score",
                            split,
                            ref,
                            task,
                            k.sum(),
                            rc["correct"],
                            rc["old"],
                            *[round(rc[key], 7) for key in ("base", "score", "gain", "series_low", "series_high")],
                            flush=True,
                        )


def activated(t, out, split, rows):
    # A separate replay read. Use only a precomputed row of probabilities
    # selected by the actual equalizer when this first kill occurs.
    use = np.flatnonzero(out["held"] & t["tie"])
    now = t["tick"][use] + t["first"][use]
    groups = t["group"][use]
    stable = np.lexsort((t["j"][use], t["i"][use], -t["tick"][use], now, groups))
    keys = np.stack((groups, now), axis=1)
    ordered = stable[np.unique(keys[stable], axis=0, return_index=True)[1]]
    idx = use[ordered]
    df = t["frame"].iloc[idx]
    group = groups[ordered]
    tick = now[ordered]
    grid = np.full((len(t["r"]), 25), -1)
    grid[t["q"], t["pair"]] = np.arange(len(t["q"]))
    h = grid[idx, t["ev"][idx]]
    assert (h >= 0).all()
    label = t["hw"][idx]
    yes = t["both"][idx]
    delay = t["second"][idx] - t["first"][idx]
    assert (delay[yes] > 0).all()
    probs = {key: out["response"][h, None] * mat[h] for key, mat in out["second"].items()}
    actual, correct = loss(probs["motion"], yes, label)
    for key, p in probs.items():
        if key == "motion":
            continue
        ref, older = loss(p, yes, label)
        rows.append(
            dict(
                task="activated",
                scope="pair",
                split=split,
                model="motion",
                ref=key,
                n=len(idx),
                events=yes.sum(),
                base=ref.mean(),
                score=actual.mean(),
                gain=(ref - actual).mean(),
                correct=correct.sum(),
                old=older.sum(),
                **stats(df, ref - actual),
            )
        )
    for model in ("static", "motion"):
        p = probs[model]
        confidence = p.max(1)
        top = p.argmax(1)
        hit = yes & (top == label)
        for cut in [0.10, 0.15, 0.2, 0.25, 0.30, 0.4, 0.5]:
            ids = np.flatnonzero(confidence >= cut)
            if not len(ids):
                continue
            order = ids[np.lexsort((tick[ids], group[ids]))]
            sel = order[np.unique(group[order], return_index=True)[1]]
            right = sel[hit[sel]]
            rows.append(
                dict(
                    task="activated_call",
                    split=split,
                    scope="pair",
                    model=model,
                    threshold=cut,
                    n=len(sel),
                    events=len(right),
                    false=len(sel) - len(right),
                    forecast=confidence[sel].mean(),
                    rate=hit[sel].mean(),
                    trades=t["reply"][idx[right]].sum(),
                    late=(delay[right] >= 64).sum(),
                    lead=delay[right].mean() / 64 if len(right) else np.nan,
                    wins=t["won"][idx[right]].sum(),
                    no_chain=(~yes[sel]).sum(),
                )
            )

    for level in [0.10, 0.20, 0.30, 0.40, 0.50]:
        best = np.maximum(probs["static"].max(1), probs["motion"].max(1))
        ids = np.flatnonzero(best >= level)
        if not len(ids):
            continue
        order = ids[np.lexsort((tick[ids], group[ids]))]
        sel = order[np.unique(group[order], return_index=True)[1]]
        for model in ("static", "motion"):
            p = probs[model]
            confidence = p.max(1)
            hit = yes & (p.argmax(1) == label)
            right = sel[hit[sel]]
            rows.append(
                dict(
                    task="activated_match",
                    split=split,
                    scope="pair",
                    model=model,
                    threshold=level,
                    n=len(sel),
                    events=len(right),
                    false=len(sel) - len(right),
                    forecast=confidence[sel].mean(),
                    rate=hit[sel].mean(),
                    trades=t["reply"][idx[right]].sum(),
                    late=(delay[right] >= 64).sum(),
                    lead=delay[right].mean() / 64 if len(right) else np.nan,
                    wins=t["won"][idx[right]].sum(),
                    no_chain=(~yes[sel]).sum(),
                )
            )


def spread(t, out, law, split, rows):
    # Non-overlap by identities alone need not mean physically remote.
    # A remote chain requires every cross-encounter distance over 800
    # units at the forecast tick. No later observed coordinates.
    q = t["q"]
    h = t["H"][q]
    w = t["W"][q]
    e = t["ee"][:, None]
    v = t["vv"][:, None]
    near = t["near"]
    far = np.maximum.reduce([near[q[:, None], j, k] for j, k in [(e, h), (e, w), (v, h), (v, w)]]) < np.exp(-800 / 550)
    mask = np.zeros_like(law["motion"], bool)
    mask[q, t["pair"]] = far & t["after"]
    assert not (mask & TRADE).any()
    observed = mask[np.arange(len(mask)), t["ev"], t["hw"]] & t["both"]
    m = out["held"]
    f = out["mass"]["motion"]

    def dist(p):
        return f * (p * mask).sum((1, 2))

    risk = dist(law["motion"])
    for key in ("static", "independent"):
        ref = dist(law[key])
        a = ((ref - observed) ** 2)[m]
        b = ((risk - observed) ** 2)[m]
        rows.append(
            dict(
                task="remote",
                scope="all",
                split=split,
                model="motion",
                ref=key,
                n=m.sum(),
                events=observed[m].sum(),
                wins=t["won"][observed & m].sum(),
                rate=observed[m].mean(),
                forecast=risk[m].mean(),
                base=a.mean(),
                score=b.mean(),
                gain=(a - b).mean(),
                **stats(t["frame"].loc[m], a - b),
            )
        )
    if split == "strict":
        good = np.flatnonzero(m & observed)
        if len(good):
            k = good[np.argmax(risk[good])]
            f = t["frame"].iloc[k]
            print(
                "remote",
                f.demo,
                f["round"],
                t["r"][k],
                t["tick"][k],
                f.seconds,
                slot(t["i"][k]),
                slot(t["j"][k]),
                t["dmg"][k],
                round(risk[k], 4),
                t["first"][k],
                slot(t["src"][k]),
                slot(t["dst"][k]),
                t["second"][k],
                slot(t["who"][k]),
                slot(t["lost"][k]),
                t["won"][k],
                flush=True,
            )


def alert(t, out, law, split, rows):
    held = out["held"]
    first = t["first"]
    second = t["second"]
    group = t["group"]
    truth = 25 * t["ev"] + t["hw"]
    real = t["both"]
    n = len(first)
    role = t["reply"].astype(bool)

    def choose(q, cut):
        ids = np.flatnonzero(held & (q >= cut))
        order = ids[np.lexsort((t["j"][ids], t["i"][ids], -q[ids], t["tick"][ids], group[ids]))]
        return order[np.unique(group[order], return_index=True)[1]]

    def views(key, horizon):
        p = law[key]
        m = out["mass"][("late_" if horizon == "late" else "") + ("static" if key == "base" else "motion")]
        q = p * m[:, None, None]
        path = q.reshape(n, -1)
        trade = (q * TRADE).sum((1, 2))
        actors = q.reshape(n, 5, 5, 5, 5).sum((2, 4)).reshape(n, 25)
        pair = t["ev"] // 5 * 5 + t["hw"] // 5
        yes = real & ((second >= 64) if horizon == "late" else True)
        return {
            "path": (path.max(1), yes & (path.argmax(1) == truth), path.argmax(1)),
            "actors": (actors.max(1), yes & (actors.argmax(1) == pair), actors.argmax(1)),
            "trade": (trade, yes & role, None),
            "separate": (m - trade, yes & ~role, None),
        }

    for horizon in ("full", "late"):
        cache = {key: views(key, horizon) for key in ("base", "static", "motion")}
        for scope in cache["motion"]:
            if horizon == "late" and scope not in ("path", "actors"):
                continue
            shared = np.maximum(cache["motion"][scope][0], cache["base"][scope][0])
            cut = 0.1 if horizon == "full" else 0.05
            matched = choose(shared, cut)
            for key, pool in cache.items():
                q, good, actor = pool[scope]
                if split == "strict" and scope in ("path", "actors"):
                    index = np.digitize(q, [0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30])
                    for k in np.unique(index):
                        ids = held & (index == k)
                        rows.append(
                            dict(
                                task="calibration",
                                scope=scope,
                                horizon=horizon,
                                split=split,
                                model=key,
                                n=ids.sum(),
                                threshold=[0, 0.01, 0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.30][k],
                                events=good[ids].sum(),
                                rate=good[ids].mean(),
                                forecast=q[ids].mean(),
                            )
                        )
                peak = np.zeros(group.max() + 1)
                np.maximum.at(peak, group[held], q[held])
                level = np.sort(peak)[-100]
                calls = [("volume100", level, choose(q, level)), ("matched", cut, matched)]
                if split == "strict":
                    calls += [("alert", c, choose(q, c)) for c in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)]
                for task, level, ids in calls:
                    if not len(ids):
                        continue
                    right = ids[good[ids]]
                    detail = dict(
                        task=task,
                        scope=scope,
                        horizon=horizon,
                        split=split,
                        model=key,
                        threshold=level,
                        n=len(ids),
                        events=len(right),
                        false=len(ids) - len(right),
                        rate=good[ids].mean(),
                        forecast=q[ids].mean(),
                        trades=role[right].sum(),
                        separate=(~role[right]).sum(),
                        wins=t["won"][right].sum(),
                        first_lead=first[right].mean() / 64 if len(right) else np.nan,
                        lead=second[right].mean() / 64 if len(right) else np.nan,
                        both_late=(first[right] >= 64).sum(),
                        late=(second[right] >= 64).sum(),
                        no_chain=(~real[ids]).sum(),
                        other_chain=(real[ids] & ~good[ids]).sum(),
                    )
                    if scope == "path":
                        hit_first = t["tie"][ids] & (actor[ids] // 25 == t["ev"][ids])
                        hit_last = (t["result"][ids] == 2) & (t["who"][ids] >= 0) & (actor[ids] % 25 == t["hw"][ids])
                        detail.update(
                            equalizer_hit=hit_first.sum(),
                            regain_hit=hit_last.sum(),
                            predicted_trade=TRADE.ravel()[actor[ids]].sum(),
                        )
                    rows.append(detail)
                    if (
                        scope == "path"
                        and split == "strict"
                        and task == "volume100"
                        and horizon == "full"
                        and key == "motion"
                    ):
                        rank = ids[np.argsort(-q[ids])]
                        for label, mask in [
                            ("trade", good & role & (second >= 64)),
                            ("separate", good & ~role),
                            ("early", good & (first >= 64)),
                            ("miss", ~good & real),
                            ("absent", ~real),
                        ]:
                            keep = rank[mask[rank]]
                            if len(keep):
                                k = keep[0]
                                rec = t["frame"].iloc[k]
                                requested = (actor[k] // 25, actor[k] % 25)
                                args = [
                                    t[z][k, id_]
                                    for z, id_ in zip(("E", "V", "H", "W"), np.repeat(requested, 2), strict=True)
                                ]
                                print(
                                    "example",
                                    label,
                                    rec.demo,
                                    rec["round"],
                                    t["r"][k],
                                    t["tick"][k],
                                    rec.seconds,
                                    slot(t["i"][k]),
                                    slot(t["j"][k]),
                                    t["dmg"][k],
                                    "call",
                                    *[slot(j) for j in args],
                                    round(q[k], 4),
                                    "base",
                                    round(law["base"][k, requested[0], requested[1]] * out["mass"]["static"][k], 4),
                                    "actual",
                                    first[k],
                                    slot(t["src"][k]),
                                    slot(t["dst"][k]),
                                    second[k],
                                    slot(t["who"][k]),
                                    slot(t["lost"][k]),
                                    "won",
                                    t["won"][k],
                                    flush=True,
                                )


def main():
    t = cohort()
    outcomes(t)
    fields = prepare(t)
    forecasts = forecast(t, fields)
    rows = []
    for split, out in forecasts.items():
        law = combine(t, out)
        scores(t, out, law, split, rows)
        alert(t, out, law, split, rows)
        activated(t, out, split, rows)
        spread(t, out, law, split, rows)
        for k, scope in enumerate(("separate", "trade")):
            use = t["both"] & out["held"] & (t["reply"] == k)
            rows.append(
                dict(
                    task="observed",
                    scope=scope,
                    split=split,
                    n=use.sum(),
                    wins=t["won"][use].sum(),
                    rate=t["won"][use].mean(),
                    first_lead=t["first"][use].mean() / 64,
                    lead=t["second"][use].mean() / 64,
                    both_late=(t["first"][use] >= 64).sum(),
                    late=(t["second"][use] >= 64).sum(),
                    original_shooter=(t["i"][use] == t["src"][use]).sum(),
                    original_victim=(t["j"][use] == t["dst"][use]).sum(),
                    self=(t["who"][use] == t["j"][use]).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "topazcue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
