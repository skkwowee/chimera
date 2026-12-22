"""Crocidolite. First nonlethal help hit and time to interruption.

Spectator replay, development only. From Lepidocrocite's 2076 chances
take the first per round and ordered K H R trio. For each helper H
hitting opponent R within 1..127 ticks after teammate K's gun kill,
choose earliest hit then earliest qualifying kill before checking
pose availability. Use all injury records for that choice. Require
all three alive through impact, with usable pose as in Lepidocrocite.
No future length requirement. Keep different trios in one round.
First scores the earliest qualified trio each round. Fresh requires
no gun report from H in the 32 ticks before H fires on the hit tick.
Quiet intersects the earlier Akaganeite task.

From the next tick through K's kill +128 ticks or round end, predict
which of H or K gun-kills R first or whether either dies first. Other
includes ties, a different R death and no resolution. Timed scores
split each of those three events into +1..8, +9..16 and later, giving
ten mutually exclusive results. Race pools time into four outcomes.
Next H fire, repeat gun damage by H to R, and incoming gun damage
to either teammate are through +8 and stop at resolution inclusive.
No claims of hearing or actual perception, intent or causal effects.

Activity and Angles refit Lepidocrocite's resources and history, then
joint geometry. Kit adds injury weapon categories (AWP, rifle, pistol)
and recency for the latest untied damage each caused in 128 ticks.
The H event also supplies headshot and reported HP. Audit against
Lepidocrocite's damage roll-forward. Remaining HP can differ by up to
two points. Keep original baseline. Use event HP where matched for
new terms. Budget adds aim and strides from -17 and -1 tick poses
(or original latest two poses for ambiguous impacts), repeated hits
needed at the current damage amount and six ticks per shot. Divide
headshot damage by four for a body proxy. These are heuristics.
Trigger adds recent shot intervals, recent step reports, pressure
and burst features. Missing steps treated as no report. Wrong_taps
swaps H and K reports in these added features. Other_gun replaces only H’s weapon
class with K’s, retaining K’s own class. No input from after the hit tick.

Ridge logistic stages forecast conversion, identity given conversion,
interruption given no conversion, then two sequential conditional
time splits for each event. All_hits trains Angles on all impacts.
Chain replaces the All_hits chance of H finishing by +8. Multiply
Trigger forecasts of another shot and a repeat hit given another
shot by a compact forecast of lethality given a repeat hit trained
on all impacts. Rescale remaining branches in their old proportions.
One_gate uses a direct repeat-hit model. All_chain uses All_hits for
the first two gates. Price forecasts round victory conditioned on
observed conversion or interruption in training, then marginalizes
over held predictions. Stage instead prices the early H fire and hit
states. Direct uses Trigger outright, Simple resources, Oracle actual
resolution. All scores compare the same held trios.

Strict excludes teams, event and map. Teams allows map. Maps excludes
map alone. Positive Brier differences favor second. Intervals use
10,000 whole-series resamples keeping predictions fixed. Exploratory
overlapping analyses. Alarms use first crossing per round then highest
probability, median lead in seconds on correct calls. Examples selected
after scoring, for spectator review only.
"""

import numpy as np
import pandas as pd
from lepidocrocitecue16 import (
    OUT,
    binary,
    broad,
    degrees,
    design,
    expit,
    features,
    groups,
    key,
    logistic,
    outcomes,
    slot,
    summarize,
    window,
)


def first_trio(z, e):
    # Reconstruct the first gun wound to each R by H after any gun kill
    # by K, even if earlier wounds lack a pose in the modeling cohort.
    _, _, p, q, g, b, _ = e.T
    kills = e[(p >= 0) & (q >= 0) & (p // 5 != q // 5) & (g == 1) & (b == 1)]
    i, ev = window(e, kills[:, 0], kills[:, 1], 127)
    k = kills[i, 2]
    start = kills[i, 1]
    r, t, h, target, gun, kind, dmg = ev.T
    good = (
        (gun == 1)
        & (kind == 0)
        & (dmg > 0)
        & (h >= 0)
        & (target >= 0)
        & (k != h)
        & (k // 5 == h // 5)
        & (target // 5 != k // 5)
    )
    s = np.flatnonzero(good)
    order = s[np.lexsort((start[s], t[s]))]

    def pick(*cols):
        return order[np.unique(np.column_stack(cols)[order], axis=0, return_index=True)[1]]

    def idx(v):
        return key(r[v], start[v], k[v], h[v], target[v], t[v])

    marks = key(*(z[f] for f in ("r", "start", "k", "h", "target", "t")))
    trio = marks.isin(idx(pick(r, k, h, target)))
    perkill = marks.isin(idx(pick(r, k, h, target, start)))
    assert (perkill[trio]).all()
    z.update(trio=trio, perkill=perkill, deadline=z["start"] + 128 - z["t"])
    print("first", trio.sum(), "quiet", (trio & (z["w"] > 0)).sum(), "per kill", perkill.sum(), flush=True)


def records(z, e):
    r, t, k, h, target = (z[f] for f in ("r", "t", "k", "h", "target"))
    n = len(r)
    u = np.arange(n)
    seconds = z["frame"].seconds.to_numpy()
    now = np.rint(64 * seconds).astype(int) + z["lag"]
    i, ev = window(e, r, t - 128, 128)
    _, moment, src, dst, g, b, dmg = ev.T
    age = t[i] - moment
    # Do not load the future outcome columns of alltrain.
    with np.load(OUT / "alltrain-local.npz") as data:
        pool = pd.MultiIndex.from_arrays([data[x] for x in ("r", "tick", "i", "j")])
        poses = data["pose"]
    sev = np.load(OUT / "allseverity-local.npy")
    assert len(pool) == len(sev)
    hit = (g == 1) & (b == 0) & (dmg > 0) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    selected = np.flatnonzero(hit)
    actor = src[selected]
    m = i[selected]
    v = pool.get_indexer(pd.MultiIndex.from_arrays([r[m], now[m] - age[selected], actor, dst[selected]]))
    take = v >= 0
    rec = np.full((n, 10), -1)
    # Event order is chronological within each sample, explicitly retain
    # the last untied firearm injury inflicted by each player.
    last = np.full((n, 10), -1)
    np.maximum.at(last, (m[take], actor[take]), np.flatnonzero(take))
    known = last >= 0
    rec[known] = v[last[known]]
    at = pool.get_indexer(pd.MultiIndex.from_arrays([r, now, h, target]))
    has = at >= 0
    rec[u, h] = at
    known[u, h] = has
    own = sev[at[has]]
    print(
        "exact",
        has.sum(),
        "head",
        own[:, 2].sum(),
        "gun",
        own[:, 3:].sum(0),
        "hp discrepancy",
        (own[:, 0] != z["hp"][has]).sum(),
        flush=True,
    )
    diff = z["hp"][has] - own[:, 0]
    assert np.all((diff >= 0) & (diff <= 2))
    z["after"] = np.where(has, sev[at, 0], z["hp"])
    z["hp_delta"] = z["hp"] - z["after"]
    stamp = np.full((n, 10), 999)
    stamp[known] = age[selected[last[known]]]
    cls = np.where(known[:, :, None], sev[rec, 3:6], 0)
    dmg0 = np.where(known, sev[rec, 1], 0)
    head = known & (sev[rec, 2] == 1)
    # Fall back to the latest pose for simultaneous wounds.
    pos = z["x"].copy()
    old = z["old"].copy()
    pos[has, :, :5] = poses[at[has], 0, :, :5]
    old[has, :, :5] = poses[at[has], 1, :, :5]
    print("pre", np.sum(pos[u, h, 5] <= 0), "sampled", np.sum((z["lag"] == 0) & z["trio"]), flush=True)
    # Parse recent actor-level trigger histories.
    fired = (g == 1) & (b == 2) & (src >= 0)
    gun = np.zeros((n, 10, 128), bool)
    gun[i[fired], src[fired], age[fired]] = True
    recent = np.where(gun, np.arange(128), 999)
    last3 = np.sort(recent, axis=2)[:, :, :3]
    step = np.full_like(stamp, 999)
    sound = (b == 3) & (src >= 0)
    np.minimum.at(step, (i[sound], src[sound]), age[sound])
    fresh = (last3[u, h, 0] == 0) & (last3[u, h, 1] > 32)
    own = (src == h[i]) & (dst == target[i]) & hit & (age == 0)
    amount = np.bincount(i[own], dmg[own], minlength=n)
    assert (amount > 0).all()
    z.update(
        exact=has,
        head=head,
        weapon=cls,
        stamp=stamp,
        inflicted=dmg0,
        pos=pos,
        previous=old,
        step=step,
        shots=last3,
        fresh=fresh,
        amount=amount,
    )
    print(
        "h fired",
        np.unique(last3[u, h, 0], return_counts=True),
        "fresh",
        fresh[z["trio"]].sum(),
        "all",
        np.array([known[u, a].mean() for a in (h, k, target)]),
        flush=True,
    )


def events(z, e):
    r, t, k, h, target = (z[f] for f in ("r", "t", "k", "h", "target"))
    i, ev = window(e, r, t, np.minimum(8, z["deadline"]))
    _, tick, src, dst, g, b, dmg = ev.T
    dt = tick - t[i]
    valid = (g == 1) & (src >= 0) & (dt <= z["lead"][i])

    def first(mask):
        out = np.full(len(r), 999)
        np.minimum.at(out, i[mask], dt[mask])
        return out

    gun = valid & (b == 2)
    damage = valid & (b == 0) & (dmg > 0) & (dst >= 0) & (src // 5 != dst // 5)
    launch = first(gun & (src == h[i]))
    wound = first(damage & (src == h[i]) & (dst == target[i]))
    reply = first(damage & ((dst == h[i]) | (dst == k[i])))
    z.update(gun=launch, again=wound, reply=reply)
    assert (wound <= 8)[(z["state"] == 1) & (z["lead"] <= 8)].all()
    a = z["trio"]
    print(
        "8t H fires",
        np.unique(launch[a], return_counts=True),
        "same R",
        np.unique(wound[a], return_counts=True),
        "incoming",
        np.unique(reply[a], return_counts=True),
        "no fire",
        ((wound < 999) & (launch > wound)).sum(),
        flush=True,
    )
    print("finish", np.bincount(z["state"][a]), np.bincount(z["state"][a], z["win"][a]), flush=True)


def signals(z, forms):
    k, h, r, x, old, gun = (z[f] for f in ("k", "h", "target", "pos", "previous", "shots"))
    n = len(r)
    a = np.arange(n)
    aim = degrees(x)
    before = degrees(old)
    hp = z["after"]
    wound = z["amount"]
    head = z["head"][a, h]
    # Estimated body damage and nominal hit count. No item stats.
    amount = np.where(head, np.maximum(wound / 4, 1), wound)
    m = np.minimum(6, np.ceil(hp / amount))
    # State observed through the impact tick. Recoil or new action is unknown.
    weapons = z["weapon"]
    common = [z["exact"], hp / 100, z["fresh"], head]
    for actor in (h, k, r):
        common.extend([*weapons[a, actor].T, np.exp(-z["stamp"][a, actor] / 32)])
    common = np.column_stack(common)
    terms = [
        hp <= amount,
        hp <= 2 * amount,
        hp <= 3 * amount,
        m,
        np.exp(-z["deadline"] / 8),
        (z["deadline"] >= 6 * m),
        z["deadline"] <= 4,
    ]
    for actor, target in ((h, r), (r, h)):
        f = np.exp(-aim[a, actor, target] / 8)
        terms.extend(
            [
                f,
                np.exp(-before[a, actor, target] / 8),
                np.linalg.norm(x[a, actor, :3] - old[a, actor, :3], axis=1).clip(0, 80) / 64,
            ]
        )
    budget = np.column_stack(terms)

    def taps(tag):
        history = []
        for actor, target in ((h, r), (r, h), (k, r)):
            other = np.where(actor == h, k, np.where(actor == k, h, r)) if tag == "wrong" else actor
            q = gun[a, other]
            lag = q[:, 0]
            recent = (q[:, 1] - q[:, 0] <= 8) & (q[:, 1] < 999)
            onset = lag <= 8
            pressure = np.exp(-aim[a, actor, target] / 10)
            history.extend([onset & recent, pressure * onset, pressure * recent, np.exp(-z["step"][a, other] / 16)])
            if actor is h:
                history.extend(
                    [q[:, 1] <= 8, q[:, 2] <= 16, np.exp(-q[:, 1] / 16), np.exp(-q[:, 2] / 16), recent * (m <= 2)]
                )
            else:
                history.extend([lag <= 2, (lag >= 3) & (lag <= 7), recent * (lag <= 2)])
        return np.column_stack(history)

    kit = np.c_[forms["angles"], common]
    body = np.c_[kit, budget]
    forms.update(kit=kit, budget=body, trigger=np.c_[body, taps("now")], wrong_taps=np.c_[body, taps("wrong")])
    swap = common.copy()
    swap[:, 4:7] = common[:, 8:11]
    forms["other_gun"] = np.c_[forms["angles"], swap, budget, taps("now")]
    forms["lethal"] = np.c_[
        hp / 100,
        wound / 100,
        amount / 100,
        m,
        head,
        hp <= amount,
        hp <= 1.2 * amount,
        hp <= 2 * amount,
        np.exp(-np.abs(hp - amount) / 10),
        hp <= 22,
        hp <= 29,
        hp <= 35,
        weapons[a, h],
    ]
    z["need"] = m
    assert all(np.isfinite(v).all() for v in forms.values())


def labels(z):
    state = z["state"]
    interrupted = (state == 3) | (state == 4)
    grouped = np.c_[state == 1, state == 2, interrupted, ~(z["finish"] | interrupted)]
    when = np.column_stack([z["lead"] <= 8, (z["lead"] > 8) & (z["lead"] <= 16), z["lead"] > 16])
    law = np.c_[(grouped[:, :3, None] & when[:, None, :]).reshape(len(state), 9), grouped[:, 3]]
    assert (law.sum(1) == 1).all()
    return grouped, law


def split_mass(y, lag, x, tr, te):
    conv = y[:, 0] | y[:, 1]

    def one(mask, outcome):
        return binary(x, outcome, tr & mask, te, 56)

    p = binary(x, conv, tr, te, 56)
    q = one(conv, y[:, 1])
    b = one(~conv, y[:, 2])
    mass = np.c_[p * (1 - q), p * q, (1 - p) * b, (1 - p) * (1 - b)]
    pieces = []
    for j in range(3):
        early = one(y[:, j], lag <= 8)
        mid = one(y[:, j] & (lag > 8), lag <= 16)
        pieces.append(mass[:, j, None] * np.c_[early, (1 - early) * mid, (1 - early) * (1 - mid)])
    return np.column_stack([*pieces, mass[:, 3]])


def unpack(m):
    v = m[:, :9].reshape(len(m), 3, 3)
    return np.c_[v.sum(2), m[:, 9]]


def predict(z, forms, cv, wide):
    y, truth = labels(z)
    n = len(y)
    lead = z["lead"]
    win = z["win"]
    results = {}
    price = {}
    taps = {}
    again = z["again"] <= 8
    shot = z["gun"] <= 8
    reply = z["reply"] <= 8
    assert shot[again].all()
    flags = np.c_[z["finish"], y[:, 2]] * 4.0

    def save(store, name, idx, values):
        if name not in store:
            store[name] = np.full((n, *values.shape[1:]), np.nan)
        store[name][idx] = values

    for full, held in zip(*cv, strict=True):
        tr = full & z["trio"]
        te = held & z["trio"]
        if not te.any():
            continue
        core = design(forms["core"], tr)
        w = logistic(np.c_[core, flags][tr], win[tr], penalty=56)
        cost = expit((core[te] @ w[:-2])[:, None] + np.r_[w[-2], w[-2], w[-1], 0] * 4)
        save(price, "simple", te, binary(core, win, tr, te, 56))
        save(price, "oracle", te, (cost * y[te]).sum(1))
        for name in (
            ("activity", "angles", "kit", "budget", "wrong_taps", "other_gun", "trigger", "all_hits")
            if wide
            else ("activity", "angles", "kit", "trigger", "all_hits")
        ):
            mask = full if name == "all_hits" else tr
            x = design(forms["angles" if name == "all_hits" else name], mask)
            mass = split_mass(y, lead, x, mask, te)
            save(results, name, te, mass)
            save(price, name, te, (cost * unpack(mass)).sum(1))

            g = binary(x, shot, mask, te, 56)
            h = binary(x, again, mask & shot, te, 56)
            direct = binary(x, again, mask, te, 56)
            r = binary(x, reply, mask, te, 56)
            save(taps, name, te, np.c_[g, g * h, direct, r])
            if name == "all_hits":
                # Predict a decisive H hit by +8 from three gated events.
                # Preserve the same relative mass among all other outcomes.
                same = full & again
                lethal = design(forms["lethal"], same)
                q = binary(lethal, truth[:, 0], same, te, 12)
                for mod, early in (
                    ("chain", taps["trigger"][te, 1] * q),
                    ("one_gate", taps["trigger"][te, 2] * q),
                    ("all_chain", g * h * q),
                ):
                    revised = mass * ((1 - early) / (1 - mass[:, 0]).clip(1e-10))[:, None]
                    revised[:, 0] = early
                    assert np.allclose(revised.sum(1), 1)
                    save(results, mod, te, revised)
                    save(price, mod, te, (cost * unpack(revised)).sum(1))
            if name == "trigger":
                save(price, "direct", te, binary(x, win, tr, te, 56))
                # Conditional outcomes on the next discharge forecast.
                # Integrate over held scenarios, including the no-shot branch.
                gate = np.c_[1 - g, g * (1 - h), g * h]
                status = shot.astype(int) + again.astype(int)
                eye = np.eye(3)[status]
                joint = np.c_[core, eye * 4]
                rates = []
                for outcome in (z["finish"], y[:, 2], win):
                    coef = logistic(joint[tr], outcome[tr], penalty=56)
                    prof = expit((core[te] @ coef[:-3])[:, None] + coef[-3:] * 4)
                    rates.append((gate * prof).sum(1))
                save(taps, "stage", te, np.column_stack(rates))
                save(price, "stage", te, rates[-1])
    assert all(np.isfinite(v[z["trio"]]).all() for store in (price, results, taps) for v in store.values())
    return results, price, taps


def scopes(z):
    def first(sel):
        idx = np.flatnonzero(sel)
        order = np.lexsort((z["start"][idx], z["t"][idx], z["r"][idx]))
        q = idx[order]
        return q[np.unique(z["r"][q], return_index=True)[1]]

    t = z["trio"]
    return dict(
        trio=np.flatnonzero(t),
        first=first(t),
        fresh=np.flatnonzero(t & z["fresh"]),
        ongoing=np.flatnonzero(t & ~z["fresh"]),
        quiet=np.flatnonzero(t & (z["w"] > 0)),
    )


def metrics(y, m):
    def score(v):
        part = unpack(v)
        return np.c_[part[:, 0], part[:, 1], part[:, 2], part[:, 0] + part[:, 1], v[:, 0], v[:, 6], v[:, 6] + v[:, 7]]

    return np.c_[((y - m) ** 2).sum(1), ((unpack(y) - unpack(m)) ** 2).sum(1), (score(y) - score(m)) ** 2]


def report(z, val, split, rows):
    proba, price, taps = val
    y, laws = labels(z)
    goal = np.c_[z["gun"] <= 8, z["again"] <= 8, z["again"] <= 8, z["reply"] <= 8]
    scores = {name: metrics(laws, p) for name, p in proba.items()}
    labels_b = [
        "timed_sum",
        "race_sum",
        "helper",
        "killer",
        "interruption",
        "conversion",
        "helper8",
        "interrupt8",
        "interrupt16",
    ]
    early = ["shoot", "repeat", "repeat_direct", "incoming"]

    def get_cal(p):
        g = unpack(p)
        return np.c_[g[:, 0] + g[:, 1], g[:, 2], p[:, 0], p[:, 6], p[:, 6] + p[:, 7]]

    for scope, idx in scopes(z).items():
        sub = z["frame"].iloc[idx]
        if split != "strict" and scope not in ("trio", "first"):
            continue

        def emit(panel, design, keys, a, b, sub=sub, scope=scope, idx=idx):
            summarize(rows, sub, panel, split, scope, design, keys, a[idx], b[idx])

        for name in scores:
            if scope != "trio" and name not in ("activity", "angles", "trigger", "all_hits"):
                continue
            if name != "chain":
                cols = [0, 1, 4, 5, 6, 7, 8] if scope == "trio" else [0, 1, 6, 7]
                emit(
                    "brier",
                    name + "_vs_chain",
                    [labels_b[c] for c in cols],
                    scores[name][:, cols],
                    scores["chain"][:, cols],
                )
            if name != "trigger" and name in taps:
                emit("early", name + "_vs_trigger", early, (taps[name] - goal) ** 2, (taps["trigger"] - goal) ** 2)
                if name in ("angles", "activity"):
                    emit("brier", name + "_vs_trigger", labels_b, scores[name], scores["trigger"])
        g = taps["trigger"]
        emit("early", "direct_vs_chain", ["repeat"], (g[:, 2:3] - goal[:, 1:2]) ** 2, (g[:, 1:2] - goal[:, 1:2]) ** 2)
        for name in ("simple", "direct", "angles", "all_hits", "trigger", "stage", "oracle"):
            emit(
                "price",
                name + "_vs_chain",
                ["win"],
                ((price[name] - z["win"]) ** 2)[:, None],
                ((price["chain"] - z["win"]) ** 2)[:, None],
            )
        stage = taps["stage"][:, :2]
        chain = get_cal(proba["chain"])
        ref = get_cal(laws)
        emit(
            "stage",
            "stage_vs_chain",
            ["conversion", "interruption"],
            (stage - ref[:, :2]) ** 2,
            (chain[:, :2] - ref[:, :2]) ** 2,
        )
        if split != "strict":
            continue
        observed = np.c_[ref, goal, z["win"]]
        estimates = np.c_[chain, g, price["chain"]]
        emit(
            "calibration",
            "chain",
            ["conversion", "interruption", "helper8", "interrupt8", "interrupt16", *early, "win"],
            estimates,
            observed,
        )
        print(
            "summary",
            scope,
            len(idx),
            len(np.unique(z["r"][idx])),
            sub.series.nunique(),
            np.bincount(z["state"][idx]),
            "counts",
            observed[idx].sum(0),
            "pred",
            np.round(estimates[idx].mean(0), 4),
            "delta",
            np.unique(z["hp_delta"][idx], return_counts=True),
            flush=True,
        )
        if scope == "trio":
            for name, s in scores.items():
                print(
                    name,
                    np.round(s[idx].mean(0), 5),
                    "early",
                    np.round(((taps[name][idx] - goal[idx]) ** 2).mean(0), 5) if name in taps else "-",
                    flush=True,
                )
    if split == "strict":
        examples(z, rows, proba, price, taps)


def examples(z, rows, p, price, taps):
    y, truth = labels(z)
    ref = p["chain"]

    def one(i):
        f = z["frame"].iloc[i]
        print(
            "example",
            f.series,
            f.demo,
            f["round"],
            "ticks",
            z["start"][i],
            z["t"][i],
            "K H R",
            *(slot(z[tag][i]) for tag in ("k", "h", "target")),
            "fresh",
            z["fresh"][i],
            "hp",
            z["after"][i],
            "need",
            z["need"][i],
            "tap",
            np.round(taps["trigger"][i], 4),
            "base8",
            round(p["angles"][i, 0], 4),
            "chain",
            np.round(ref[i], 4),
            "actual state,lead,H shot,H hit,in",
            *[z[name][i] for name in ("state", "lead", "gun", "again", "reply")],
            "price",
            round(price["chain"][i], 4),
            "won",
            z["win"][i],
            flush=True,
        )

    for tag, prob, goal, lead, cut in (
        ("shoot", taps["trigger"][:, 0], z["gun"] <= 8, z["gun"], 0.85),
        ("repeat", taps["trigger"][:, 1], z["again"] <= 8, z["again"], 0.5),
        ("helper8", ref[:, 0], truth[:, 0], z["lead"], 0.25),
        ("interrupt16", ref[:, 6:8].sum(1), truth[:, 6:8].any(1), z["lead"], 0.20),
        ("conversion", ref[:, :6].sum(1), z["finish"], z["lead"], 0.65),
    ):
        pick = np.flatnonzero(z["trio"] & (prob >= cut))
        order = np.lexsort((-prob[pick], z["t"][pick], z["r"][pick]))
        q = pick[order]
        idx = q[np.unique(z["r"][q], return_index=True)[1]]
        pos = idx[goal[idx]]
        neg = idx[~goal[idx]]
        if not len(pos):
            continue
        dt = lead[pos]
        row = dict(
            panel="alarm",
            split="strict",
            scope="first_crossing",
            design="chain",
            endpoint=tag,
            n=len(idx),
            one=prob[idx].mean(),
            two=len(pos) / len(idx),
            hits=len(pos),
            errors=len(neg),
            threshold=cut,
            rounds=len(np.unique(z["r"][z["trio"]])),
            median_s=np.median(dt) / 64,
            lead16=(dt >= 16).sum(),
        )
        rows.append(row)
        print("alarm", row, flush=True)
        if tag in ("helper8", "interrupt16", "conversion"):
            for subset in (pos, neg):
                if len(subset):
                    one(subset[np.argmax(prob[subset])])


def main():
    d, e, z = broad()
    outcomes(z, e)
    first_trio(z, e)
    forms = features(z, e)
    records(z, e)
    events(z, e)
    signals(z, forms)
    rows = []
    for split, cv in groups(d, z):
        val = predict(z, forms, cv, split == "strict")
        report(z, val, split, rows)
        print("completed", split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocidolitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
