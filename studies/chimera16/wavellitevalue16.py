"""Wavellite. Which opponent gets engaged by a fresh killer's teammate?

Primary fixed before scoring. At ongoing opposing gun kills having
a living killer, rival and additional ally, select the top rival by
projected and current angular threat toward the killer, plus proximity.
Forecast if the first opposing firearm HP event involving that rival
in ticks +1..128 is an ally hitting the rival. A hit by the killer,
any hit dealt by the rival, ties across distinct edges, short rounds
without a qualifying event and silence are all misses. The killer
can die to another player in the meantime. No causal rescue,
communication, intended targeting or perception can be inferred.

Strict held development Brier compares Cover against Near. Both have
the actual killer-rival encounter including probable openings, team
counts, clock and ally proximity. Cover adds current aim, estimated
lines, smoke, flash, readiness, relative movement and recent fire and
step messages on potential assisting links. Old uses those links
at -16 ticks but current event history and roster. Other refits
against a different surviving rival's cover when available.

For the winner, price the training-only association of this event
with a win after accounting for direct controls. Apply half the
predicted change from Near to Cover as a logit adjustment to held
Orchid Chain, with no forecast used in training. Hold clocks without
an available ally unchanged. First uses the first active kill each
round. Fixed-forecast paired series bootstrap. Development refits
share observations. All other tests exploratory.

Static uses only the current Cover links plus Near. Race factors
any unique contact, the rival receiving HP, then a teammate causing
that damage. Delayed requires 32..128 ticks instead of 1..128.
Factor multiplies the probability of no earlier HP by delayed response
conditional on reaching that time without an HP event involving the
rival. An early tie is still an early HP event. Late multiplies Race
by forecast timing conditional on an ally hitting first. Training
subsets condition on these outcomes, held forecasts do not.

Role assigns normalized probabilities across living allies using
a training-only conditional logit given an ally response. Stance
uses geometry, Dist proximity to both endpoints. Wrong cycles roles
among living teammates. Name scores use summed Brier across all
possible ally names plus none, holding Race fixed for All and Factor
for Delayed. Given scores attribution only on actual responses.
Nearest is a hard distance rule for top-name counts. Cases include
single-candidate clocks. Multiple is a given-response diagnostic
with two or more available allies. Signaled further requires the
rival to have a recent step or gunfire message. Each call takes the first eligible
threshold crossing per round and model. Lead is median ticks among
correct predictions. Killer_alive and Both_alive record no logged
death by +128 or round end, Fresh means no firearm discharge in
the preceding 32 ticks through the kill by that correct responder.

Cue tests recent rival step or gunfire messages (-32..-17 ticks)
with ally orientation change over the last 16 ticks and radial
movement. Use current distance weighting, a nominal 1100-unit
step range and whether the ally lacked a possible view at -16.
Shift uses -48..-33, Substitute uses another living rival where
possible. These are crude retrospective proxies, with no inference
of audibility. Missing step data count as no recorded messages.
"""

import numpy as np
import pandas as pd
from orchidvalue16 import OUT, design, evaluate, first, fit, intercept, observed, panel, predictors, read, rotate
from scipy.optimize import minimize
from scipy.special import expit, logit, logsumexp, softmax
from tidetail16 import intervals


def labels(z, b, eligible):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(b)
    lead = np.full(n, 129)
    responder = np.full(n, -1)
    state = np.zeros(n, int)
    alive = np.ones((n, 10), bool)
    duel = np.full(n, 129)
    progress = np.zeros((n, 10, 3))
    sound = np.zeros((n, 10, 4))
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for k in np.flatnonzero(eligible):
        h = z["i"][k]
        t = b[k]
        _, tick, i, j, gun, kind, amt = events[lo[k] : hi[k]].T
        dt = tick - z["tick"][k]
        known = (i >= 0) & (j >= 0) & (i // 5 != j // 5)
        hp = known & (kind == 0) & (gun > 0) & (amt > 0)
        later = (dt > 0) & (dt <= 128)
        prior = (dt > -32) & (dt <= 0)
        for code, mask in enumerate([(kind == 2) & (gun > 0), (kind == 3)]):
            for window in range(2):
                good = mask & (i >= 0) & (dt >= -32 - 16 * window) & (dt < -16 - 16 * window)
                sound[k, i[good], 2 * window + code] = 1
        progress[k, i[prior & hp & (j == t)], 0] = 1
        progress[k, j[prior & hp & (i == t)], 1] = 1
        progress[k, i[prior & (kind == 2) & (gun > 0) & (i >= 0)], 2] = 1
        alive[k, j[(kind == 1) & (j >= 0) & later]] = False
        race = hp & later & ((i == t) | (j == t))
        duel[k] = dt[race & ((i == h) | (j == h))].min(initial=129)
        lead[k] = dt[race].min(initial=129)
        pairs = np.unique((10 * i + j)[race & (dt == lead[k])])
        if len(pairs) == 1:
            shooter, victim = divmod(pairs[0], 10)
            state[k] = (1 if shooter != h else 2) if victim == t else (3 if victim == h else 4)
            responder[k] = shooter if victim == t else victim
    return dict(
        y=(state == 1), state=state, lead=lead, alive=alive, duel=duel, who=responder, progress=progress, sound=sound
    )


def prepare(z):
    x = z["x"][:, 1]
    row = np.arange(len(x))
    h = z["i"]
    hero = row, h
    g = z["geom"][:, 1]
    nav = z["nav"]
    live = x[:, :, 5] > 0
    mates = live & (~z["ok"]) & (np.arange(10) != h[:, None])
    threat = nav[:, :, 4] + g[row, :, h, 6] + 0.12 * g[row, :, h, 0]
    b = np.where(z["ok"], threat, -1).argmax(1)
    focus = row, b
    eligible = z["active"] & mates.any(1)
    target = labels(z, b, eligible)
    assert mates[row[target["y"]], target["who"][target["y"]]].all()
    p = z["pulse"][:, 0]
    full = target["progress"]
    active = x[:, :, 8] > 0
    paired = np.c_[
        h < 5,
        z["seconds"],
        z["plant"],
        mates.sum(1),
        z["ok"].sum(1),
        x[hero][:, [5, 7, 8, 9, 14]],
        x[focus][:, [5, 7, 8, 9, 14]],
        nav[focus],
        g[row, b, h],
        g[row, h, b],
        p[focus][:, [0, 2, 3, 5, 6, 7, 8]],
        p[hero][:, [0, 3, 6]],
    ]

    def peak(a):
        return np.where(mates, a, 0).max(1)

    def total(a):
        return (a * mates).sum(1)

    rel = g[row, :, b, 0]
    dist = g[row, :, h, 0]
    near = np.c_[
        paired,
        peak(rel),
        peak(dist),
        total(rel),
        total(dist),
        peak(rel * dist),
        total(p[:, :, 0]),
        total(p[:, :, 3]),
        total(x[:, :, 5] / 100),
        total(x[:, :, 7] / 5000),
        total(active),
    ]

    def links(t, at):
        cur = z["x"][:, at]
        v = z["geom"][:, at]
        own = v[row, :, t]
        rev = v[row, t]
        ready = (z["weapon"][:, at] != "") & (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] <= 0)
        toward = own[:, :, 6] * ready
        direct = own[:, :, 0] * own[:, :, 4]
        axis = cur[:, :, :3] - cur[row, t, None, :3]
        axis /= np.linalg.norm(axis, axis=2, keepdims=True).clip(min=1)
        flank = 1 - (axis * axis[hero][:, None, :]).sum(2)
        risk = rev[:, :, 6]
        now = np.c_[
            peak(own[:, :, 1]),
            peak(own[:, :, 2]),
            peak(own[:, :, 3]),
            peak(own[:, :, 4]),
            peak(own[:, :, 5]),
            peak(own[:, :, 6]),
            peak(rev[:, :, 3]),
            peak(risk),
            peak(toward),
            peak(direct),
            peak(toward * (1 - risk)),
            peak(toward * flank),
            peak(toward * p[:, :, 0]),
            peak(direct * p[:, :, 3]),
            total(toward),
            total(direct),
        ]
        return now

    older = links(b, 0)
    active = links(b, 1)
    wrong = links(rotate(live)[focus], 1)
    delta = x[:, :, :3] - z["x"][:, 0, :, :3]
    relvec = x[row, b, None, :3] - x[:, :, :3]
    axis = relvec / np.linalg.norm(relvec, axis=2, keepdims=True).clip(min=1)
    speed = (delta * axis).sum(2).clip(-65, 65)
    now = np.c_[peak(speed * rel), peak(-speed * rel), peak(rel * p[:, :, 0]), peak(rel * p[:, :, 3])]
    history = np.c_[peak(full[:, :, 0]), peak(full[:, :, 1])]
    designs = dict(
        near=near,
        old=np.c_[near, older],
        other=np.c_[near, wrong],
        static=np.c_[near, active],
        cover=np.c_[near, active, older, now, history],
    )
    return dict(
        **target,
        eligible=eligible,
        b=b,
        mates=mates,
        designs=designs,
        prior=(history.max(1) > 0),
        threat=threat[focus],
        seen=g[row, b, h, 3] > 0,
    )


def assignment_inputs(z, d):
    c = np.arange(len(d["b"]))
    h = z["i"]
    b = d["b"]
    g = z["geom"][:, 1]
    old = z["geom"][:, 0]
    x = z["x"][:, 1]
    p = z["pulse"][:, 0]
    ready = (z["weapon"][:, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    direct = g[c, :, b]
    back = g[c, b]
    before = old[c, :, b]
    now = g[c, :, b, 0]
    sep = g[c, :, h, 0]
    dist = np.stack([now, sep, now * sep], 2)
    fire = np.stack(
        [
            ready,
            x[:, :, 5] / 100,
            x[:, :, 7] / 5000,
            p[:, :, 0],
            p[:, :, 3],
            p[:, :, 5],
            p[:, :, 6],
            d["progress"][:, :, 0],
            d["progress"][:, :, 1],
        ],
        2,
    )
    stance = np.concatenate([dist, direct[:, :, 1:], back[:, :, [3, 4, 6]]], 2)
    delta = x[:, :, :3] - z["x"][:, 0, :, :3]
    rel = x[c, b, None, :3] - x[:, :, :3]
    axis = rel / np.linalg.norm(rel, axis=2, keepdims=True).clip(min=1)
    radial = ((axis * delta).sum(2) / 64).clip(-1, 1)
    movement = np.stack(
        [
            radial,
            radial * now,
            direct[:, :, 4] - before[:, :, 4],
            direct[:, :, 6] - before[:, :, 6],
            ready * direct[:, :, 6],
        ],
        2,
    )
    role = np.concatenate([stance, fire, movement], 2)

    def add(t, offset):
        cue = d["sound"][c, t, offset : offset + 2]
        strength = cue[:, None, :] * np.stack([now, now >= np.exp(-1100 / 650)], 2)
        turn = direct[:, :, 4] - before[:, :, 4]
        a = np.stack([np.ones_like(radial), radial, turn, turn * (1 - before[:, :, 3])], 2)
        return np.concatenate([role, (strength[:, :, :, None] * a[:, :, None, :]).reshape(len(x), 10, -1)], 2)

    other = rotate(x[:, :, 5] > 0)[c, b]
    return dict(dist=dist, stance=stance, role=role, cue=add(b, 0), shift=add(b, 2), substitute=add(other, 0))


def choose(features, mates, u, v, who):
    raw = features[u]
    ok = mates[u]
    m = raw[ok]
    sd = m.std(0).clip(0.06)
    mu = m.mean(0)
    a = ((raw - mu) / sd).clip(-5, 5)
    b = ((features[v] - mu) / sd).clip(-5, 5)
    target = who[u]
    y = (np.arange(10) == target[:, None]).astype(float)

    def fn(beta):
        score = np.where(ok, a @ beta, -1e8)
        prob = softmax(score, axis=1)
        loss = (logsumexp(score, axis=1) - score[np.arange(len(a)), target]).sum() + 20 * (beta @ beta)
        grad = (a * (prob - y)[:, :, None]).sum((0, 1)) + 40 * beta
        return loss, grad

    model = minimize(fn, np.zeros(a.shape[2]), jac=True, method="L-BFGS-B")
    assert model.success
    return softmax(np.where(mates[v], b @ model.x, -1e8), axis=1)


def names(z, d, s, ix, tests, bank, rows):
    feat = assignment_inputs(z, d)
    probs = {k: np.zeros((len(ix), 10)) for k in feat}
    ok = d["eligible"]
    delayed = d["y"] & (d["lead"] >= 32)
    hazards = {k: np.zeros(len(ix)) for k in ["direct", "near", "factor", "late"]}
    for train, test in zip(z["train"][s], tests, strict=True):
        keep = test[ix] & ok[ix]
        if not keep.any():
            continue
        v = ix[keep]
        u = train & ok
        for key, raw in feat.items():
            probs[key][keep] = choose(raw, d["mates"], u & d["y"], v, d["who"])
        for key in ["near", "cover"]:
            a = intercept(design(d["designs"][key], u))
            quiet = d["lead"] >= 32
            silent = expit(a[v] @ fit(a[u], quiet[u].astype(float), 80))
            second = expit(a[v] @ fit(a[u & quiet], delayed[u & quiet].astype(float), 80))
            hazards["factor" if key == "cover" else "near"][keep] = silent * second
            if key == "cover":
                hazards["direct"][keep] = expit(a[v] @ fit(a[u], delayed[u].astype(float), 80))
                hazards["late"][keep] = bank["race"][keep] * expit(
                    a[v] @ fit(a[u & d["y"]], quiet[u & d["y"]].astype(float), 80)
                )
    q = np.flatnonzero(ok[ix])
    f = z["frame"].iloc[ix[q]].reset_index(drop=True)
    evaluate(
        rows,
        s,
        "kill",
        "all",
        f,
        delayed[ix[q]].astype(float),
        {k: v[q] for k, v in hazards.items()},
        [("near", "factor"), ("direct", "factor"), ("factor", "late")],
        np.ones(len(q)),
        task="delayed",
    )
    who = d["who"][ix]
    valid = d["mates"][ix]
    actual = who[:, None] == np.arange(10)
    rotate_idx = rotate(valid)
    probs["wrong"] = np.take_along_axis(probs["role"], rotate_idx, axis=1) * valid
    probs["rank"] = np.eye(10)[np.where(valid, feat["dist"][ix, :, 0], -1).argmax(1)]
    focus_signal = d["sound"][ix, d["b"][ix], :2].max(1) > 0
    for label, truth, weights in [
        ("signaled", d["y"][ix] & focus_signal & (valid.sum(1) > 1), np.ones(len(ix))),
        ("all", d["y"][ix], bank["race"]),
        ("delayed", delayed[ix], hazards["factor"]),
        ("given", d["y"][ix], np.ones(len(ix))),
        ("multiple", d["y"][ix] & (valid.sum(1) > 1), np.ones(len(ix))),
    ]:
        sel = q[truth[q]] if label in ("given", "multiple", "signaled") else q
        if len(sel) < 10:
            continue
        f = z["frame"].iloc[ix[sel]].reset_index(drop=True)
        y = actual[sel] * truth[sel, None]
        score = {
            k: ((v[sel] * weights[sel, None] - y) ** 2).sum(1) + (truth[sel] - weights[sel]) ** 2
            for k, v in probs.items()
        }
        compare = ["dist", "stance", "wrong", "cue", "shift", "substitute"]
        diffs = np.column_stack([score[k] - score["role"] for k in compare])
        ci = intervals(f, np.ones(len(sel)) / len(sel), diffs)
        for m, k in enumerate(compare):
            rows.append(
                dict(
                    split=s,
                    policy="name",
                    scope=label,
                    task="which",
                    ref=k,
                    model="role",
                    n=len(sel),
                    base=score[k].mean(),
                    score=score["role"].mean(),
                    gain=diffs[:, m].mean(),
                    low=ci["series_low"][m],
                    high=ci["series_high"][m],
                    hit=(y[np.arange(len(sel)), probs["role"][sel].argmax(1)]).sum(),
                    nearest=(y[np.arange(len(sel)), probs["rank"][sel].argmax(1)]).sum(),
                    cases=truth[sel].sum(),
                )
            )
        if s == "strict":
            print(s, label, rows[-6], flush=True)
        if label in ("given", "multiple", "signaled") or s != "strict":
            continue
        for threshold in [0.10, 0.20, 0.40]:
            chance = weights * probs["role"].max(1)
            j = np.flatnonzero((chance >= threshold) & ok[ix])
            if not len(j):
                continue
            ids = ix[j]
            pos = j[first(z["r"][ids], z["tick"][ids], chance[j])]
            name = probs["role"][pos].argmax(1)
            hit = truth[pos] & (name == who[pos])
            lag = d["lead"][ix[pos]]
            records = dict(
                split=s,
                policy="call",
                scope=str(threshold),
                task="name_" + label,
                model="role",
                n=len(pos),
                hit=hit.sum(),
                nearest=(truth[pos] & (probs["rank"][pos].argmax(1) == who[pos])).sum(),
                cases=truth[pos].sum(),
                obs=hit.mean(),
                mean=chance[pos].mean(),
                delayed=(hit & (lag >= 32)).sum(),
                second=(hit & (lag >= 64)).sum(),
                lead=np.median(lag[hit]) if hit.any() else np.nan,
            )

            rows.append(records)
            if label == "delayed" and threshold == 0.10:
                for h in [True, False]:
                    e = np.flatnonzero((hit == h) & ((lag >= 64) if h else True))
                    if len(e):
                        m = e[chance[pos[e]].argmax()]
                        k = ix[pos[m]]
                        print(
                            "name",
                            z["kills"][k],
                            z["frame"]["map"].iat[k],
                            z["frame"]["round"].iat[k],
                            d["b"][k],
                            name[m],
                            d["who"][k],
                            d["state"][k],
                            chance[pos[m]],
                            lag[m],
                        )


def score(z, d, s, ix, x, chain, rows):
    with np.load(OUT / "islegrid-local.npz") as f:
        te = f[s + "_test"][:, np.searchsorted(f["r"], z["r"])]
    use = d["eligible"]
    win = z["frame"].win.to_numpy(float)
    y = d["y"].astype(float)
    bank = {key: np.zeros(len(ix)) for key in [*d["designs"], "race"]}
    price = np.zeros(len(ix))
    marked = np.zeros(len(ix))
    oriented = np.where(z["sign"] > 0, win, 1 - win)
    for train, test in zip(z["train"][s], te, strict=True):
        u = train & use
        k = test[ix] & use[ix]
        if not k.any():
            continue
        v = ix[k]
        marked[k] += 1
        assert not np.intersect1d(z["r"][u], z["r"][v]).size
        for key, raw in d["designs"].items():
            m = intercept(design(raw, u))
            bank[key][k] = expit(m[v] @ fit(m[u], y[u], 80))
            if key == "cover":
                contact = d["state"] > 0
                hit = (d["state"] == 1) | (d["state"] == 2)
                pr = np.ones(len(v))
                for outcome, mask in [(contact, u), (hit, u & contact), (y, u & hit)]:
                    pr *= expit(m[v] @ fit(m[mask], outcome[mask].astype(float), 80))
                bank["race"][k] = pr
        a = intercept(design(np.c_[x, d["designs"]["cover"]], u)[u])
        price[k] = fit(np.c_[a, y[u]], oriented[u], 60)[-1]
    np.testing.assert_array_equal(marked, use[ix])
    result = {"chain": chain}
    for key in ["cover", "race", "static", "old", "other"]:
        delta = price * (bank[key] - bank["near"])
        result[key] = expit(logit(chain) + 0.5 * z["sign"][ix] * delta)
    keep = use[ix]
    firsts = first(z["r"][ix], z["tick"][ix], -ix)
    scopes = {
        "all": np.ones(len(ix), bool),
        "first": np.isin(np.arange(len(ix)), firsts),
        "view": d["seen"][ix],
        "fresh": ~d["prior"][ix],
    }
    for name, mask in scopes.items():
        if name in ["view", "fresh"] and s != "strict":
            continue
        for label, vals, truth, cond, tests in [
            (
                "ally",
                bank,
                y,
                mask & keep,
                [("near", "cover"), ("old", "cover"), ("static", "cover"), ("other", "static"), ("cover", "race")],
            ),
            ("win", result, win, mask, [("chain", "cover"), ("chain", "race"), ("chain", "static")]),
        ]:
            sub = np.flatnonzero(cond)
            f = z["frame"].iloc[ix[sub]].reset_index(drop=True)
            j = len(rows)
            evaluate(
                rows,
                s,
                "kill",
                name,
                f,
                truth[ix[sub]],
                {key: a[sub] for key, a in vals.items()},
                tests,
                np.ones(len(f)),
                task=label,
            )
            if name == "all":
                print(
                    s,
                    label,
                    len(f),
                    *[round(rows[j][key], 7) for key in ["obs", "base", "score", "gain", "low", "high"]],
                    "price",
                    price[keep].mean(),
                    flush=True,
                )
    names(z, d, s, ix, te, bank, rows)
    if s != "strict":
        return
    for key in ["near", "cover", "race"]:
        for threshold in [0.2, 0.4, 0.6]:
            candidates = np.flatnonzero(keep & (bank[key] >= threshold))
            if not len(candidates):
                continue
            j = ix[candidates]
            pos = candidates[first(z["r"][j], z["tick"][j], bank[key][candidates])]
            j = ix[pos]
            p = bank[key][pos]
            ok = d["y"][j]
            lag = d["lead"][j]
            alive = d["alive"][j, z["i"][j]]
            responder = d["who"][j].clip(min=0)
            quiet = d["progress"][j, responder, 2] == 0
            both = alive & d["alive"][j, responder]
            rows.append(
                dict(
                    split=s,
                    policy="call",
                    task="ally",
                    scope=str(threshold),
                    model=key,
                    n=len(j),
                    obs=ok.mean(),
                    mean=p.mean(),
                    hit=ok.sum(),
                    delayed=(ok & (lag >= 32)).sum(),
                    second=(ok & (lag >= 64)).sum(),
                    duel_after=(ok & (d["duel"][j] <= 128)).sum(),
                    fresh=(ok & quiet).sum(),
                    killer_alive=(ok & alive).sum(),
                    both_alive=(ok & both).sum(),
                    lead=np.median(lag[ok]) if ok.any() else np.nan,
                    killer_won=(ok & (oriented[j] > 0)).sum(),
                )
            )

            if key == "cover" and threshold == 0.2:
                for hit in [True, False]:
                    indices = np.flatnonzero((ok == hit) & ((lag >= 32) if hit else True))
                    if len(indices):
                        a = indices[p[indices].argmax()]
                        c = j[a]
                        print(
                            "case",
                            z["kills"][c],
                            z["frame"]["map"].iat[c],
                            z["frame"]["round"].iat[c],
                            d["b"][c],
                            d["who"][c],
                            d["state"][c],
                            p[a],
                            lag[a],
                            alive[a],
                            oriented[c],
                        )


def main():
    z = read()
    raw, x = predictors(z)
    d = prepare(z)
    obs, loss, shot = observed(z)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
        score(z, d, s, ix, x, bank["chain"], rows)
    pd.DataFrame(rows).to_csv(OUT / "wavellitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
