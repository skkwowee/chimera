"""Zoisite. Who returns gun damage to the specific aggressor?

Development preplant injury clocks. Eligible helpers are all teammates
except the victim, alive at the decision. Labels through 128 ticks or
earlier round end. Primary: first unique helper to damage the initial
aggressor, before taking any opposing gun damage, surviving the horizon.
A double hit on the first tick by different helpers has no winner.
Victim self-defense can happen at any time and does not take a helper
slot. Next covers all such unique hits without the harm and life rules.
Prompt adds a hit before +32 ticks. Half/second require at least 32/64
ticks before ANY personal discharge or firearm damage either direction.
Before_fire adds a hit strictly before the victim fires again, with
death or round end competing. Protect also requires the victim alive
at that hit. Exchange/trade labels are separate from causal attribution.

No future person, shot, life or time eligibility at inference. All models
see current spectator information and are fitted in grouped development
training folds. Strict excludes teams, map and event. Injury predictions
are mutually exclusive over the eligible helpers, with residual mass on
no qualifying response. Positive gains are Brier improvements (full
vector per injury including no response), except in first calls where
they mean actual minus predicted. Actor gain is correct naming rate
difference over all opportunities. Durable also requires victim survival;
pair_win adds a win to good. No baseline availability inferred from
actual post-injury fire. All quiet alerts have no open opposing head
ray and no personal discharge recorded in the last half-second. Bootstrap series at fixed predictions.
Pooled fits per-injury event probability using max and mean inputs,
allocating by normalized candidate scores. Uniform uses the same
event mass and equal shares. Assignment compares those allocations.
Round evaluates expected helper outcomes in a direct pooled win model
trained using realized training responses with the same outer folds.
No held outcome fitting. Additional timing and mechanism probes exploratory.

Idle at h means no discharge or death before h, with a full h ticks
of round time available. Down is death before h with no earlier shot.
All injuries stay in the denominator. Previous uses shot and readiness
profiles 16 ticks earlier but keeps current exposure. Swap exchanges the
helper and victim in the added profiles and line weights. Wrong rotates
helper profiles and lines among eligible allies. State has profiles but
no added role interactions; no_status retains shot cadence and drops
the added clip and flash details. Remove_ contrasts use State as the full
model and remove the named component only from the added profiles.
Clip and reload are state proxies only. An empty active item may be
utility, and a positive flash report is not blindness. No claim about
hearing, intent or hidden information available to the player.
"""

import numpy as np
import pandas as pd
from andalusiteview16 import OUT, bootstrap, first, ridge, roll
from vesuvianiteview16 import BANK, PAIR, matrix, pulses, read, samples


def prepare():
    d, t = read()
    a, i, g, folds, y, times = samples(d, t)
    keep = t["age"][a] == 0
    a, i = a[keep], i[keep]
    y = {k: q[keep] for k, q in y.items()}
    times = {k: q[keep] for k, q in times.items()}
    sound, later = pulses(t)
    static, extra, masks, _ = matrix(t, a, i, sound)
    short = np.c_[static, extra["turn"], extra["fresh"]]
    return d, t, a, i, g, folds, y, times, masks, np.minimum(later[a, i], times["first"]), (static, short)


def episodes(t, a, i, y, times, action):
    u, ix, b = np.unique(a, return_index=True, return_inverse=True)
    victim = t["v"][u]
    shooter = t["k"][u]
    with np.load(PAIR) as f:
        at = f["damage"][a, i, shooter[b] % 5]
    with np.load(OUT / "rhenitebank-local.npz") as f:
        life = f["ten_death"]
    earliest = np.full(len(u), 999)
    np.minimum.at(earliest, b, at)
    top = (at == earliest[b]) & (at <= 128)
    tie = np.bincount(b, weights=top) > 1
    winner = top & ~tie[b]
    good = winner & (at < times["take"]) & (life[a, i] > 128)
    print("clocks", len(u), "ties", tie.sum(), "winners", winner.sum(), flush=True)
    # Split personal histories from future outcomes at the exact tick.
    raw = np.load(OUT / "popfire-local.npz")["events"]
    shots = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    key = shots[:, 1] + (shots[:, 0].astype("int64") << 32)
    assert (np.diff(key) >= 0).all()
    pivot = t["tick"][u] + (t["r"][u].astype("int64") << 32)
    left, right = np.searchsorted(key, [pivot - 96, pivot + 129])
    size = right - left
    h = np.repeat(np.arange(len(u)), size)
    j = np.arange(len(h)) + (left + size - size.cumsum())[h]
    actor = shots[j, 2]
    dt = key[j] - pivot[h]
    future = np.full((len(u), 10), 999)
    m = dt > 0
    np.minimum.at(future, (h[m], actor[m]), dt[m])
    ret = future[np.arange(len(u)), victim]
    nextshot = future[np.arange(len(u)), shooter]
    assert (future[b, i] >= action).all()
    bank = np.full((2, len(u), 10, 2), 128)
    h, actor, age = h[~m], actor[~m], -dt[~m]
    for number, delay in enumerate((0, 16)):
        ok = (age >= delay) & (age <= delay + 80)
        r, slot, delta = h[ok], actor[ok], age[ok] - delay
        np.minimum.at(bank[number, :, :, 0], (r, slot), delta)
        q = delta > bank[number, r, slot, 0]
        np.minimum.at(bank[number, :, :, 1], (r[q], slot[q]), delta[q])
    vlife = life[u, victim]
    before = good & (at < ret[b])
    labels = dict(
        next=winner,
        good=good,
        prompt=good & (at < 32),
        half=good & (action >= 32),
        second=good & (action >= 64),
        before_fire=before,
        protect=before & (at < vlife[b]),
        before_repeat=good & (at < nextshot[b]),
        durable=good & (vlife[b] > 128),
        pair_win=good & y["win"],
    )
    return u, ix, b, bank, labels, at, ret, nextshot, vlife, life[u, shooter]


def flags(z):
    return (z[:, 8] <= 0) | (z[:, 9] > 0)


def designs(t, a, i, b, bank, inputs):
    live = t["live"][a]
    x = t["x"][a]
    v, k = t["v"][a], t["k"][a]
    n = np.arange(len(a))
    peer = roll(live & (np.arange(10)[None, :] != v[:, None]))[n, i]
    # Keep projected trajectory summaries from the same age only.
    with np.load(BANK) as f:
        here = f["here"]
        fresh = f["fresh"]
    static, short = inputs

    def profile(slot, age=2):
        z = x[n, age, slot]
        old = x[n, age - 1, slot]
        last, prior = bank[2 - age, b, slot].T
        interval = prior - last
        return np.c_[
            np.exp(-last / 8),
            np.exp(-prior / 14),
            last == 0,
            (last < 16) & (interval <= 8) & (prior < 64),
            (last < 12) & (prior >= 64),
            z[:, 8].clip(0, 12) / 12,
            flags(z),
            flags(z) != flags(old),
            z[:, 14] / 4,
            (z[:, 14] > 0) & (old[:, 14] != z[:, 14]),
            (z[:, 14] == 0) & (old[:, 14] > 0),
        ]

    def roles(helper, wounded, enemy, age=2):
        helper_status = profile(helper, age)
        wound_status = profile(wounded, age)
        shooter_status = profile(enemy, age)
        win = here[a, helper, enemy, 2]
        gain = fresh[a, helper, enemy, 2]
        risk = fresh[a, enemy, helper, 2]
        join = np.maximum(fresh[a, helper, enemy, 1], here[a, helper, enemy, 1])

        def readiness(z):
            return np.c_[z[:, 0], z[:, 3], z[:, 6], z[:, 8]]

        p = np.c_[readiness(helper_status), readiness(wound_status), readiness(shooter_status)]
        terms = (np.c_[win, gain, risk, join][:, :, None] * p[:, None, :]).reshape(len(a), -1)
        return np.c_[helper_status, wound_status, shooter_status, terms]

    real = roles(i, v, k)
    # Hold each current candidate's other features fixed.
    yield "static", static
    yield "projection", short
    yield "state", np.c_[short, real[:, :33]]
    yield "linked", np.c_[short, real]
    yield "wrong", np.c_[short, roles(peer, v, k)]
    yield "swap", np.c_[short, roles(v, i, k)]
    yield "previous", np.c_[short, roles(i, v, k, 1)]
    yield (
        "no_victim",
        np.c_[
            short,
            real[:, np.r_[0:11, 22:33]],
            real[:, 33:].reshape(-1, 4, 12)[:, :, np.r_[0:4, 8:12]].reshape(len(a), -1),
        ],
    )
    yield "no_shooter", np.c_[short, real[:, :22], real[:, 33:].reshape(-1, 4, 12)[:, :, :8].reshape(len(a), -1)]
    yield (
        "no_status",
        np.c_[
            short,
            real[:, :33].reshape(-1, 3, 11)[:, :, :5].reshape(len(a), -1),
            real[:, 33:].reshape(-1, 4, 3, 4)[:, :, :, :2].reshape(len(a), -1),
        ],
    )


def mass(p, b):
    # One or zero positive candidates per injury.
    m = np.zeros((b.max() + 1, p.shape[1]))
    np.add.at(m, b, p)
    return m


def proper(p, b):
    positive = p.clip(0, 1)
    return positive / np.maximum(1, mass(positive, b)[b])


def model(x, b, labels, ret, action, g, folds, deep):
    y = np.column_stack(list(labels.values())).astype(float)
    train = b >= 0
    event = labels["next"]
    joint = ridge(x, np.c_[y, action >= 32, action >= 64, ret[b] >= 16], train, g, folds, 65, True)
    quality = ridge(x, y, event, g, folds, 140, True)
    near = ridge(x, y, action >= 32, g, folds, 65, True)
    far = ridge(x, y, action >= 64, g, folds, 65, True)
    if deep:
        # Learn the volley timing distribution from training events alone.
        before = ridge(x, y, ret[b] < 16, g, folds, 65, True)
        after = ridge(x, y, ret[b] >= 16, g, folds, 65, True)
        delayed = ridge(x, event[:, None].astype(float), action >= 64, g, folds, 65, True)
        converted = ridge(x, labels["good"][:, None].astype(float), event & (action >= 64), g, folds, 140, True)
    out = {}
    for key in folds:
        p = joint[key].clip(0, 1)
        direct = proper(p[:, : y.shape[1]], b)
        clean = proper(direct[:, :1] * quality[key].clip(0, 1), b)
        timing = clean.copy()
        timing[:, 3] = proper(p[:, [-3]] * near[key][:, [3]], b).ravel()
        timing[:, 4] = proper(p[:, [-2]] * far[key][:, [4]], b).ravel()
        # Each endpoint is normalized separately over candidate identities.
        row = dict(direct=direct, convert=clean, time=timing, silence=p[:, -1])
        if deep:
            z = mass(p[:, [-1]], b) / np.bincount(b)[:, None]
            row["mixture"] = proper((1 - z[b]) * before[key].clip(0, 1) + z[b] * after[key].clip(0, 1), b)
            row["late"] = timing.copy()
            row["late"][:, 4] = proper(p[:, [-2]] * delayed[key].clip(0, 1) * converted[key].clip(0, 1), b).ravel()
        out[key] = row
    return out


def competition(x, b, g, folds, labels, win, out):
    # Estimate the existence of any helper hit as its own prediction.
    # Then allocate it among candidates proportionally to the inferred
    # hit risk, without using the observed contact on held clocks.
    n = np.bincount(b)[:, None]
    ix = np.r_[0, n[:, 0].cumsum()[:-1]]
    assert np.all(b[ix] == np.arange(len(n)))
    truth = mass(np.column_stack(list(labels.values())), b)
    peak = np.maximum.reduceat(x, ix, axis=0)
    mean = mass(x, b) / n
    pool = np.c_[peak, n / 4, mean[:, 1:]]
    p = ridge(pool, np.c_[truth, win[ix]], ix >= 0, g[ix], folds, 110, True)
    for split in folds:
        held = out[split]["linked"]
        score = held["time"]
        shares = (score + 0.0001) / mass(score + 0.0001, b)[b]
        held["pooled"] = shares * p[split][b, :-1].clip(0, 1)
        held["uniform"] = p[split][b, :-1].clip(0, 1) / n[b]
        held["pooled_win"] = p[split][:, -1].clip(0, 1)
    # Learn the association with round value using actual training responses,
    # then evaluate only the expected response counts on held injuries.
    aug = np.c_[pool, 5 * truth[:, :9]]
    reg = np.eye(aug.shape[1]) * 110
    reg[0, 0] = 0
    for split, blocks in folds.items():
        held = out[split]["linked"]
        val = mass(held["time"], b)
        estimate = np.zeros(len(n))
        for tr, te in blocks:
            fit = tr[g[ix]]
            test = te[g[ix]]
            xx = aug[fit]
            co = np.linalg.solve(xx.T @ xx + reg, xx.T @ win[ix][fit])
            estimate[test] = np.c_[pool[test], 5 * val[test, :9]] @ co
        held["value"] = estimate.clip(0, 1)


def score(b, y, p):
    # Multiclass Brier. Absence of a unique qualifying actor is a class.
    return mass((y - p) ** 2, b) + (mass(y, b) - mass(p, b)) ** 2


def choose(b, p):
    rank = np.lexsort((np.arange(len(b)), -p, b))
    return rank[np.r_[True, np.diff(b[rank]) != 0]]


def compare(d, t, a, i, u, b, labels, ret, action, scopes, split, out, rows):
    r = t["r"][u]
    y = np.column_stack(list(labels.values())).astype(float)
    n = len(u)
    loss = {name: score(b, y, p["time"]) for name, p in out.items()}
    for approach in ("direct", "convert", "mixture", "late", "pooled", "uniform"):
        loss[approach] = score(b, y, out["linked"][approach])
    for scope, m in scopes.items():
        if scope != "all" and split != "strict":
            continue
        ci = bootstrap(d, r[m])
        candidate = mass(np.ones((len(a), 1)), b)[:, 0]
        target = mass(y, b)
        prediction = mass(out["linked"]["time"], b)
        for j, key in enumerate(labels):
            if scope != "all" and key not in ("good", "before_fire", "protect", "second"):
                continue
            for ref, other in loss.items():
                if ref == "linked" or (scope != "all" and ref not in ("projection", "direct", "mixture")):
                    continue
                if ref == "late" and key != "second":
                    continue
                if ref == "convert" and key not in ("half", "second"):
                    continue
                err = loss["linked"][m, j]
                rows.append(
                    dict(
                        scope=scope,
                        split=split,
                        target=key,
                        ref=ref,
                        n=m.sum(),
                        rate=target[m, j].mean(),
                        pred=prediction[m, j].mean(),
                        brier=err.mean(),
                        base=other[m, j].mean(),
                        **ci(other[m, j] - err),
                    )
                )
        if split == "strict":
            q = mass(out["linked"]["silence"][:, None], b).ravel() / candidate
            z = mass(out["projection"]["silence"][:, None], b).ravel() / candidate
            truth = ret >= 16
            err = (truth - q) ** 2
            base = (truth - z) ** 2
            rows.append(
                dict(
                    scope=scope,
                    split=split,
                    target="victim_silent_16",
                    ref="projection",
                    n=m.sum(),
                    rate=truth[m].mean(),
                    pred=q[m].mean(),
                    brier=err[m].mean(),
                    base=base[m].mean(),
                    **ci(base[m] - err[m]),
                )
            )

    ci = bootstrap(d, r)
    for j, key in enumerate(labels):
        name = choose(b, out["linked"]["time"][:, j])
        picked = y[name, j]
        for ref, score0 in [
            ("static", out["static"]["time"][:, j]),
            ("projection", out["projection"]["time"][:, j]),
            ("next", out["linked"]["direct"][:, 0]),
            ("direct", out["linked"]["direct"][:, j]),
        ]:
            other = choose(b, score0)
            rows.append(
                dict(
                    scope="actor",
                    split=split,
                    target=key,
                    ref=ref,
                    n=n,
                    hits=picked.sum(),
                    other=y[other, j].sum(),
                    changed=(name != other).sum(),
                    events=y[:, j].sum(),
                    **ci(picked - y[other, j]),
                )
            )


def alerts(d, t, a, i, u, b, labels, y, at, ret, nextshot, life, action, scopes, out, rows):
    r = t["r"][a]
    tick = t["tick"][a]
    pred = out["linked"]["time"]
    for scope in ("all", "weak", "attacker", "quiet", "empty", "flash"):
        mask = scopes[scope][b] if scope != "quiet" else out["quiet"]
        for j, (key, truth) in enumerate(labels.items()):
            if key not in ("good", "prompt", "half", "second", "before_fire", "protect"):
                continue
            for cut in [0.05, 0.10, 0.20] if scope == "all" else [0.05, 0.20]:
                p = pred[:, j]
                ids = first(r, tick, p, mask & (p >= cut))
                if len(ids) < 10:
                    continue
                hit = truth[ids]
                yes = ids[hit]
                win = y["win"]
                rows.append(
                    dict(
                        scope="call_" + scope,
                        split="strict",
                        target=key,
                        ref="linked",
                        cut=cut,
                        n=len(ids),
                        hits=len(yes),
                        pred=p[ids].mean(),
                        rate=hit.mean(),
                        first_delay=np.median(action[yes]) / 64 if len(yes) else np.nan,
                        lead=np.median(at[yes]) / 64 if len(yes) else np.nan,
                        early=(action[ids] < 64).sum(),
                        win=win[yes].sum(),
                        miss_win=win[ids[~hit]].sum(),
                        alive=(at[yes] < life[b[yes]]).sum(),
                        before=(at[yes] < ret[b[yes]]).sum(),
                        trade=y["trade"][yes].sum(),
                        no_repeat=(at[yes] < nextshot[b[yes]]).sum(),
                        **bootstrap(d, r[ids])(hit - p[ids]),
                    )
                )
                if (scope, key, cut) in (
                    ("all", "second", 0.05),
                    ("weak", "protect", 0.05),
                    ("attacker", "good", 0.05),
                    ("flash", "protect", 0.05),
                ):
                    for test in (hit, ~hit):
                        if not test.any():
                            continue
                        selected = ids[test]
                        q = selected[p[selected].argmax()]
                        idx = a[q]
                        row = d.iloc[r[q]]
                        v, k = t["v"][idx], t["k"][idx]
                        print(
                            "case",
                            scope,
                            key,
                            row.pair,
                            row["map"],
                            row["round"],
                            tick[q],
                            v + 1,
                            k + 1,
                            i[q] + 1,
                            p[q],
                            truth[q],
                            action[q],
                            at[q],
                            ret[b[q]],
                            life[b[q]],
                            nextshot[b[q]],
                            win[q],
                            t["x"][idx, -1, [v, k]][:, [8, 9, 14]],
                            flush=True,
                        )


def silence_audit(d, t, u, b, g, folds, design, ret, nextshot, life, shooter_life, scopes, rows):
    # Separate a short pause while still alive from never getting a shot
    # because of dying. No later life or action changes the risk set.
    with np.load(OUT / "refugegrid-local.npz") as f:
        idx = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k][u] for k in ("r", "tick", "v")])
        )
        assert idx.min() >= 0
        remaining = f["remaining"][idx]
    outcomes = {}
    for label, shot, down in (("victim", ret, life), ("attacker", nextshot, shooter_life)):
        for h in (16, 32, 64):
            outcomes[f"{label}_idle_{h}"] = (shot >= h) & (down >= h) & (remaining >= h)
            outcomes[f"{label}_down_{h}"] = (shot >= down) & (down < h)
    target = np.column_stack(list(outcomes.values())).astype(float)
    predictions = {}
    status = design["state"][:, -33:].reshape(len(b), 3, 11)
    # Isolate clip granularity, equipment change, and actual flash report
    # from cadence. Projection already has clip-positive and flash flags.
    for feature, indices in (("remove_count", [5]), ("remove_flash", [8, 9, 10]), ("remove_shots", [0, 1, 2, 3, 4])):
        design[feature] = np.c_[design["projection"], np.delete(status, indices, axis=2).reshape(len(b), -1)]
    n = np.bincount(b)[:, None]
    for key, x in design.items():
        team = mass(x, b) / n
        predictions[key] = ridge(team, target, u >= 0, g[u], folds, 55, True)
    r = t["r"][u]
    for split in folds:
        for group in ("all", "empty", "flash", "attacker"):
            if split != "strict" and group != "all":
                continue
            m = scopes[group]
            ci = bootstrap(d, r[m])
            for j, key in enumerate(outcomes):
                if group != "all" and ("down" in key or (key.startswith("attacker") != (group == "attacker"))):
                    continue
                truth = target[m, j]
                p = predictions["linked"][split][m, j].clip(0, 1)
                err = (p - truth) ** 2
                for ref in (
                    "projection",
                    "previous",
                    "state",
                    "no_status",
                    "remove_count",
                    "remove_flash",
                    "remove_shots",
                ):
                    if ref != "projection" and (group != "all" or split != "strict"):
                        continue
                    if ref.startswith("remove_"):
                        p = predictions["state"][split][m, j].clip(0, 1)
                        err = (p - truth) ** 2
                    q = predictions[ref][split][m, j].clip(0, 1)
                    base = (q - truth) ** 2
                    rows.append(
                        dict(
                            scope="quiet_" + group,
                            split=split,
                            target=key,
                            ref=ref,
                            n=m.sum(),
                            rate=truth.mean(),
                            pred=p.mean(),
                            brier=err.mean(),
                            base=base.mean(),
                            **ci(base - err),
                        )
                    )


def main():
    d, t, a, i, g, folds, y, times, masks, action, inputs = prepare()
    u, ix, b, bank, labels, at, ret, nextshot, life, shooter_life = episodes(t, a, i, y, times, action)
    v = t["x"][u, -1, t["v"][u]]
    k = t["x"][u, -1, t["k"][u]]
    scopes = dict(
        all=u >= 0,
        weak=flags(v) | (v[:, 14] > 0),
        empty=flags(v),
        flash=v[:, 14] > 0,
        attacker=flags(k) | (k[:, 14] > 0),
        both_clear=~flags(v) & ~flags(k) & (k[:, 14] <= 0) & (v[:, 14] <= 0),
    )
    result = {key: {} for key in folds}
    rows = []
    role_design = {}
    for name, x in designs(t, a, i, b, bank, inputs):
        use = folds if name in ("linked", "static", "projection") else {"strict": folds["strict"]}
        if name in ("linked", "projection", "previous", "state", "no_status"):
            role_design[name] = x
        outputs = model(x, b, labels, ret, action, g[a], use, name == "linked")
        for s, z in outputs.items():
            result[s][name] = z
        if name == "linked":
            competition(x, b, g[a], folds, labels, y["win"], result)
        print(name, flush=True)
    silence_audit(d, t, u, b, g, folds, role_design, ret, nextshot, life, shooter_life, scopes, rows)
    for split, out in result.items():
        compare(d, t, a, i, u, b, labels, ret, action, scopes, split, out, rows)
        risk = out["linked"]
        won = y["win"][ix]
        ci = bootstrap(d, t["r"][u])
        base = (risk["pooled_win"] - won) ** 2
        err = (risk["value"] - won) ** 2
        rows.append(
            dict(
                scope="round",
                target="win",
                ref="pooled_direct",
                split=split,
                n=len(u),
                base=base.mean(),
                brier=err.mean(),
                **ci(base - err),
            )
        )
        for j, key in enumerate(("next", "good", "prompt", "half", "second")):
            truth = labels[key].astype(float)
            ref = score(b, truth[:, None], risk["uniform"][:, [j]])[:, 0]
            actual = score(b, truth[:, None], risk["pooled"][:, [j]])[:, 0]
            rows.append(
                dict(
                    scope="assignment",
                    target=key,
                    ref="uniform",
                    split=split,
                    n=len(u),
                    base=ref.mean(),
                    brier=actual.mean(),
                    **ci(ref - actual),
                )
            )
    out = result["strict"]
    out["quiet"] = masks["quiet"]
    alerts(d, t, a, i, u, b, labels, y, at, ret, nextshot, life, action, scopes, out, rows)
    pd.DataFrame(rows).to_csv(OUT / "zoisiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
