"""Akaganeite. Who resolves the quiet-helper race first?

Use every Ferberite development clock. The original killer K has at
least one opponent R with an estimated head or chest line. A living
teammate H has neither fired a gun nor dealt nor taken positive HP
damage since 15 ticks before the initial kill. First readings 0..7
ticks after that kill, plus 16 and 32 ticks, with eligibility measured
anew. Overlapping samples. Outcomes start strictly after each reading
and stop at initial kill +128 ticks or round end.

Four exclusive results. Clear means K gun-kills any of the named
opponents. Help means a quiet H lands gun damage on one of those
opponents. Fall means any opponent gun-kills K. The earliest event
wins. Ties or no such event are Other. Intervening active teammates'
kills do not cancel the window. With several opponents, first refers
to any one of them. A line need not imply vision, intent or danger.
Help can be a nonlethal hit and does not prove K was saved.

Compare independent binary forecasts to a sequence of pooled ridge
logistic regressions. First estimate any result other than Other,
then a friendly result given one exists, then H given a friendly
result. Multiply these conditional probabilities on held rows. The
same sequence within successive risk sets predicts resolution by
16 ticks, by 48 or later. Survivors here mean unresolved clocks, with
ended rounds retained in Other. A second factorization instead asks
if K falls first, then if K clears, then if H helps.

Price round outcomes using conditional models fit only on training
realizations then integrated with held forecasts. Direct predicts
round victory outright. Oracle prices the realized class for hindsight
only. Spectator analysis, without a claim of causation.

Fresh uses observed poses, resources, recent damage and gunfire,
current angles and the 125 and 375 ms Pyrolusite projected lines.
Static omits the projections. Wrong cycles motion among living teammates.
Stale substitutes the previous stride and Reverse negates it. K_only
and H_only restore projections from one duel at a time. Duel drops all
helper geometry, Owner restores it only for H versus K. Fall_first
predicts fall then clear then help, Role uses only the shooter duel to
predict fall and clear, restoring all geometry for the final split.
Normalized rescales separately fitted binary forecasts. Ignore prices
clear and fall without stopping at help. Merged uses one price for help
and clear. Compact uses team and player resources plus clock and counts.
Shrink reduces noncompact feature scale by three. Ferberite reproduces
the prior estimate of any helper damage before K dies.

Strict omits teams, event and map. Teams allows map. Maps excludes map.
Reported differences are first loss minus second loss. Summed is the
sum over all four class Brier losses. First keeps the earliest reading
per round. Unhit means no opposing gun damage exchanged by K with
a currently named R since 15 ticks before the initial kill. Intervals
use 10,000 whole-series resamples keeping predictions fixed. Repeated
samples, prior exploration and multiple comparisons. Alarms use the
first crossing per round and median lead on hits. Examples selected
after scoring.
"""

import numpy as np
import pandas as pd
from ferberitecue16 import (
    OUT,
    SLOTS,
    degrees,
    expit,
    features,
    groups,
    logistic,
    norm,
    outcomes,
    rays,
    sample,
    slot,
    subsets,
    summarize,
    window,
)

NAMES = ("other", "clear", "help", "fall")


def race(z, e):
    outcomes(z, e)
    i, ev = window(e, z["r"], z["tick"], 128)
    _, tick, src, dst, gun, kind, _ = ev.T
    k = z["killer"][i]
    dt = tick - z["tick"][i]
    dead = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1) & (kind == 1) & (dt <= 128 - z["age"][i])
    n = len(z["r"])

    def first(mask):
        out = np.full(n, 999)
        np.minimum.at(out, i[mask], dt[mask])
        return out

    kill = dead & (src == k) & z["rivals"][i, dst]
    clear = first(kill)
    busy = first(dead & (src != k) & ~z["quiet"][i, src] & z["rivals"][i, dst])
    ally = z["impact"].min(1)
    loss = z["loss"]
    times = np.c_[clear, ally, loss]
    lag = times.min(1)
    single = (times == lag[:, None]).sum(1) == 1
    state = np.where(single, 1 + times.argmin(1), 0)
    lag = np.where(state > 0, lag, 999)
    foe = np.full(n, -1)
    met = kill & (dt == clear[i])
    foe[i[met]] = dst[met]
    fallen = dead & (dst == k) & (dt == loss[i])
    gunman = np.full(n, -1)
    gunman[i[fallen]] = src[fallen]
    z.update(times=times, lag=lag, state=state, busy=busy, cleared=foe, attacker=gunman)
    assert np.array_equal(np.bincount(state), [595, 685, 173, 1063])
    assert (z["first"].any(1)[state == 2]).all()
    print("states", np.bincount(state), np.bincount(state, z["win"]), "busy", (busy < lag).sum(), flush=True)


def signals(z):
    # Candidate-level Ferberite features also supply the old baseline.
    helper, project = features(z)
    x, mid, old = z["x"].transpose(1, 0, 2, 3)
    n = len(x)
    row = np.arange(n)
    shooter = z["killer"]
    i, r = np.where(z["rivals"])
    k = shooter[i]
    static, future = rays(z, i, k, r)
    err = degrees(x)
    prior = degrees(old)
    live = x[:, :, 5] > 0
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    step = x[:, :, :3] - mid[:, :, :3]
    gap = norm(x[i, k, :3] - x[i, r, :3])
    shot = np.exp(-z["activity"][:, :, 0] / 12)
    dm = z["last_hit"]
    same = shooter[:, None] // 5 == SLOTS // 5

    def peak(idx, values):
        v = np.full((n, values.shape[1]), -np.inf)
        np.maximum.at(v, idx, values)
        assert np.isfinite(v).all()
        return v

    terms = [
        z["frame"].seconds.to_numpy() / 90,
        z["delay"] / 32,
        z["age"] / 40,
        shooter < 5,
        z["quiet"].sum(1),
        z["rivals"].sum(1),
        x[row, shooter, 5] / 100,
    ]
    for side in (live & same, live & ~same):
        terms.extend(
            [
                side.sum(1),
                (side * x[:, :, 5]).sum(1) / 100,
                (side * x[:, :, 7]).sum(1) / 4500,
                (side * ready).sum(1),
                (side & (x[:, :, 14] > 0)).sum(1),
            ]
        )
    core = np.column_stack(terms)
    # Include prior gun contact to avoid treating ongoing damage as a
    # new geometric cue. Lines and angles use only current or past data.
    current = [np.exp(-gap / 600), np.log1p(gap)]
    for a, b, j in ((k, r, 0), (r, k, 1)):
        f = np.exp(-err[i, a, b] / 12)
        current.extend(
            [
                x[i, a, 5] / 100,
                x[i, a, 7] / 4500,
                ready[i, a],
                x[i, a, 9],
                x[i, a, 14] > 0,
                shot[i, a],
                np.exp(-dm[i, a, b] / 12),
                f,
                np.exp(-prior[i, a, b] / 12),
                norm(step[i, a]) / 30,
                static[:, j, 1],
                static[:, j, 3],
                f * shot[i, a],
            ]
        )
    duel = peak(i, np.column_stack(current))
    a = z["a"]
    hp = peak(a, helper[:, [0, 1, 3, 4, 7, 12, 13, 16, 18, 23, 24, 25, 28, 29, 30, 31, 32, 33, 34, 35]])
    kbank, hbank = {}, {}
    for tag in ("fresh", "stale", "reverse", "wrong"):
        v = future[tag]
        kbank[tag] = peak(i, np.c_[v[:, :, :, 0].reshape(len(r), 4), v[:, :, :, 2].reshape(len(r), 4)])
        hbank[tag] = peak(a, project[tag])
    contact = (dm[i, k, r] < z["age"][i] + 16) | (dm[i, r, k] < z["age"][i] + 16)
    z["contact"] = np.bincount(i, contact, minlength=n) > 0
    z["visible"] = np.bincount(a, z["static"], minlength=n) > 0
    z["opening"] = np.bincount(a, z["open"], minlength=n) > 0
    z["old_data"] = helper, project
    return core, duel, hp, kbank, hbank


def prior(z, cv):
    # Exact Ferberite staged probability of cover. It includes cases
    # where a quiet helper hits a remaining R after K clears a rival.
    base, extra = z["old_data"]
    a, h = z["a"], z["h"]
    y = (z["impact"] < z["loss"][:, None])[a, h]
    n = len(z["r"])
    prob = np.full(len(a), np.nan)
    for tr, te in zip(*cv, strict=True):
        u, v = tr[a], te[a]
        x = design(np.c_[base, extra["fresh"]], u)
        prob[v] = expit(x[v] @ logistic(x[u], y[u], penalty=70))
    rate = prob.clip(1.0e-8, 1 - 1.0e-8)
    odds = np.bincount(a, rate / (1 - rate), minlength=n)
    estimate = odds / (1 + odds)
    x = z["x"][:, 0]
    live = x[:, :, 5] > 0
    team = z["killer"][:, None] // 5 == SLOTS // 5
    arr = [z["frame"].seconds.to_numpy() / 90, z["age"] / 40, z["killer"] < 5, z["rivals"].sum(1), z["quiet"].sum(1)]
    for side in (team & live, ~team & live):
        arr.extend([side.sum(1), (side * x[:, :, 5]).sum(1) / 100, (side * x[:, :, 7]).sum(1) / 4500])
    pooled = np.full((n, base.shape[1]), -np.inf)
    np.maximum.at(pooled, a, base)
    common = np.c_[np.column_stack(arr), pooled]
    price = np.full(n, np.nan)
    flag = z["first"].any(1)
    for tr, te in zip(*cv, strict=True):
        lower = design(common, tr)
        coef = logistic(np.c_[lower[tr], 6 * flag[tr]], z["win"][tr], penalty=70)
        logit = lower[te] @ coef[:-1]
        price[te] = expit(logit) + (expit(logit + 6 * coef[-1]) - expit(logit)) * estimate[te]
    return estimate, price


def design(v, tr):
    subset = v[tr]
    return np.c_[np.ones(len(v)), ((v - subset.mean(0)) / subset.std(0).clip(0.025)).clip(-5, 5)]


def binary(x, y, tr, te, penalty=90):
    # Smooth the constant fallback in very small timing risk sets.
    if y[tr].min() == y[tr].max():
        return np.full(te.sum(), (y[tr].sum() + 0.5) / (tr.sum() + 1))
    return expit(x[te] @ logistic(x[tr], y[tr], penalty=penalty))


def stages(x, t, tr, te, owner=None):
    resolved = t > 0
    won = (t == 1) | (t == 2)
    rate = binary(x, resolved, tr, te)
    good = binary(x, won, tr & resolved, te)
    helped = binary(x if owner is None else owner, t == 2, tr & won, te)
    return np.c_[1 - rate, rate * good * (1 - helped), rate * good * helped, rate * (1 - good)]


def clocks(x, z, tr, te):
    # Risk sets are formed on training episodes only. All held clocks
    # enter every interval and receive the remaining probability mass.
    mass = np.ones(te.sum())
    parts = []
    for lower, upper in ((0, 16), (16, 48), (48, 128)):
        valid = z["lag"] > lower
        label = np.where(z["lag"] <= upper, z["state"], 0)
        block = stages(x, label, tr & valid, te)
        parts.append(mass[:, None] * block[:, 1:])
        mass *= block[:, 0]
    return np.c_[mass, sum(parts)]


def fit(z, banks, cv, wide):
    core, duel, hp, kbank, hbank = banks
    state = z["state"]
    n = len(state)
    law = {}
    value = {}
    helper = {}

    def save(group, name, idx, vals):
        if name not in group:
            group[name] = np.full((n, *vals.shape[1:]), np.nan)
        group[name][idx] = vals

    known = np.eye(4)[state]
    c, _, d = z["times"].T
    simple = np.c_[c < d, d < c]
    for tr, te in zip(*cv, strict=True):
        static = np.c_[core, duel, hp]
        full = design(np.c_[static, kbank["fresh"], hbank["fresh"]], tr)
        lower = design(core, tr)
        base = design(static, tr)
        bank = {
            "static": stages(base, state, tr, te),
            "fresh": stages(full, state, tr, te),
            "timed": clocks(full, z, tr, te),
        }
        # Independent direct binary logits do not enforce a simplex.
        direct = np.column_stack([binary(full, state == j, tr, te) for j in range(4)])
        bank["normalized"] = direct / direct.sum(1, keepdims=True)
        save(helper, "binary", te, direct[:, 2])
        plain = design(np.c_[core, duel, kbank["fresh"]], tr)
        bank["duel"] = stages(plain, state, tr, te)
        bank["owner"] = stages(plain, state, tr, te, owner=full)
        fall = binary(full, state == 3, tr, te)
        clear = binary(full, state == 1, tr & (state != 3), te)
        take = binary(full, state == 2, tr & ((state == 2) | (state == 0)), te)

        def branch(fall, clear, take):
            return np.c_[
                (1 - fall) * (1 - clear) * (1 - take), (1 - fall) * clear, (1 - fall) * (1 - clear) * take, fall
            ]

        bank["fall_first"] = branch(fall, clear, take)
        # A role-specific variant. Use the shooter duel to forecast
        # falling or clearing first, and helper geometry for the last fork.
        bank["role"] = branch(binary(plain, state == 3, tr, te), binary(plain, state == 1, tr & (state != 3), te), take)
        if wide:
            for name in ("wrong", "stale", "reverse"):
                v = design(np.c_[static, kbank[name], hbank[name]], tr)
                bank[name] = stages(v, state, tr, te)
            bank["k_only"] = stages(design(np.c_[static, kbank["fresh"]], tr), state, tr, te)
            bank["h_only"] = stages(design(np.c_[static, hbank["fresh"]], tr), state, tr, te)
        # The three conditional terms below are trained only on rows
        # outside the held series and use the same price for each law.
        win = z["win"]
        w = logistic(np.c_[lower[tr], 6 * known[tr, 1:]], win[tr], penalty=70)
        conditional = expit((lower[te] @ w[:-3])[:, None] + np.r_[0, 6 * w[-3:]])
        for name, v in bank.items():
            assert np.allclose(v.sum(1), 1)
            save(law, name, te, v)
            save(value, name, te, (v * conditional).sum(1))
        save(value, "oracle", te, (known[te] * conditional).sum(1))
        save(value, "direct", te, binary(full, win, tr, te, 70))
        save(value, "compact", te, binary(lower, win, tr, te, 70))
        save(value, "direct_duel", te, binary(plain, win, tr, te, 70))
        save(value, "shrink_duel", te, binary(np.c_[lower, plain[:, lower.shape[1] :] / 3], win, tr, te, 70))
        # A smaller competing event model that never stops on help.
        # Resolve clear versus fall over the entire window.
        raw = logistic(np.c_[lower[tr], 6 * simple[tr]], win[tr], penalty=70)
        rates = expit((lower[te] @ raw[:-2])[:, None] + np.r_[0, 6 * raw[-2:]])
        present = simple.any(1)
        chance = binary(plain, present, tr, te)
        order = binary(plain, simple[:, 0], tr & present, te)
        save(value, "ignore", te, (rates * np.c_[1 - chance, chance * order, chance * (1 - order)]).sum(1))
        save(value, "shrink", te, binary(np.c_[lower, full[:, lower.shape[1] :] / 3], win, tr, te, 70))
        # Merge clear and help to see whether ownership changes prices.
        played = np.c_[known[:, 1] + known[:, 2], known[:, 3]]
        w = logistic(np.c_[lower[tr], 6 * played[tr]], win[tr], penalty=70)
        grouped = expit((lower[te] @ w[:-2])[:, None] + np.r_[0, 6 * w[-2:]])
        held = bank["fresh"]
        save(value, "merged", te, (grouped * np.c_[held[:, 0], held[:, 1] + held[:, 2], held[:, 3]]).sum(1))
    helper["ferberite"], value["ferberite"] = prior(z, cv)
    assert all(np.isfinite(v).all() for group in (law, value, helper) for v in group.values())
    return law, value, helper


def report(z, pred, split, rows):
    law, value, helper = pred
    target = np.eye(4)[z["state"]]
    frame = z["frame"]
    brier = {key: (p - target) ** 2 for key, p in law.items()}
    win = {key: ((p - z["win"]) ** 2)[:, None] for key, p in value.items()}
    old = {key: ((p - target[:, 2]) ** 2)[:, None] for key, p in helper.items()}
    masks = subsets(z)
    if split == "strict":
        masks.update(
            unhit=np.flatnonzero(~z["contact"]),
            one=np.flatnonzero(z["rivals"].sum(1) == 1),
            multiple=np.flatnonzero(z["rivals"].sum(1) > 1),
            seen=np.flatnonzero(z["visible"]),
            hidden=np.flatnonzero(~z["visible"]),
            arriving=np.flatnonzero(z["opening"] & ~z["visible"]),
        )
    for scope, idx in masks.items():
        broad = scope in ("first", "all")
        if not broad and split != "strict":
            continue
        sub = frame.iloc[idx]
        for k, v in brier.items():
            if k == "fresh":
                continue
            if not broad and k not in ("static", "timed", "normalized", "duel"):
                continue
            left = v[idx]
            right = brier["fresh"][idx]
            if broad:
                summarize(
                    rows,
                    sub,
                    "race",
                    split,
                    scope,
                    k + "_vs_fresh",
                    ["summed", *NAMES],
                    np.c_[left.sum(1), left],
                    np.c_[right.sum(1), right],
                )
            else:
                summarize(
                    rows,
                    sub,
                    "race",
                    split,
                    scope,
                    k + "_vs_fresh",
                    ["summed", "help"],
                    np.c_[left.sum(1), left[:, 2]],
                    np.c_[right.sum(1), right[:, 2]],
                )
        for k, v in win.items():
            if k == "fresh":
                continue
            if not broad and k not in ("direct", "ferberite", "static", "timed"):
                continue
            summarize(rows, sub, "price", split, scope, k + "_vs_fresh", ["win"], v[idx], win["fresh"][idx])
        for k, v in old.items():
            summarize(rows, sub, "help", split, scope, k + "_vs_fresh", ["help"], v[idx], brier["fresh"][idx, 2:3])
        if broad:
            for k in ("duel", "fresh", "fall_first", "ferberite", "binary", "normalized", "owner"):
                v = old[k][idx] if k in old else brier[k][idx, 2:3]
                summarize(rows, sub, "help", split, scope, k + "_vs_role", ["help"], v, brier["role"][idx, 2:3])
            for k in ("duel", "fresh", "normalized"):
                summarize(
                    rows,
                    sub,
                    "race",
                    split,
                    scope,
                    k + "_vs_role",
                    ["summed"],
                    brier[k][idx].sum(1, keepdims=True),
                    brier["role"][idx].sum(1, keepdims=True),
                )
            for k in (
                "ferberite",
                "direct",
                "compact",
                "direct_duel",
                "shrink",
                "shrink_duel",
                "ignore",
                "duel",
                "fresh",
            ):
                summarize(rows, sub, "price", split, scope, k + "_vs_role", ["win"], win[k][idx], win["role"][idx])
    print("risk", split, {k: round(float(v.sum(1).mean()), 6) for k, v in brier.items()}, flush=True)
    print("price", split, {k: round(float(v.mean()), 6) for k, v in win.items()}, flush=True)


def alarms(z, pred, rows):
    law, value, helper = pred

    def example(i):
        f = z["frame"].iloc[i]
        who = z["impact"][i].argmin() if z["impact"][i].min() < 999 else -1
        print(
            "example",
            f.series,
            f.demo,
            f["round"],
            z["tick"][i],
            z["age"][i],
            "K V H target clear fall",
            slot(z["killer"][i]),
            slot(z["victim"][i]),
            slot(who),
            slot(z["foe"][i, who]) if who >= 0 else "-",
            slot(z["cleared"][i]),
            slot(z["attacker"][i]),
            "clocks",
            z["times"][i],
            "old_help",
            round(helper["ferberite"][i], 4),
            "race",
            np.round(law["role"][i], 4),
            "price",
            np.round([value[t][i] for t in ("ferberite", "role")], 4),
            z["win"][i],
            flush=True,
        )

    for model, task, limit in (("ferberite", 2, 0.25), ("role", 2, 0.25), ("role", 1, 0.50), ("role", 3, 0.60)):
        prob = helper["ferberite"] if model == "ferberite" else law[model][:, task]
        take = np.flatnonzero(prob >= limit)
        first = take[np.unique(z["r"][take], return_index=True)[1]]
        ok = first[z["state"][first] == task]
        fail = first[z["state"][first] != task]
        events = np.bincount(z["state"][first], minlength=4)
        lead = z["lag"][ok]
        rows.append(
            dict(
                panel="alarm",
                split="strict",
                scope="first",
                design=model,
                endpoint=NAMES[task],
                n=len(first),
                one=prob[first].mean(),
                two=len(ok) / len(first),
                threshold=limit,
                other=events[0],
                clear=events[1],
                help=events[2],
                fall=events[3],
                rounds=len(np.unique(z["r"])),
                median_s=np.median(lead) / 64,
                lead32=(lead >= 32).sum(),
            )
        )
        print("calls", model, task, len(first), events, prob[first].mean(), np.median(lead) / 64, flush=True)
        if task == 2:
            if model == "ferberite":
                for c in (1, 3):
                    bad = fail[z["state"][fail] == c]
                    if len(bad):
                        example(bad[law["role"][bad, c].argmax()])
            else:
                for candidates in (ok, fail, ok[lead >= 32]):
                    if len(candidates):
                        example(candidates[prob[candidates].argmax()])


def main():
    d, z, e = sample()
    race(z, e)
    banks = signals(z)
    rows = []
    for split, cv in groups(d, z):
        preds = fit(z, banks, cv, split == "strict")
        report(z, preds, split, rows)
        if split == "strict":
            assert abs(((preds[1]["ferberite"] - z["win"]) ** 2).mean() - 0.1653733519) < 1e-7
            alarms(z, preds, rows)
    pd.DataFrame(rows).to_csv(OUT / "akaganeitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
