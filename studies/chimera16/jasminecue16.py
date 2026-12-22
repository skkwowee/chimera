"""Jasmine. Forecast the first shared view and a clean two-player trade.

Development-only Iris observations. For each opposing firearm kill (same
killer and tick collapsed), take survivors from the team of the player
killed. Require a continuing round, a living killer and two living helpers.
At 0, 16 and 32 ticks after the kill retain every such clock with NO
simultaneous sight of the killer by two helpers at samples from tick zero
through that forecast, inclusive. No later participation or duration
needed to qualify. Each forecast concerns one origin. Several origins
in a round can precede the same opportunity. First alerts stop per round.

Label the FIRST later simultaneous sight sampled every 8 ticks through
+64 from the kill. Fix the two best aligned viewers at that sight,
breaking ties by smaller absolute slot. Opening means this pair is
observed. Trade also requires one of them to kill the original killer
by firearm strictly after opening and by +128. Safe also requires BOTH
to avoid death from any source through +128 or round end, whichever
comes first. Every earlier failure, later death or different pair is a
miss for a named Safe forecast. At held inference no event, future sight,
realized pair or end time enters a feature or determines an alert.

Primary at +16: strict 11-state summed Brier (ten possible unordered
pairs of the victim's five-player roster, plus null) on Safe. Fresh
versus Stale retain exactly the same folds, current survivors, resources,
emissions, round clock and kill-time route probes. Fresh refreshes range,
movement, facing, flash and smoke-adjusted rays and separation. Stale uses
kill geometry, or -16 geometry for the original clock. Origin candidates
have to be alive also at the update in either model. Near uses resources,
emissions and current proximity without sight or navigation. Reverse
projects both parties backward by 16 ticks. Forward projects forward
by 16 ticks at each cutoff. Both extrapolate recent movement with a 62.5-unit cap,
freeze smoke, stance and gaze, and can cross walls. These ray probes
are approximate opportunities. No actual gaze, hearing or coordination
is inferred. Dead players cannot be selected.

Logistic opening and direct outcome models, conditional logistic
safe rates given an opening, and a softmax allocating opening
mass all fit only within training folds. Compute all ten possible prices
at inference and multiply pair probabilities by their conditional rates.
Direct uses a single outcome model multiplied by the same opening name
probability. Wrong rotates the latter within eligible pairs. Uniform
shares opening mass equally. Flat prices use training means. Named and
occurrence rows score every eligible clock. Positive gain reduces Brier.
Series intervals resample entire series at fixed forecasts. Strict holds
out teams, map and event. Overlapping transfers and all other comparisons
are exploratory. First is a single earliest eligible pause per round.
One and Many split opportunities by number of available teammate pairs.
Projected calls use a physical rule instead of a probability cutoff.
Call the two best aligned projected viewers at the first clock per round
with at least two of them. Gain there is binary Brier improvement for
that exact name compared with Fresh, not precision gain. Reliability
rows use lower bin edges for the top name on every eligible clock.
Gain there is observed frequency minus forecast. ECE is for occurrence
and Top ECE is for the highest-probability pair. Timing is measured only among true alerts. Budget100 uses
held round maxima to set volume retrospectively. Other thresholds fixed.
"""

import numpy as np
import pandas as pd
from iriscue16 import OUT, data, geometry, sight_frames, stats, unit
from quincecue16 import logistic, normalize, odds
from redbudcue16 import identity
from scipy.special import expit

J, K = np.triu_indices(5, 1)


def label(z, t, left):
    h = t["h"]
    n = len(h)
    row = np.arange(n)
    visible = (left[:, :, :, 3] > 0) & t["mates"][:, None]
    dual = (visible.sum(2) >= 2) & (z["remaining"][h, None] > np.arange(9) * 8)
    idx = dual.argmax(1)
    yes = dual.any(1)
    when = np.where(yes, idx * 8, 999)
    pair = np.argsort(np.where(visible[row, idx], -left[row, idx, :, 6], 2), axis=1, kind="stable")[:, :2]
    pair.sort(1)
    slot = (pair[:, 0, None] % 5 == J) & (pair[:, 1, None] % 5 == K)
    assert slot[yes].sum(1).min() == 1
    name = slot.argmax(1)
    finish = t["target"]["trade"]
    trade = yes & (finish < 999) & (finish > when) & (t["trader"][:, None] == pair).any(1)
    gone = t["death"][row[:, None], pair].min(1)
    safe = trade & (gone > 128)
    through = trade & (gone > finish)
    start = z["tick"][h]
    r = z["r"][h]
    # Retain overlapping forecast opportunities. Confirm unique activations
    # reproduce Iris under its earliest-origin post-activation merge.
    ids = np.flatnonzero(yes)
    order = ids[np.lexsort((start[ids], t["hero"][ids], (start + when)[ids], r[ids]))]
    _, keep = np.unique(np.c_[r, start + when, t["hero"]][order], axis=0, return_index=True)
    assert len(keep) == 221 and trade[order[keep]].sum() == 134
    return dict(open=yes, trade=trade, safe=safe, through=through, when=when, finish=finish, pair=pair, name=name)


def history(z, t, age):
    if not age:
        return t["events"]
    h = t["h"]
    r = z["r"][h]
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    size = hi - lo
    k = np.repeat(np.arange(len(r)), size)
    ids = np.arange(len(k)) + np.repeat(lo - size.cumsum() + size, size)
    at = ev[ids, 1] - z["tick"][h[k]]
    ok = (at > age - 32) & (at <= age)
    ix = k[ok]
    dt = age - at[ok]
    i, j, gun, kind, hp = ev[ids[ok], 2:].T
    hit = (kind == 0) & (i >= 0) & (j >= 0) & (gun == 1) & (hp > 0) & (i // 5 != j // 5)
    fire = (kind == 2) & (gun == 1) & (i >= 0)
    step = (kind == 3) & (i >= 0)
    hero = t["hero"][ix]
    signals = np.zeros((len(r), 10, 8))
    for col, (valid, actor) in enumerate(
        ((fire, i), (step, i), (hit, i), (hit, j), (hit & (j == hero), i), (hit & (i == hero), j))
    ):
        np.add.at(signals[:, :, col], (ix[valid], actor[valid]), 1)
        if col in (0, 4):
            np.maximum.at(signals[:, :, 6 + (col == 4)], (ix[valid], actor[valid]), (32 - dt[valid]) / 32)
    return signals


def clock(z, t, w, age, left, right):
    h = t["h"]
    e = t["hero"]
    k = 3 + age // 8
    x = z["grid"][h, k]
    live = x[:, :, 5] > 0
    mates = t["mates"] & live
    mask = (z["remaining"][h] > age) & live[np.arange(len(h)), e] & (mates.sum(1) >= 2) & (w["when"] > age)
    sel = np.flatnonzero(mask)
    s = history(z, t, age)[sel]
    h, e, m, x = h[sel], e[sel], mates[sel], x[sel]
    team = (1 - e // 5) * 5
    b, c = team[:, None] + J, team[:, None] + K
    row = np.arange(len(sel))
    u = row[:, None]
    valid = m[u, b] & m[u, c]
    y = {k: a[sel] for k, a in w.items()}
    assert valid[row[y["open"]], y["name"][y["open"]]].all()
    print("clock", age, len(sel), [int(y[k].sum()) for k in ("open", "trade", "through", "safe")], flush=True)
    return dict(sel=sel, h=h, e=e, m=m, b=b, c=c, x=x, age=age, s=s, ok=valid, yes=y["open"], outcome=y["name"], y=y)


def state(z, a, left, right):
    sel, h, e, m, b, c, x, age, s, ok = (a[k] for k in ("sel", "h", "e", "m", "b", "c", "x", "age", "s", "ok"))
    row = np.arange(len(e))
    u = row[:, None]
    k = 3 + age // 8
    hero = x[row, e]
    route = z["paths"][h[:, None], 5 * np.arange(10) + e[:, None] % 5, 0]

    def summary(*terms):
        return np.concatenate([np.sort(np.where(m, v, 0), axis=1)[:, -2:] for v in terms], 1)

    def pairs(*terms):
        return np.stack([func(v[u, b], v[u, c]) for v in terms for func in (np.minimum, np.maximum)], 2)

    actor = np.c_[
        z["seconds"][h], e < 5, m.sum(1), (x[:, :, 5] > 0).sum(1), hero[:, [5, 7, 8, 9, 10, 13, 14]], s[row, e, :4]
    ]
    common = [
        x[:, :, 5],
        x[:, :, 7],
        (x[:, :, 8] > 0) & (x[:, :, 9] == 0),
        s[:, :, 0],
        s[:, :, 1],
        s[:, :, 4],
        s[:, :, 5],
    ]

    def bundle(now, previous, g, back, near=False, probe=None):
        delta = now[:, :, :3] - now[row, e, None, :3]
        direction = unit(delta)
        dist = np.exp(-np.linalg.norm(delta, axis=2) / 600)
        motion = now[:, :, :3] - previous[:, :, :3]
        speed = np.linalg.norm(motion, axis=-1).clip(max=75)
        approach = (-(motion - motion[row, e, None]) * direction).sum(-1).clip(-125, 125)
        terms = common + [dist, speed, 125 + approach]
        if not near:
            terms.extend(
                [
                    g[:, :, 1],
                    g[:, :, 2],
                    g[:, :, 3],
                    g[:, :, 4],
                    g[:, :, 6],
                    back[:, :, 3],
                    back[:, :, 6],
                    route[:, :, 1],
                    route[:, :, 5],
                    route[:, :, 11],
                ]
            )
        if probe is not None:
            terms.extend([probe[:, :, 3], probe[:, :, 6]])
        all_x = np.c_[actor, summary(*terms)]
        name = pairs(*terms)
        angle = np.linalg.norm(direction[u, b] - direction[u, c], axis=-1) / 2
        # Angular separation at the actual cutoff, not the realized opening.
        skill = pairs(dist, x[:, :, 5], s[:, :, 0])
        if not near:
            bonus = np.stack([angle, np.minimum(route[u, b, 11], route[u, c, 11]) * angle], axis=2)
            name = np.concatenate([name, bonus], 2)
            all_x = np.c_[all_x, (bonus * ok[:, :, None]).max(1)]
            skill = np.concatenate([skill, pairs(g[:, :, 6], back[:, :, 6]), angle[:, :, None]], 2)
        price = np.concatenate([np.broadcast_to(actor[:, None, [0, 1, 2, 4, 5, 9]], (*ok.shape, 6)), skill], 2)
        return all_x, name, price

    past = z["grid"][h, k - 2]
    g = left[sel, age // 8]
    back = right[sel, age // 8]
    lower = z["grid"][h, 0]
    if age == 0:
        p, q = z["geom"][h, 0], z["grid"][h, 1]
        stale = bundle(q, lower, p[row, :, e], p[row, e])
    else:
        stale = bundle(z["grid"][h, 3], z["grid"][h, 1], left[sel, 0], right[sel, 0])
    features = dict(fresh=bundle(x, past, g, back), stale=stale, near=bundle(x, past, g, back, True))
    a["probes"] = {}
    shifts = x[:, :, :3] - past[:, :, :3]
    shifts *= np.minimum(1, 62.5 / np.linalg.norm(shifts, axis=2, keepdims=True).clip(min=1))
    sample = np.repeat(x[:, None], 2, axis=1)
    sample[:, :, :, :3] += shifts[:, None] * np.array([1, -1], dtype="f")[None, :, None, None]
    rays = geometry(z["frame"], sample, h, np.broadcast_to((z["seconds"][h] + age / 64)[:, None], (len(h), 2)))
    for idx, key in enumerate(("forward", "reverse")):
        a["probes"][key] = rays[row, idx, :, e]
        features[key] = bundle(x, past, g, back, probe=a["probes"][key])
    return features


def shifted(prob, ok):
    # Exact permutation of live pair mass on each clock.
    slots = np.arange(ok.shape[1])
    valid = np.sort(np.where(ok, slots, len(slots)), axis=1)
    rank = ok.cumsum(1) % ok.sum(1, keepdims=True)
    other = valid[np.arange(len(ok))[:, None], rank]
    return np.where(ok, prob[np.arange(len(ok))[:, None], other], 0)


def prices(x, held, train, a):
    actual = np.flatnonzero(train & a["yes"])
    f = x[actual, a["outcome"][actual]]
    new = x[held].reshape(-1, x.shape[-1])
    normal = normalize(np.concatenate([f, new]), np.arange(len(f)))
    yes = a["y"]["safe"][actual]
    if yes.sum() == 0 or yes.all():
        return np.full((held.sum(), 10), (yes.sum() + 1) / (len(yes) + 2))
    beta = logistic(normal[: len(f)], yes, penalty=100)
    return expit(normal[len(f) :] @ beta).reshape(-1, 10)


def forecasts(a, z, split, fields):
    h = a["h"]
    yes = a["yes"]
    safe = a["y"]["safe"]
    eligible = a["ok"]
    train = z["train"][split][:, h]
    held = z["test"][split][:, h]
    mask = held.any(0)
    assert held.sum(0).max() == 1 and not (train & held).any()
    opening = {}
    saved = {}
    price = {}
    names = list(fields) if split == "strict" else ["fresh", "stale", "forward", "reverse"]
    for name in names:
        opening[name] = np.zeros_like(eligible, float)
        saved[name] = np.zeros_like(eligible, float)
        price[name] = np.zeros_like(eligible, float)
    for name in ("direct", "flat", "uniform"):
        saved[name] = np.zeros_like(eligible, float)
    for tr, te in zip(train, held, strict=True):
        if not te.any():
            continue
        for name in names:
            base, player, resource = fields[name]
            p = odds(base, tr, te, yes, penalty=100)
            q = identity(player, tr, te, a)
            g = prices(resource, te, tr, a)
            price[name][te] = g
            opening[name][te] = p[:, None] * q
            saved[name][te] = opening[name][te] * g
            if name == "fresh":
                amt = odds(base, tr, te, safe, penalty=100)
                saved["direct"][te] = amt[:, None] * q
                rate = (safe[tr].sum() + 1) / (yes[tr].sum() + 2)
                saved["flat"][te] = opening[name][te] * rate
                saved["uniform"][te] = (
                    saved[name][te].sum(1, keepdims=True) * eligible[te] / eligible[te].sum(1, keepdims=True)
                )
    if split == "strict":
        opening["uniform"] = opening["fresh"].sum(1, keepdims=True) * eligible / eligible.sum(1, keepdims=True)
        for bank in (opening, saved):
            bank["wrong"] = shifted(bank["fresh"], eligible)
        saved["old_open"] = opening["stale"] * price["fresh"]
        saved["old_price"] = opening["fresh"] * price["stale"]
    for bank in (opening, saved):
        for p in bank.values():
            assert (p >= 0).all() and p.sum(1).max() <= 1 + 1e-10 and not p[~eligible].any()
    return mask, opening, saved


def ece(p, y):
    # Fixed probability cuts resolve the much larger low-probability mass.
    bins = np.searchsorted([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5], p)
    return np.abs(np.bincount(bins, weights=p - y)).sum() / len(p)


def compare(d, a, task, split, mask, bank, rows):
    y = a["y"][task]
    order = a["outcome"]
    truth = np.eye(10)[order] * y[:, None]
    scopes = {"all": mask}
    _, first = np.unique(d[["series", "demo", "round"]].astype(str).agg("/".join, axis=1).to_numpy(), return_index=True)
    # Clock order within the same round is chronological in the Iris data.
    chosen = np.zeros(len(d), bool)
    chosen[first] = True
    if split == "strict":
        scopes.update(first=mask & chosen, one=mask & (a["ok"].sum(1) == 1), many=mask & (a["ok"].sum(1) > 1))
    for kind in ("named", "occurrence"):
        loss = {}
        nll = {}
        for name, q in bank.items():
            p = q.sum(1)
            loss[name] = (p - y) ** 2
            if kind == "named":
                loss[name] += ((q - truth) ** 2).sum(1)
            nll[name] = -np.log(np.where(y, (q * truth).sum(1) if kind == "named" else p, 1 - p).clip(min=1e-12))
        for tag, ix in scopes.items():
            for ref in bank:
                if ref == "fresh" or (tag != "all" and ref != "stale"):
                    continue
                if kind == "occurrence" and ref in ("uniform", "wrong"):
                    continue
                f = bank["fresh"][ix]
                p = f.sum(1)
                b = bank[ref][ix].sum(1)
                actual = y[ix]
                named = (f.argmax(1) == order[ix]) & actual
                improvement = loss[ref][ix] - loss["fresh"][ix]
                rows.append(
                    dict(
                        task=task,
                        scope=tag,
                        split=split,
                        age=a["age"],
                        score_type=kind,
                        model="fresh",
                        ref=ref,
                        n=ix.sum(),
                        hits=actual.sum(),
                        named=named.sum(),
                        rate=actual.mean(),
                        forecast=p.mean(),
                        prior=b.mean(),
                        ece=ece(p, actual),
                        top_ece=ece(f.max(1), named),
                        nll=nll["fresh"][ix].mean(),
                        nll_gain=(nll[ref][ix] - nll["fresh"][ix]).mean(),
                        prior_score=loss[ref][ix].mean(),
                        score=loss["fresh"][ix].mean(),
                        gain=improvement.mean(),
                        **stats(d.iloc[ix], improvement),
                    )
                )
                if tag == "all" and kind == "named" and (ref == "stale" or (split == "strict" and task == "safe")):
                    print(
                        "score",
                        a["age"],
                        task,
                        split,
                        ref,
                        ix.sum(),
                        actual.sum(),
                        named.sum(),
                        round(p.sum(), 2),
                        round(rows[-1]["prior_score"], 7),
                        round(rows[-1]["score"], 7),
                        round(improvement.mean(), 7),
                        round(rows[-1]["series_low"], 7),
                        round(rows[-1]["series_high"], 7),
                        flush=True,
                    )


def calls(z, a, task, mask, bank, rows):
    y = a["y"]
    age = a["age"]
    r = z["r"][a["h"]]
    tick = z["tick"][a["h"]] + age
    for name, prob in bank.items():
        if name not in ("fresh", "stale", "direct", "forward", "near"):
            continue
        choice = prob.argmax(1)
        top = prob.max(1)
        peak = np.zeros(r.max() + 1)
        np.maximum.at(peak, r[mask], top[mask])
        for label, level in [("first", x) for x in (0.02, 0.05, 0.1, 0.2, 0.3)] + [("budget100", np.sort(peak)[-100])]:
            pick = np.flatnonzero(mask & (top >= level))
            if not len(pick):
                continue
            order = pick[np.lexsort((a["e"][pick], -top[pick], tick[pick], r[pick]))]
            idx = order[np.unique(r[order], return_index=True)[1]]
            correct = y["open"] & (choice == a["outcome"])
            ok = idx[correct[idx] & y[task][idx]]
            trade = idx[correct[idx] & y["trade"][idx]]
            lead = (y["when"][ok] - age) / 64
            payoff = (y["finish"][trade] - age) / 64
            secure = idx[correct[idx] & y["safe"][idx]]
            secured = (y["finish"][secure] - age) / 64
            rows.append(
                dict(
                    task=task + "_alert",
                    age=age,
                    scope=label,
                    split="strict",
                    model=name,
                    threshold=level,
                    n=len(idx),
                    hits=len(ok),
                    rate=len(ok) / len(idx),
                    forecast=top[idx].mean(),
                    no_open=(~y["open"][idx]).sum(),
                    wrong=(y["open"][idx] & ~correct[idx]).sum(),
                    no_trade=(correct[idx] & ~y["trade"][idx]).sum(),
                    lost=len(trade) - len(secure),
                    trade=len(trade),
                    safe=len(secure),
                    lead=np.median(lead) if len(lead) else np.nan,
                    half=(lead >= 0.5).sum(),
                    trade_lead=np.median(payoff) if len(payoff) else np.nan,
                    safe_lead=np.median(secured) if len(secured) else np.nan,
                    second=(secured >= 1).sum(),
                )
            )
            assert sum(rows[-1][k] for k in ("no_open", "wrong", "no_trade", "lost", "safe")) == len(idx)
            if label == "budget100" and name == "fresh":
                print(
                    "alerts",
                    age,
                    task,
                    len(idx),
                    len(ok),
                    round(top[idx].sum(), 1),
                    len(trade),
                    len(secure),
                    round(rows[-1]["lead"], 3),
                    round(rows[-1]["safe_lead"], 3),
                    flush=True,
                )
                if task != "safe":
                    continue
                for kind, v in dict(
                    safe=correct & y["safe"], miss=~y["open"], lost=correct & y["trade"] & ~y["safe"]
                ).items():
                    q = idx[v[idx]]
                    for j in q[np.argsort(-top[q])[:2]]:
                        h = a["h"][j]
                        d = z["frame"].iloc[h]
                        c = choice[j]
                        print(
                            "case",
                            age,
                            kind,
                            r[j],
                            tick[j],
                            d.demo,
                            d["round"],
                            a["e"][j],
                            a["b"][j, c],
                            a["c"][j, c],
                            round(top[j], 5),
                            round(bank["stale"][j, c], 5),
                            y["when"][j],
                            y["finish"][j],
                            flush=True,
                        )


def projected_calls(z, a, d, split, mask, opening, safe, rows):
    # Deterministic pair: issue immediately if two currently living
    # candidates have projected sight, ranking by estimated aim.
    r = z["r"][a["h"]]
    tick = z["tick"][a["h"]] + a["age"]
    y = a["y"]
    for key, probe in a["probes"].items():
        visible = (probe[:, :, 3] > 0) & a["m"]
        pair = np.sort(np.argsort(np.where(visible, -probe[:, :, 6], 1), axis=1, kind="stable")[:, :2], axis=1)
        names = (a["b"] == pair[:, 0, None]) & (a["c"] == pair[:, 1, None])
        choice = names.argmax(1)
        enough = (visible.sum(1) >= 2) & mask
        assert names[enough].sum(1).min(initial=1) == 1
        if not enough.any():
            continue
        q = np.flatnonzero(enough)
        order = q[np.lexsort((a["e"][q], tick[q], r[q]))]
        ix = order[np.unique(r[order], return_index=True)[1]]
        landed = y["open"] & (choice == y["name"])
        for task, source, desired in (("open", opening, y["open"]), ("safe", safe, y["safe"])):
            answers = landed & desired
            good = ix[answers[ix]]
            actual = answers[ix].astype(float)
            p = source[key][ix, choice[ix]]
            ref = source["fresh"][ix, choice[ix]]
            delta = (actual - ref) ** 2 - (actual - p) ** 2
            trade = ix[landed[ix] & y["trade"][ix]]
            survivors = ix[landed[ix] & y["safe"][ix]]
            lead = (y["when"][good] - a["age"]) / 64
            payoff = (y["finish"][trade] - a["age"]) / 64
            saved = (y["finish"][survivors] - a["age"]) / 64
            rows.append(
                dict(
                    task=task + "_projected",
                    split=split,
                    model=key,
                    ref="fresh",
                    age=a["age"],
                    scope="first",
                    n=len(ix),
                    hits=len(good),
                    rate=actual.mean(),
                    forecast=p.mean(),
                    prior=ref.mean(),
                    gain=delta.mean(),
                    prior_score=((actual - ref) ** 2).mean(),
                    score=((actual - p) ** 2).mean(),
                    **stats(d.iloc[ix], delta),
                    no_open=(~y["open"][ix]).sum(),
                    wrong=(y["open"][ix] & ~landed[ix]).sum(),
                    no_trade=(landed[ix] & ~y["trade"][ix]).sum(),
                    lost=len(trade) - len(survivors),
                    trade=len(trade),
                    safe=len(survivors),
                    lead=np.median(lead) if len(lead) else np.nan,
                    half=(lead >= 0.5).sum(),
                    trade_lead=np.median(payoff) if len(payoff) else np.nan,
                    safe_lead=np.median(saved) if len(saved) else np.nan,
                    second=(saved >= 1).sum(),
                )
            )
            if split == "strict":
                print(
                    "projected",
                    a["age"],
                    key,
                    task,
                    len(ix),
                    len(good),
                    round(p.sum(), 1),
                    round(ref.sum(), 1),
                    round(rows[-1]["lead"], 3),
                    flush=True,
                )
                if key == "forward" and task == "safe":
                    for j in good[np.argsort(-y["finish"][good])[:2]]:
                        print(
                            "projected case",
                            r[j],
                            tick[j],
                            a["e"][j],
                            pair[j],
                            round(source[key][j, choice[j]], 5),
                            y["when"][j] - a["age"],
                            y["finish"][j] - a["age"],
                            flush=True,
                        )


def reliability(a, d, task, bank, mask, rows):
    for k in ("fresh", "forward"):
        scores = bank[k]
        p = scores.max(1)
        correct = a["y"][task] & (scores.argmax(1) == a["outcome"])
        groups = np.searchsorted([0.01, 0.02, 0.05, 0.10, 0.20], p, side="right")
        for tag, threshold in enumerate((0, 0.01, 0.02, 0.05, 0.10, 0.20)):
            ix = mask & (groups == tag)
            if not ix.any():
                continue
            err = correct[ix] - p[ix]
            rows.append(
                dict(
                    task=task + "_reliability",
                    split="strict",
                    age=a["age"],
                    model=k,
                    scope="bin",
                    threshold=threshold,
                    n=ix.sum(),
                    hits=correct[ix].sum(),
                    rate=correct[ix].mean(),
                    forecast=p[ix].mean(),
                    gain=err.mean(),
                    **stats(d.iloc[ix], err),
                )
            )


def main():
    z, t = data()
    left, right = sight_frames(z, t)
    w = label(z, t, left)
    rows = []
    for age in (16, 0, 32):
        a = clock(z, t, w, age, left, right)
        d = z["frame"].iloc[a["h"]]
        fields = state(z, a, left, right)
        for split in z["train"]:
            mask, opening, safe = forecasts(a, z, split, fields)
            projected_calls(z, a, d, split, mask, opening, safe, rows)
            for task, bank in (("safe", safe), ("open", opening)):
                compare(d, a, task, split, mask, bank, rows)
                if split == "strict":
                    calls(z, a, task, mask, bank, rows)
                    reliability(a, d, task, bank, mask, rows)
    pd.DataFrame(rows).to_csv(OUT / "jasminecue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
