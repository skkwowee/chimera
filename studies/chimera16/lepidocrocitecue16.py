"""Lepidocrocite. Can the pair convert a nonlethal helper hit?

Development only. Start with Akaganeite's 173 observations of a
previously quiet helper H hitting a named rival R before original
gun killer K clears one or suffers a gun death. Now move the clock
to the observed H impact itself, using the whole tick. Group repeats
by round, initiating kill tick and killer, H, R and hit tick. Of 118
distinct impacts, 31 already saw R die and one nonlethal impact spent
the entire two-second window. Score the 86 remaining opportunities.
No required future round length or action. The results apply from
the impact tick onward. The earlier clock remains a separate task.

For transfer, train on other gun kills followed within 127 ticks by
nonlethal teammate gun damage to any opponent. Require all three live
through the hit tick and a pose from an already observed preplant
anchor at most 31 ticks old. Qualifying poses can be postplant. Keep
repeat hits, including different initiating kills. The broad pool
includes the quiet cases, but never trains on held demos. Restricted
refits its tactical heads on quiet cases only, First_train on the
first broad opportunity per round. First and Broad_first evaluate
the earliest qualifying hit per round, breaking ties by earlier kill
then input order. The quiet cases have poses at most four ticks old.
Roll HP forward with recorded damage. Use the sampled orientation,
resources, estimated smoke and map lines, with action reports through
impact. No anchor from the future and no evidence of perception.

After the hit through K's original kill +128 ticks or round end,
predict the first of H or K gun-killing R, either H or K dying from
any cause, or Other (R dies another way, ties, no resolution).
Later casualties don't undo a conversion. Separate H and K deaths
in the descriptive counts. Stage predicts conversion, K given
conversion and interruption given no conversion. Normalized rescales
four independent binary models. Round-win forecasts marginalize the
held class probabilities against a training-only model conditioned
on conversion or interruption plus resources. Distinct prices K
and H separately. Direct uses the full tactical inputs to forecast
victory outright. Simple uses just resources and clocks. Oracle
prices hindsight results. No claims about what saved a player or
caused a round win.

Core uses resources and clock. Activity adds shot recency, burst,
wound history, hit size, clip and stance. Helper and Killer add
one duel's range, mutual lines, aim and pressure from others. Angles
uses both. Wrong exchanges K and H headings at their own locations,
Stale uses all players’ earlier headings (8 or more ticks ago).
Lines retains only range and lines on top of Activity. Target adds
R's directional terms and pressure from outsiders to Lines.
Motion adds pairwise radial and lateral strides to Angles.

Summed Brier is over four branches. Change is first loss minus
second. Strict omits both teams, event and map. Teams allows map.
Maps excludes only the map. Intervals use 10,000 whole-series
resamples with predictions fixed. Repeated episodes, exploratory
comparisons. Alerts use first qualifying threshold crossing per
round and lead in seconds on hits. Selected examples for offline
spectator review only. Never give unseen enemy details as advice.
"""

import numpy as np
import pandas as pd
from akaganeitecue16 import OUT, binary, degrees, design, expit, groups, logistic, race, sample, slot, summarize, window
from ferberitecue16 import history, sight


def key(r, start, k, h, target, t):
    return pd.MultiIndex.from_arrays((r, start, k, h, target, t))


def broad():
    d, z, e = sample()
    race(z, e)
    a, h0 = np.where((z["state"] == 2)[:, None] & z["first"])
    marks = key(z["r"][a], z["tick"][a] - z["age"][a], z["killer"][a], h0, z["foe"][a, h0], z["tick"][a] + z["lag"][a])
    # Training pool includes teammates who were active before the hit.
    _, _, p, q, gun, kind, _ = e.T
    deaths = (q >= 0) & (kind == 1)
    stamp = np.full((len(d), 10), 10**8)
    np.minimum.at(stamp, (e[deaths, 0], q[deaths]), e[deaths, 1])
    kills = e[deaths & (gun == 1) & (p >= 0) & (p // 5 != q // 5)]
    i, ev = window(e, kills[:, 0], kills[:, 1], 128)
    k = kills[i, 2]
    r, t, h, target, gun, kind, dmg = ev.T
    mask = (
        (gun == 1)
        & (kind == 0)
        & (dmg > 0)
        & (h >= 0)
        & (target >= 0)
        & (h != k)
        & (k // 5 == h // 5)
        & (k // 5 != target // 5)
    )
    start = kills[i, 1]
    r, start, k, h, target, t = [v[mask] for v in (r, start, k, h, target, t)]
    keys = key(r, start, k, h, target, t)
    use = ~keys.duplicated()
    keys = keys[use]
    assert marks.isin(keys).all()
    weights = np.bincount(keys.get_indexer(marks), minlength=len(keys))
    r, start, k, h, target, t = [v[use] for v in (r, start, k, h, target, t)]

    def reasons(a):
        return [int(weights[a].sum()), int(((weights > 0) & a).sum())]

    alive = (stamp[r, k] > t) & (stamp[r, h] > t) & (stamp[r, target] > t)
    print(
        "clocks and unique hits",
        reasons(alive),
        "all",
        reasons(t > 0),
        "target dead",
        reasons(stamp[r, target] <= t),
        "helper gone",
        reasons(stamp[r, h] <= t),
        "killer gone",
        reasons(stamp[r, k] <= t),
        "n",
        alive.sum(),
        flush=True,
    )
    b = history()
    off = b["off"]
    # Only previously observed anchors. Fetch their most recent pose and
    # the previous sample of that same anchor for movement.
    a, j = np.where((off >= 0) & (b["remaining"][:, None] >= off))
    ts = b["r"][a] * 10**7 + b["tick"][a] + off[j]
    keys, idx = np.unique(ts, return_index=True)
    ref = r * 10**7 + t
    pos = np.searchsorted(keys, ref, side="right") - 1
    lag = ref - keys[pos]
    print(
        "matched old",
        reasons(alive & (lag > 15)),
        reasons(alive & (lag > 31)),
        "lag",
        np.unique(lag[alive & (weights > 0)], return_counts=True),
        flush=True,
    )
    assert reasons(alive) == [123, 87]
    assert not (alive & (weights > 0) & (lag > 4)).any()
    keep = alive & (pos >= 0) & (lag <= 31) & (t < start + 128)
    print("after", reasons(keep), "training", keep.sum(), flush=True)
    r, start, k, h, target, t, w, lag, pos = [v[keep] for v in (r, start, k, h, target, t, weights, lag, pos)]
    a, j = a[idx[pos]], j[idx[pos]]
    x = b["x"][a, j]
    prior = np.searchsorted(off, off[j] - 8, side="right") - 1
    old = b["x"][a, prior]
    dt = off[j] - off[prior]
    assert (dt >= 8).all()
    frame = d.iloc[r].reset_index(drop=True)
    frame["seconds"] = (t - lag - b["start"][a]) / 64
    win = frame.win.to_numpy() == (k < 5)
    return (
        d,
        e,
        dict(frame=frame, r=r, start=start, k=k, h=h, target=target, t=t, w=w, lag=lag, x=x, old=old, dt=dt, win=win),
    )


def outcomes(z, e):
    r, t, start, k, h, target = (z[a] for a in ("r", "t", "start", "k", "h", "target"))
    i, ev = window(e, r, t, start + 128 - t)
    _, tick, src, dst, gun, kind, _ = ev.T

    def first(mask):
        out = np.full(len(r), 999)
        np.minimum.at(out, i[mask], tick[mask] - t[i[mask]])
        return out

    dead = kind == 1
    down = dead & (dst == target[i])
    hk = down & (src == h[i]) & (gun == 1)
    kk = down & (src == k[i]) & (gun == 1)
    times = np.c_[
        first(hk), first(kk), first(dead & (dst == h[i])), first(dead & (dst == k[i])), first(down & ~hk & ~kk)
    ]
    lead = times.min(1)
    state = np.where((times == lead[:, None]).sum(1) == 1, 1 + times.argmin(1), 0)
    finish = (state == 1) | (state == 2)
    z.update(state=state, finish=finish, lead=lead, times=times)
    for name, mask in (("all", np.ones(len(r), bool)), ("target", z["w"] > 0)):
        print(
            name,
            "rounds",
            len(np.unique(r[mask])),
            "states",
            np.bincount(state[mask]),
            "win",
            np.bincount(state[mask], z["win"][mask]),
            "ties",
            ((state[mask] == 0) & (lead[mask] < 999)).sum(),
            "lead",
            np.median(lead[mask & finish]) / 64,
            "weighted",
            np.bincount(state[mask], z["w"][mask]),
            flush=True,
        )


def features(z, e):
    r, t, start, k, h, target, x, old, lag = (z[a] for a in ("r", "t", "start", "k", "h", "target", "x", "old", "lag"))
    n = len(r)
    u = np.arange(n)
    # Event roll-forward for health only. The angles and resources
    # otherwise retain the last observed pose. No future anchors.
    i, ev = window(e, r, t - 64, 64)
    _, tick, src, dst, gun, kind, dmg = ev.T
    delta = t[i] - tick
    hp = x[:, :, 5].copy()
    damage = (kind == 0) & (dmg > 0) & (dst >= 0)
    later = delta < lag[i]
    q = damage & later
    np.add.at(hp, (i[q], dst[q]), -dmg[q])
    q = (kind == 1) & later & (dst >= 0)
    hp[i[q], dst[q]] = 0
    hp = hp.clip(0, 100)
    print("resource check", np.min(hp[u, h]), np.min(hp[u, target]), np.min(hp[u, k]), flush=True)
    assert np.all((hp[u, h] > 0) & (hp[u, target] > 0) & (hp[u, k] > 0))
    z["hp"] = hp[u, target]
    live = hp > 0
    same = k[:, None] // 5 == np.arange(10) // 5

    def total(mask, val):
        return np.bincount(i[mask], val[mask], minlength=n)

    landed = damage & (gun == 1) & (src == h[i]) & (dst == target[i])
    amount = total(landed & (delta == 0), dmg)
    prior = total(landed & (delta > 0) & (delta <= 24), dmg)
    assert (amount > 0).all()
    shot = (kind == 2) & (gun == 1) & (src >= 0)
    previous = np.full_like(hp, 999)
    np.minimum.at(previous, (i[shot], src[shot]), delta[shot])
    fire = np.exp(-previous / 12)
    vol = np.zeros_like(hp)
    burst = shot & (delta <= 16)
    np.add.at(vol, (i[burst], src[burst]), 1)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    tm = start + 128 - t
    core = [t - start, tm <= 8, np.log1p(tm), lag == 0, lag / 8, z["frame"].seconds.to_numpy() / 90, k < 5, x[u, h, 13]]
    for side in (same & live, ~same & live):
        core.extend([side.sum(1), (side * hp).sum(1) / 100, (side * x[:, :, 7]).sum(1) / 4500, (side * ready).sum(1)])
    for a in (h, k, target):
        core.extend([hp[u, a] / 100, x[u, a, 7] / 4500, ready[u, a], x[u, a, 14] > 0])
    core = np.column_stack(core)
    bulk = [amount / 100, prior / 100, hp[u, target] <= amount, np.log1p(hp[u, target] / amount), hp[u, target] <= 25]
    for a in (h, k, target):
        bulk.extend([fire[u, a], vol[u, a], x[u, a, 8].clip(0, 30), x[u, a, 8] <= 3, x[u, a, 10], x[u, a, 11]])
    for a, b in ((k, target), (target, k), (target, h)):
        hit = damage & (src == a[i]) & (dst == b[i])
        bulk.append(total(hit, np.exp(-delta / 16)))
    static = np.c_[core, np.column_stack(bulk)]
    seen = sight(dict(cur=x, live=live, frame=z["frame"]))
    vel = (x[:, :, :3] - old[:, :, :3]) * 8 / z["dt"][:, None, None]

    # Controls retain obstacles, resources and event reports but change
    # the headings used to calculate angular errors.
    def angles(form):
        xx = x.copy()
        if form == "stale":
            xx[:, :, 3:5] = old[:, :, 3:5]
        if form == "wrong":
            xx[u, h, 3:5] = x[u, k, 3:5]
            xx[u, k, 3:5] = x[u, h, 3:5]
        err = degrees(xx)
        gap = xx[:, None, :, :3] - xx[:, :, None, :3]
        dist = np.linalg.norm(gap, axis=3)
        alignment = np.exp(-err / 10)
        fine = np.exp(-err / 3.5)
        # Pressure excludes dead players, teammates and the named duel.
        danger = alignment * seen
        pull = danger * (0.3 + 0.7 * fire[:, :, None])

        def pair(a, b):
            terms = [np.exp(-dist[u, a, b] / 650)]
            for j, l in ((a, b), (b, a)):
                clear = seen[u, j, l]
                f = alignment[u, j, l]
                outside = np.arange(10) != l[:, None]
                terms.extend(
                    [
                        clear,
                        f,
                        fine[u, j, l],
                        clear * f,
                        clear * f * fire[u, j],
                        (pull[u, :, j] * outside).max(1),
                        (danger[u, j, :] * outside).max(1),
                    ]
                )
            return np.column_stack(terms)

        return pair(h, target), pair(k, target)

    def step():
        terms = []
        for a, b in ((h, target), (k, target), (target, h), (target, k)):
            g = x[u, b, :3] - x[u, a, :3]
            d = np.linalg.norm(g, axis=1).clip(1)
            stride = (vel[u, a] * g).sum(1) / d
            speed = np.linalg.norm(vel[u, a], axis=1)
            lateral = np.sqrt((speed**2 - stride**2).clip(0))
            terms.extend([speed / 30, lateral / 30, np.maximum(stride, 0) / 30, np.maximum(-stride, 0) / 30])
        return np.column_stack(terms)

    hh, kk = angles("now")
    forms = {
        "core": core,
        "activity": static,
        "helper": np.c_[static, hh],
        "killer": np.c_[static, kk],
        "angles": np.c_[static, hh, kk],
    }
    forms["lines"] = np.c_[static, hh[:, [0, 1, 8]], kk[:, [0, 1, 8]]]
    forms["target"] = np.c_[forms["lines"], hh[:, 9:], kk[:, 9:]]
    for tag in ("stale", "wrong"):
        a, b = angles(tag)
        forms[tag] = np.c_[static, a, b]
    forms["motion"] = np.c_[forms["angles"], step()]
    assert all(np.isfinite(v).all() for v in forms.values())
    z["h_aligned"] = hh[:, 4]
    z["k_aligned"] = kk[:, 4]
    return forms


def fit(z, forms, cv, wide):
    n = len(z["r"])
    race = z["state"]
    finish = z["finish"]
    win = z["win"]
    relay = race == 2
    fail = (race == 3) | (race == 4)
    values = {}

    # Four mutually exclusive states, plus any conversion and round victory.
    def save(name, te, mass, price):
        if name not in values:
            values[name] = np.full((n, 6), np.nan)
        values[name][te] = np.c_[mass, mass[:, 0] + mass[:, 1], price]

    first = np.zeros(n, bool)
    first[scopes(z)["broad_first"]] = True
    penalty = 56
    for tr, te in zip(*cv, strict=True):
        core = design(forms["core"], tr)
        # Price by broad resolved branch, using training labels only.
        flags = np.c_[finish, fail] * 4.0
        coef = logistic(np.c_[core, flags][tr], win[tr], penalty=penalty)
        baseline = core[te] @ coef[:-2]
        prices = expit(baseline[:, None] + np.array([coef[-2], coef[-2], coef[-1], 0]) * 4)

        def cascade(x, name, subset=tr, te=te, prices=prices):
            good = binary(x, finish, subset, te, penalty)
            other = binary(x, fail, subset & ~finish, te, penalty)
            who = binary(x, relay, subset & finish, te, penalty)
            mass = np.c_[good * (1 - who), good * who, (1 - good) * other, (1 - good) * (1 - other)]
            save(name, te, mass, (prices * mass).sum(1))
            return mass

        for name, raw in forms.items():
            if not wide and name in ("stale", "wrong", "motion", "killer", "target", "lines"):
                continue
            x = design(raw, tr)
            m = cascade(x, name)
            if name == "angles":
                y = np.c_[race == 1, relay, fail, ~(finish | fail)]
                single = np.column_stack([binary(x, v, tr, te, penalty) for v in y.T])
                single /= single.sum(1, keepdims=True)
                save("normalized", te, single, (prices * single).sum(1))
                save("direct", te, m, binary(x, win, tr, te, penalty))
                save("oracle", te, m, (prices * y[te]).sum(1))
                lab = np.c_[race == 1, relay, fail] * 4.0
                w = logistic(np.c_[core, lab][tr], win[tr], penalty=penalty)
                v = expit((core[te] @ w[:-3])[:, None] + np.r_[w[-3:], 0] * 4)
                save("distinct", te, m, (v * m).sum(1))
            if name == "core":
                save("simple", te, m, binary(core, win, tr, te, penalty))
        if wide:
            pick = tr & first
            cascade(design(forms["angles"], pick), "first_train", pick)
            narrow = tr & (z["w"] > 0)
            x = design(forms["angles"], narrow)
            mass = []
            for y, mask in ((finish, narrow), (relay, narrow & finish), (fail, narrow & ~finish)):
                mass.append(binary(x, y, mask, te, 30))
            g, j, f = mass
            law = np.c_[g * (1 - j), g * j, (1 - g) * f, (1 - g) * (1 - f)]
            save("restricted", te, law, (prices * law).sum(1))
    assert all(np.isfinite(v).all() for v in values.values())
    return values


def scopes(z):
    def first(sel):
        sub = np.flatnonzero(sel)
        order = np.lexsort((z["start"][sub], z["t"][sub], z["r"][sub]))
        idx = sub[order]
        return idx[np.unique(z["r"][idx], return_index=True)[1]]

    held = z["w"] > 0
    return dict(
        quiet=np.flatnonzero(held),
        first=first(held),
        broad=np.arange(len(held)),
        broad_first=first(np.ones(len(held), bool)),
    )


def report(z, pred, split, rows):
    s = z["state"]
    fail = (s == 3) | (s == 4)
    goal = np.c_[s == 1, s == 2, fail, ~(z["finish"] | fail), z["finish"], z["win"]]
    names = ["summed", "helper", "killer", "interrupted", "other", "conversion", "win"]
    err = {}
    for model, p in pred.items():
        assert np.allclose(p[:, :4].sum(1), 1)
        brier = (goal - p) ** 2
        err[model] = np.c_[brier[:, :4].sum(1), brier]
    for scope, idx in scopes(z).items():
        sub = z["frame"].iloc[idx]
        for model, left in err.items():
            if model == "angles":
                continue
            if scope.endswith("first") and model not in (
                "core",
                "activity",
                "helper",
                "normalized",
                "simple",
                "direct",
                "first_train",
            ):
                continue
            cols = [6] if model in ("simple", "direct", "distinct", "oracle") else [0, 1, 2, 3, 5, 6]
            selection = np.ix_(idx, cols)
            summarize(
                rows,
                sub,
                "brier",
                split,
                scope,
                model + "_vs_angles",
                [names[c] for c in cols],
                left[selection],
                err["angles"][selection],
            )
        if split != "strict":
            continue
        table = np.c_[goal, s == 3, s == 4, s == 5, s == 0]
        summarize(
            rows,
            sub,
            "rates",
            split,
            scope,
            "observed",
            names[1:] + ["H_death", "K_death", "R_else", "unresolved"],
            table[idx],
            np.zeros_like(table[idx]),
        )
        for model in ("angles", "activity"):
            summarize(rows, sub, "calibration", split, scope, model, names[1:], pred[model][idx], goal[idx])
        print(
            "summary",
            scope,
            len(idx),
            len(np.unique(z["r"][idx])),
            sub.series.nunique(),
            "states",
            np.bincount(s[idx]),
            "win",
            np.bincount(s[idx], z["win"][idx]),
            "pred",
            np.round(pred["angles"][idx].mean(0), 4),
            "actual",
            np.round(goal[idx].mean(0), 4),
            flush=True,
        )
        for tag, hit in (
            ("H", s == 1),
            ("K", s == 2),
            ("pair", z["finish"]),
            ("interrupted", fail),
            ("other", goal[:, 3]),
        ):
            eligible = idx[hit[idx]]
            if not len(eligible):
                continue
            y = z["win"][eligible, None]
            dt = z["lead"][eligible]
            rows.append(
                dict(
                    panel="branch",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint=tag,
                    n=len(y),
                    one=y.mean(),
                    hits=y.sum(),
                    median_s=np.median(dt) / 64 if tag != "other" else np.nan,
                    lead16=(dt >= 16).sum() if tag != "other" else np.nan,
                    lead32=(dt >= 32).sum() if tag != "other" else np.nan,
                )
            )
    if split == "strict":
        alarms(rows, z, pred, goal)


def alarms(rows, z, pred, goal):
    v = pred["angles"]
    hit = z["w"] > 0

    def example(i):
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
            *(slot(z[key][i]) for key in ("k", "h", "target")),
            "HP",
            z["hp"][i],
            "H K aim",
            np.round([z["h_aligned"][i], z["k_aligned"][i]], 3),
            "H K loss other convert win",
            np.round(v[i], 4),
            "state",
            z["state"][i],
            "lags",
            z["times"][i],
            "won",
            z["win"][i],
            flush=True,
        )

    for col, limit, key in ((4, 0.65, "conversion"), (1, 0.20, "killer"), (2, 0.30, "interrupted")):
        passed = np.flatnonzero(hit & (v[:, col] >= limit))
        order = np.lexsort((z["start"][passed], z["t"][passed], z["r"][passed]))
        ranked = passed[order]
        chosen = ranked[np.unique(z["r"][ranked], return_index=True)[1]]
        ok = chosen[goal[chosen, col]]
        wrong = chosen[~goal[chosen, col]]
        if not len(ok):
            continue
        dt = z["lead"][ok]
        row = dict(
            panel="alarm",
            split="strict",
            scope="first_crossing",
            design="angles",
            endpoint=key,
            n=len(chosen),
            one=v[chosen, col].mean(),
            two=len(ok) / len(chosen),
            threshold=limit,
            rounds=len(np.unique(z["r"][hit])),
            hits=len(ok),
            errors=len(wrong),
            median_s=np.median(dt) / 64,
            lead16=(dt >= 16).sum(),
            lead32=(dt >= 32).sum(),
        )
        rows.append(row)
        print("alarm", row, flush=True)
        if key in ("conversion", "killer"):
            for group in (ok, wrong):
                if len(group):
                    example(group[np.argmax(v[group, col])])
    short = np.flatnonzero(hit & (z["state"] == 2) & (z["lead"] >= 24))
    if len(short):
        example(short[np.argmax(v[short, 1])])


def main():
    d, e, z = broad()
    outcomes(z, e)
    forms = features(z, e)
    rows = []
    for split, cv in groups(d, z):
        value = fit(z, forms, cv, split == "strict")
        report(z, value, split, rows)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "lepidocrocitecue.csv", index=False, float_format="%.10f")
    take = (
        (out.panel == "brier")
        & out.scope.isin(["quiet", "broad"])
        & out.design.isin(
            ["activity_vs_angles", "helper_vs_angles", "wrong_vs_angles", "simple_vs_angles", "direct_vs_angles"]
        )
        & out.endpoint.isin(["summed", "killer", "conversion", "win"])
        & (out.split == "strict")
    )
    print(
        out.loc[
            take, ["scope", "design", "endpoint", "one", "two", "difference", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
