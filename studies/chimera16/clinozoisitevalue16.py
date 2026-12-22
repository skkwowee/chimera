"""Clinozoisite. How much does being able to fire now matter?

Primary: strict friendly round-win Brier on all nonfatal impact clocks.
Keep Zirconolite Shared's two-second purchase and casualty model. Add
current weapon and ammo features for casualties of victim and attacker
through the same training-Hessian correction as Shared. Test victim vs
teammate assignment and separate weapon family from ammo. Only friendlies'
inventory at pause. Ripplekit supplies active weapon classes for all ten
players. Sniper and rifle are direct active-name categories. Remaining
class is mixed, and positive ammo without a reload is a readiness proxy.
No enemy weapon, precise source of shots or future state in forecasts.
Anonymous gun bearings as in Zirconolite are simulated team reports.

Timing substudy. Estuarygun's impact cache has actual active item names,
ammo, next primary and switch timers. Its Inlethelp cohort additionally
required a living opponent teammate and a helper within 1600 of the
hidden attacker at injury. Report separate matched fits here, never use
this subset or coverage indicator in full-cohort forecasts. This is a
spectator-selected risk set with friendly predictors. Times in ticks use
the Estuarygun conversion (primary timer / 2 minus game seconds x 64,
switch in seconds x 64). Positive estimates are soft proxies. Switching
weapons, subticks or mismatched timer scales can invalidate hard rules.
Audit discharges earlier than max(timer)-1. No perception claims.
Follow-up strict TimerWin refits all casualty and price heads only
on the timing substudy rows, comparing Ready with a pooled summary of
impact attack locks, the same timers from a quarter-second earlier and
timers assigned to the next living ally. The injured player and closest
teammate are kept distinct. Coverage is never an input.

Score wounded and nearest teammate and any other C4 holder, selected
at the injury. Train one pooled actor model on this same set. Forecast
firing in ticks 1..16, damage to the original attacker and death by any
cause through +128, and helper trade (helper kills attacker by gun after
attacker gun-kills victim). No prior-fire requirement. Include earlier
round endings. Weapon baseline includes current weapon, ammo, volume and
recency of previous fire, same-side cues and proximity. Test timers,
attack lock assigned to next living teammate and own timers from -16.

Strict excludes teams, event and map. Teams excludes teams and event.
Maps allows series overlap, Map_series disallows it. First is one clock
per round. Development only. Series intervals condition on fixed
forecasts without selection correction. Lower Brier is better.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, build, dataset, first, intervals, logistic, scale
from onyxvalue16 import arrays
from peridotvalue16 import paths
from scipy.special import expit
from tourmalinitevalue16 import access
from zirconolitevalue16 import cues, project, reports


def load(t, name):
    with np.load(OUT / f"{name}-local.npz") as f:
        key = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        keep = ~key.duplicated()
        idx = key[keep].get_indexer(pd.MultiIndex.from_arrays([t["r"], t["tick"]]))
        mask = idx >= 0
        ix = np.flatnonzero(keep)[idx[mask]]
        names = ["x", "items", "wait"] if name == "estuarygun" else ["kit"]
        return mask, [f[k][ix] for k in names]


def roster(t):
    n = len(t["r"])
    g = t["g"]
    pos = np.arange(len(g)) - t["begin"][g] + 1
    slot = np.zeros((n, 5), int)
    slot[:, 0] = t["v"]
    slot[g, pos] = t["person"]
    live = np.arange(5) <= t["size"][:, None]
    assert ((slot // 5 == t["side"][:, None]) | ~live).all()
    x = np.zeros((n, 5, 3, 15), "f")
    x[:, 0] = t["injured"]
    x[g, pos] = t["track"]
    z = np.zeros((n, 5, 7), "f")
    z[:, 0] = t["vnow"]
    z[g, pos] = t["now"]
    return slot, live, x, z


def features(t, data):
    slot, live, x, hist = roster(t)
    i = np.arange(len(slot))
    ok, (inventory,) = load(t, "ripplekit")
    assert ok.all()
    kit = inventory[i[:, None], slot] * live[:, :, None]
    hand = kit[:, :, 0] > 0
    assert hand.sum(1).max() == 1
    cat = kit[:, :, -1]
    ammo = x[:, :, -1, 8]
    reload = x[:, :, -1, 9] > 0
    loaded = live & (cat >= 4) & (ammo > 0) & ~reload
    # Suppress padding in all pooled representations.
    dist = np.linalg.norm(x[:, :, -1, :3] - x[:, 0, None, -1, :3], axis=2)
    near = np.exp(-dist / 650) * live
    fire = hist[:, :, 6]
    kinds = np.stack([cat == 4, cat == 5, cat == 6, (cat > 0) & (cat < 4)], axis=-1)
    supply = np.stack([ammo > 0, ammo >= 5, ammo.clip(0, 30) / 30, reload], axis=-1)
    loaded_state = np.stack([loaded, loaded * fire, loaded * hand, loaded * (x[:, :, -1, 5] <= 35)], axis=-1)

    def pool(a):
        v = a * live[:, :, None]
        return np.c_[v[:, 0], v[:, 1:].sum(1), (v[:, 1:] * near[:, 1:, None]).max(1)]

    gear = np.concatenate([kinds, supply, loaded_state], axis=2)
    spin = (np.arange(5) + 1) % (t["size"][:, None] + 1)
    q = cues(data, t, 0)["shared"]
    report = dict(
        shared=q,
        weapon=np.c_[q, pool(kinds)],
        ammo=np.c_[q, pool(supply)],
        ready=np.c_[q, pool(gear)],
        wrong=np.c_[q, pool(gear[i[:, None], spin])],
    )
    return report, hand, loaded


def results(t, raw):
    r = t["r"]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    size = hi - lo
    idx = np.repeat(np.arange(len(size)), size)
    j = np.arange(len(idx)) + (lo - size.cumsum() + size)[idx]
    _, tick, a, b, gun, kind, amt = raw[j].T
    lag = tick - t["tick"][idx]
    valid = (lag > 0) & (lag <= 128)

    def time(who, eligible):
        w = valid & eligible & (who >= 0)
        out = np.full((len(r), 10), 999)
        np.minimum.at(out, (idx[w], who[w]), lag[w])
        return out

    shot = time(a, (kind == 2) & (gun == 1))
    death = time(b, kind == 1)
    hit = time(a, (kind == 0) & (gun == 1) & (b == t["k"][idx]) & (amt > 0))
    kill = time(a, (kind == 1) & (gun == 1) & (b == t["k"][idx]))
    fell = time(b, (kind == 1) & (gun == 1) & (a == t["k"][idx]))[np.arange(len(r)), t["v"]]
    return shot, death, hit, (kill < 999) & (kill > fell[:, None])


def timing(t, data, hand):
    slot, live, x, hist = roster(t)
    seen, (raw, item, wait) = load(t, "estuarygun")
    print("timer cohort", seen.sum(), len(seen), flush=True)
    i = np.arange(seen.sum())
    q = slot[seen]
    active = live[seen]
    ind = i[:, None], q
    cur, prev = raw[:, -1][ind], raw[:, 1][ind]
    item = item[ind]
    now = x[seen, :, -1]
    np.testing.assert_array_equal(now[active, 5], cur[active, 10])
    np.testing.assert_array_equal(now[active, 8], np.nan_to_num(cur[active, 8]))

    def delay(p):
        lock = np.nan_to_num(p[:, :, 3] / 2 - p[:, :, 0] * 64).clip(0, 128)
        switch = np.nan_to_num(p[:, :, 4] * 64 - p[:, :, 0] * 64).clip(0, 128)
        cool = np.maximum(lock, switch)
        return np.stack([cool / 32, cool > 1, cool >= 16, switch / 32, lock / 32], axis=-1).astype("f")

    timers = delay(cur)
    np.testing.assert_allclose(timers[:, :, 0] * 32, wait[ind], atol=0.001)
    delta = np.linalg.norm(now[:, :, :3] - now[:, 0, None, :3], axis=2)
    helper = active & (np.arange(5) != 0)
    nearest = np.where(helper, delta, np.inf).argmin(1)
    keep = hand[seen] | (np.arange(5) == 0) | (np.arange(5) == nearest[:, None])
    assert not (keep & ~active).any()
    a, b = np.where(keep)
    row = np.flatnonzero(seen)[a]
    actor = q[a, b]
    alt = (b + 1) % (t["size"][row] + 1)
    pick = a, b
    p = now[pick]
    it = item[pick]
    c = t["clock"][row]
    m = x[row, b, -2]
    bins = reports(data, t)[row, 0, b]
    theta = np.arange(12) * np.pi / 6
    front = (bins * np.exp(5 * (np.cos(theta) - 1))).max(1)
    h = hist[row, b]
    basic = np.c_[
        t["side"][row],
        t["size"][row],
        t["other"][row],
        c,
        b == 0,
        hand[row, b],
        x[row, 0, -1, 5:8],
        np.exp(-delta[pick] / 600),
        p[:, 5:8],
        p[:, 10],
        p[:, 11],
        p[:, 14] > 0,
        h,
        bins.sum(1),
        front,
        np.linalg.norm(p[:, :3] - m[:, :3], axis=1),
        np.cos(np.deg2rad(p[:, 3] - m[:, 3])),
    ]
    family = np.stack(
        [
            np.isin(it, group)
            for group in [
                ["ak-47"],
                ["m4a1-s", "m4a4"],
                ["galil ar", "famas", "aug"],
                ["awp"],
                ["ssg 08"],
                ["desert eagle"],
                ["mp9", "mp7", "mac-10"],
                ["nova", "mag-7", "xm1014"],
                ["glock-18", "usp-s", "tec-9", "p250", "five-seven", "dual berettas", "cz75-auto", "p2000"],
            ]
        ],
        axis=1,
    )
    loaded = family.any(1) & (p[:, 8] > 0) & (p[:, 9] == 0)
    stock = np.c_[family, loaded, p[:, 8].clip(0, 30), p[:, 8] >= 5, p[:, 9], p[:, 8] <= 1]

    def clock(h):
        return np.c_[h, h[:, 0] * loaded, h[:, 1] * loaded, h[:, 2] * loaded]

    features = {
        "body": basic,
        "weapon": np.c_[basic, stock],
        "timer": np.c_[basic, stock, clock(timers[pick])],
        "wrong": np.c_[basic, stock, clock(timers[a, alt])],
        "stale": np.c_[basic, stock, clock(delay(prev)[pick])],
    }
    shot, death, damage, trade = results(t, data[-1])
    who = row, actor
    labels = {"fire": shot[who] <= 16, "loss": death[who] <= 128, "return": damage[who] <= 128, "trade": trade[who]}
    out = dict(
        row=row,
        b=b,
        actor=actor,
        wait=timers[pick][:, 0] * 32,
        loaded=loaded,
        shot=shot[who],
        carrier=hand[row, b],
        item=it,
    )
    # Follow-up window-level comparison, strict timer cohort only.
    rotated = (np.arange(5) + 1) % (t["size"][seen, None] + 1)

    def summarize(d):
        delay = d[:, :, 0] * 32
        lock = (
            np.stack([delay / 32, (delay > 1) & (delay <= 16), delay > 16, d[:, :, 3], d[:, :, 4]], axis=2)
            * active[:, :, None]
        )
        summary = np.c_[lock[:, 0], lock[i, nearest], lock[:, 1:].sum(1)]
        expanded = np.zeros((len(seen), summary.shape[1]), "f")
        expanded[seen] = summary
        return expanded

    out["seen"] = seen
    out["reports"] = dict(
        timer=summarize(timers), stale=summarize(delay(prev)), peer=summarize(timers[i[:, None], rotated])
    )
    return features, labels, out


def compare(t, s, name, scope, y, idx, groups, bank, rows, pairs):
    table = t["frame"].iloc[groups[idx]]
    labels = y[idx].astype(float)
    pred = {k: v[idx] for k, v in bank.items()}
    weight = np.ones(len(idx)) / len(idx)
    loss = {k: (labels - v) ** 2 for k, v in pred.items()}
    diff = np.column_stack([loss[k] - loss[q] for k, q in pairs])
    ci = intervals(table, weight, diff)
    for j, (k, q) in enumerate(pairs):
        p = pred[q]
        ece = abs(np.bincount(np.minimum(9, (p * 10).astype(int)), weight * (labels - p))).sum()
        rows.append(
            dict(
                split=s,
                target=name,
                scope=scope,
                ref=k,
                model=q,
                n=len(idx),
                series=table.series.nunique(),
                rounds=np.unique(t["r"][groups[idx]]).size,
                rate=labels.mean(),
                mean=p.mean(),
                ece=ece,
                base=loss[k].mean(),
                brier=loss[q].mean(),
                gain=diff[:, j].mean(),
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
            )
        )


def main():
    data = dataset()
    t = build(data, 0)
    rows = []
    report, hand, loaded = features(t, data)
    bank, labels, out = timing(t, data, hand)
    print("timer variables", bank["timer"].shape, flush=True)
    z = arrays(data, t, 0)
    seq = paths(t, z[-2], data[-1])
    site = access(t, data[0], 0)["reach"]
    ix = np.arange(len(hand))
    one = first(t["r"], t["tick"], ix * 0, ix >= 0)
    series = t["frame"].series.to_numpy()
    ids = series[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
    row = out["row"]
    for s, folds in t["folds"].items():
        full = {}
        matched = {}
        report2 = {"shared": report["ready"], **{k: np.c_[report["ready"], v] for k, v in out["reports"].items()}}
        pred = {}
        cover = np.zeros(len(series), int)
        for train, test in folds:
            tr, te = train[t["group"]], test[t["group"]]
            assert not np.any(tr & te)
            if s != "maps":
                assert not np.intersect1d(series[tr], series[te]).size
            cover[te] += 1
            for k, v in project(z, tr, te, seq, site, report).items():
                full.setdefault(k, np.zeros(len(ix)))[te] = v
            if s == "strict":
                seen = out["seen"]
                for k, v in project(z, tr & seen, te & seen, seq, site, report2).items():
                    matched.setdefault(k, np.zeros(len(ix)))[te & seen] = v
            for key, x in bank.items():
                trp, tep = tr[row], te[row]
                norm = scale(x, trp)
                a, v = norm(x[trp]), norm(x[tep])
                for name, y in labels.items():
                    keep = (out["b"][trp] != 0) if name == "trade" else np.ones(len(a), bool)
                    w = logistic(a[keep], y[trp][keep].astype("f"))
                    pred.setdefault((name, key), np.zeros(len(y)))[tep] = expit(v @ w)
        assert (cover == 1).all()
        for name, y, pre in [
            ("win", z[-1], ""),
            ("victim", z[4][:, 0], "victim_"),
            ("opponent", z[4][:, 1], "opponent_"),
        ]:
            p = {k: full[pre + k] for k in report}
            if s == "strict" and name == "win":
                assert abs(np.mean((y - p["shared"]) ** 2) - 0.164097846) < 1e-6
            if s == "strict":
                narrowed = {k: matched[pre + k] for k in report2}
                for label, valid in [("matched", out["seen"]), ("armed", out["seen"] & loaded[:, 0] & hand[:, 0])]:
                    compare(
                        t,
                        s,
                        "timer_" + name,
                        label,
                        y,
                        ix[valid],
                        ix,
                        narrowed,
                        rows,
                        [(k, "timer") for k in ("shared", "stale", "peer")],
                    )
                print(
                    "timer pricing",
                    name,
                    [
                        (k, round(float(np.mean((v[out["seen"]] - y[out["seen"]]) ** 2)), 8))
                        for k, v in narrowed.items()
                    ],
                    flush=True,
                )
            groups = {"all": ix}
            if s == "strict":
                groups.update(first=one, carrier=ix[hand[:, 0]], armed=ix[hand[:, 0] & loaded[:, 0]])
            for scope, idx in groups.items():
                compare(
                    t,
                    s,
                    name,
                    scope,
                    y,
                    idx,
                    ix,
                    p,
                    rows,
                    [(k, "ready") for k in ("shared", "weapon", "ammo", "wrong")],
                )
        for name, y in labels.items():
            p = {k: pred[name, k] for k in bank}
            valid = (out["b"] != 0) if name == "trade" else row >= 0
            scopes = {"matched": valid}
            if s == "strict":
                scopes.update(
                    armed=valid & out["carrier"] & out["loaded"],
                    helpers=valid & (out["b"] > 0),
                    locked=valid & out["loaded"] & (out["wait"] >= 16),
                )
            for scope, valid in scopes.items():
                idx = np.flatnonzero(valid)
                if len(idx) > 25:
                    compare(
                        t,
                        s,
                        name,
                        scope,
                        y,
                        idx,
                        row,
                        p,
                        rows,
                        [(k, "timer") for k in ("weapon", "wrong", "stale", "body")],
                    )
            if s == "strict" and name == "fire":
                for truth in (True, False):
                    select = out["loaded"] & out["carrier"] & (y == truth)
                    j = np.argmax(np.where(select, p["weapon"] - p["timer"], -np.inf))
                    i = row[j]
                    print(
                        "example",
                        t["frame"].iloc[i]["map"],
                        t["frame"].iloc[i]["round"],
                        t["r"][i],
                        t["tick"][i],
                        out["actor"][j],
                        out["item"][j],
                        out["wait"][j],
                        out["shot"][j],
                        p["weapon"][j],
                        p["timer"][j],
                        t["win"][i],
                        flush=True,
                    )
                for lo, hi in [(-1, 1), (1, 16), (16, 32), (32, 128)]:
                    mask = out["loaded"] & (out["wait"] > lo) & (out["wait"] <= hi)
                    rows.append(
                        dict(
                            split=s,
                            target="audit",
                            scope=f"above{lo}_to{hi}",
                            n=mask.sum(),
                            rate=y[mask].mean(),
                            early=(out["shot"][mask] < out["wait"][mask] - 1).sum(),
                        )
                    )
        print(
            s,
            [
                (q["target"], round(q["gain"], 7))
                for q in rows
                if q["split"] == s and q["scope"] in ("matched", "all") and q.get("ref") in ("weapon", "shared")
            ],
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "clinozoisitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
