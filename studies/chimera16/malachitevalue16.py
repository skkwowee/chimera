"""Malachite. Value of waiting half a second after a fresh injury.

Strict primary: friendly win Brier of Updated vs Frozen on the same
3699 decision clocks with both participants alive, a surviving helper
and no intervening deaths. Both refit on that sample with identical
two-second future counts from +32. Frozen rows are not prospective
at impact because inclusion already requires surviving the next half
second. No subsequent initiative, survival or round length filter.
Compare movement and potential perception updates with fixed survival
pricing, conditional on an inferred opponent freeze buy, following
Ilmenite Conversion. Train only on actual training branches and never
a held prediction. Score the full joint roster as summed Brier.

Frozen, Half and Updated use observations through injury, +16 and +32
respectively. Friendly weapons, HP, pose, fire, steps, injuries and
movement plus shared approximate sight and hearing only. Screen flags
use Kyanite anonymous view strips with sampled smoke, flash, wall and
scope. Garnet sound sectors are anonymous four-quadrant proxies at
2000/1100 units for gun/step, masked on nearby friendly reports. No
opponent poses, names, HP, unseen gear or actual damage credit enters
features. Actual shooter and injuries only select opportunities and
outcomes. Neither attention nor deliberate reaction is observed.

Conversion uses updated Garnet motion with no estimated opponent cues.
Body keeps cue summaries at impact with updated physical information.
Stock updates the public and resource ledger and site proximity only.
Sight and Sound add one cue family to Conversion. Peer cycles helper
cues among living teammates keeping victim reports fixed. Direct
uses all corresponding features to estimate round win without casualty
integration. Public deaths and scores prior to the clock, friendly
current equipment, and past public history follow Garnet. Strict
excludes both teams, event and map. Teams drops the map exclusion.
Maps can split series across maps and Map_series removes these too.
First per side-round and other scopes overlap, as do demos across
refits. Price updates the Conversion win coefficients and the ledger
evaluated at +32 but uses the complete impact casualty and buy law.
Law changes only that law. Hp_price, route_price and time_price update
one part of the impact ledger, with a fresh fit to those inputs.
Hp_price includes friendly armor and gear. Stock changes the ledger
used in both law and price. Shrink attenuates Direct's extra features
by four relative to the resource ledger. Helper updates just helper
cue summaries from Body. Victim updates just those of the wounded
player. Gun and Step add only one hearing channel to Sight. All four
are exploratory refits. Seen requires any current friendly screen,
Hurt requires HP loss since the injury tick, Support requires a
teammate discharge in ticks 1..32. Series bootstrap intervals condition on the fitted scores.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    SHORT,
    VALUE,
    build,
    dataset,
    events,
    expand,
    features,
    first,
    hazard,
    logistic,
    mixprob,
    report,
    rest,
    scale,
    survivors,
)
from scipy.special import expit


def source(t):
    placeholders = {}
    for name, fields in [
        ("garnetsense", ("notes",)),
        ("kyanitebank", ("strips", "drift")),
        ("labradoritebank", ("pulses",)),
    ]:
        with np.load(OUT / f"{name}-local.npz") as f:
            keys = pd.MultiIndex.from_arrays([f[k] for k in ("r", "tick", "v", "age")])
            for age in (0, 16, 32):
                loc = keys.get_indexer(
                    pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")] + [np.full(len(t["r"]), age)])
                )
                assert (loc >= 0).all()
                cache = placeholders.setdefault(age, {})
                for k in fields:
                    cache[k] = f[k][loc]
    return placeholders


def body(t, d, age):
    # The +16 helper uses tick and clock only as tick + age and
    # clock + age / 64. Translate its origin to the desired stop.
    # The pose and event windows come from that actual stop.
    q = t.copy()
    q["age"] = 16
    q["tick"] = t["tick"] + age - 16
    q["clock"] = t["clock"] + (age - 16) / 64
    np.testing.assert_array_equal(q["tick"] + 16, t["tick"] + age)
    np.testing.assert_allclose(q["clock"] + 0.25, t["clock"] + age / 64)
    stock, history, raw, buy = features(q, d)
    return stock, np.c_[stock, history], raw[0], buy


def align(t, old):
    idx = pd.MultiIndex.from_arrays([old[k] for k in ("r", "tick", "v")])
    row = idx.get_indexer(pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")]))
    assert row.min() >= 0
    pos = old["begin"][row[t["g"]]] + np.arange(len(t["g"])) - t["begin"][t["g"]]
    np.testing.assert_array_equal(t["person"], old["person"][pos])
    np.testing.assert_array_equal(t["size"], old["size"][row])
    np.testing.assert_array_equal(t["other"], old["other"][row])
    q = t.copy()
    for k in ("track", "now"):
        q[k] = old[k][pos]
    for k in ("injured", "vnow"):
        q[k] = old[k][row]
    return q


def sense(t, z, wrong=False):
    g = t["g"]
    slot = t["person"] % 5
    victim = t["v"] % 5
    begin = t["begin"]

    def gather(x):
        return x[np.arange(len(victim)), victim], x[g, slot]

    fire = z["pulses"][:, :, 0].astype(bool)
    np.testing.assert_array_equal(fire.any(2)[g, slot], t["now"][:, 6] > 0)
    drift = z["drift"]

    # Only friendly current and previous telemetry. Shift the anonymous
    # cues alone, not body, turn or firearm action, in the peer control.
    def pool(x, action):
        a, b = gather(x)
        h, k = gather(action)
        if wrong:
            b = b[t["wrong"]]
        gap = np.linalg.norm(t["track"][:, -1, :3] - t["injured"][g, -1, :3], axis=1)
        near = np.exp(-gap / 600)
        extra = np.c_[b[:, :3] * k, near * b[:, 0], near * b[:, 1]]
        return np.c_[
            a, np.add.reduceat(b, begin, axis=0), np.maximum.reduceat(extra, begin, axis=0), a[:, :3] * h
        ].astype("f")

    now = fire[:, :, :2].any(2)
    turn = np.abs(drift[:, :, -1, 0])
    step = (drift[:, :, -1, 2] - drift[:, :, -2, 2]) / 32
    action = np.stack((now, turn, step), 2)
    seen = z["strips"]
    visible = seen.any(3)
    current = visible[:, :, -1]
    center = seen[:, :, -1, 2]
    before = visible[:, :, :-1].any(2)
    view = pool(
        np.stack((current, current & ~before, before & ~current, center, seen[:, :, -1, 5], visible.mean(2)), 2), action
    )
    sound = []
    for j in (0, 1):
        mask = z["notes"][:, :, j]
        recent = mask[:, :, :2].any((2, 3))
        old = mask[:, :, 2:].any((2, 3))
        sound.append(pool(np.stack((recent, recent & ~old, ~recent & old, mask[:, :, :2, 0].any(2)), 2), action))
    return view, np.column_stack(sound)


def prepare():
    data = dataset()
    d, _, _, raw = data
    t = build(data, 32)
    assert len(t["r"]) == 3699
    field = source(t)
    frozen = align(t, build(data, 0))
    mid = align(t, build(data, 16))
    ledger = {}
    for j, q in enumerate((frozen, mid, t)):
        age = j * 16
        x, public, m, buy = body(q, d, age)
        sight, sound = sense(q, field[age])
        ledger[age] = x, public, m, sight, sound
    peer = sense(t, field[32], True)
    # Recompute cue-body interaction terms with the same observation
    # window as each slot's anonymous cues, then retain today's body.
    me = np.arange(5) == t["v"][:, None] % 5

    def mixed(choose):
        def select(key):
            x = field[32][key]
            prev = field[0][key]
            return np.where(choose.reshape(*choose.shape, *([1] * (x.ndim - 2))), x, prev)

        temp = {k: select(k) for k in field[32]}
        shift = t.copy()
        shift["now"] = np.where(choose[t["g"], t["person"] % 5, None], t["now"], frozen["now"])
        gap = choose[t["g"], t["person"] % 5]
        # Weight helper cues by distance in the chosen slot's window.
        shift["track"] = t["track"].copy()
        shift["track"][~gap, -1, :3] = (
            frozen["track"][~gap, -1, :3] + (t["injured"][:, -1, :3] - frozen["injured"][:, -1, :3])[t["g"][~gap]]
        )
        return sense(shift, temp)

    victim = mixed(me)
    helper = mixed(~me)
    fate, _ = events(t, raw)
    code, end = survivors(t, raw, fate)
    initial = ((t["size"] + 1) * 6 + t["other"]).astype(int)
    y = t["win"].astype("f")
    cur = ledger[32]
    old = ledger[0]
    full = np.c_[cur[2], cur[3], cur[4]]
    cases = {
        "frozen": (0, np.c_[old[2], old[3], old[4]]),
        "half": (16, np.column_stack(ledger[16][2:])),
        "stock": (32, np.column_stack(old[2:])),
        "body": (32, np.c_[cur[2], old[3], old[4]]),
        "conversion": (32, cur[2]),
        "sight": (32, np.c_[cur[2], cur[3]]),
        "sound": (32, np.c_[cur[2], cur[4]]),
        "peer": (32, np.c_[cur[2], peer[0], peer[1]]),
        "victim": (32, np.c_[cur[2], victim[0], victim[1]]),
        "helper": (32, np.c_[cur[2], helper[0], helper[1]]),
        "step": (32, np.c_[cur[2], cur[3], cur[4][:, : cur[4].shape[1] // 2]]),
        "gun": (32, np.c_[cur[2], cur[3], cur[4][:, cur[4].shape[1] // 2 :]]),
        "updated": (32, full),
    }
    return t, (ledger, cases, buy, fate, initial, code, end, y), field


def project(z, tr, te):
    ledger, cases, buy, fate, initial, code, end, y = z
    q = buy[tr]
    states = (fate[tr, 0] * 3 + fate[tr, 1] + fate[tr, 2]).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    law = expand(code[tr])

    def at(age):
        x, public = ledger[age][:2]
        transform = scale(public, tr)
        xr = transform(public[tr])
        w = np.stack([logistic(xr, 1 - q[:, 0]), logistic(xr, q[:, 2])], 1)
        high, low = np.sort(expit(transform(public[te]) @ w), axis=1).T
        b = np.c_[1 - low, low - high, high]
        mat = scale(x, tr)
        lhs, rhs = mat(x[tr]), mat(x[te])
        w = logistic(np.c_[lhs, 4 * q, VALUE[end[tr]]], y[tr])
        n = lhs.shape[1]
        price = expit((rhs @ w[:n])[:, None, None] + 4 * w[None, n : n + 3, None] + VALUE @ w[n + 3 :])
        return lhs, rhs, b, price

    cache = {age: at(age) for age in ledger}
    win = {}
    counts = {}
    injury = {}

    def coupled(a, v, b):
        net = rest(a, v, q, fate[tr], states, ledger[32][0][te, 1])
        mass, _ = mixprob(a, v, q, b, fate[tr])
        prob = (mass[:, :, :, None] * net).reshape(len(v), 3, 18)
        score, _ = hazard(a, v, q, branch, initial[tr], code[tr])
        score *= POSSIBLE[initial[te], None, :]
        full = np.zeros((len(v), 3, 36))
        for k in np.unique(initial[te]):
            ids = initial[te] == k
            full[ids] = prob[ids] @ SHORT[k] + (prob[ids] * score[ids]) @ (law[k] - SHORT[k])
        np.testing.assert_allclose(full.sum((1, 2)), 1, atol=1e-5)
        return full, mass[:, :, 3:].sum((1, 2))

    for key, (age, moves) in cases.items():
        lhs, rhs, b, price = cache[age]
        extra = scale(moves, tr)(moves)[:, 1:]
        a = np.c_[lhs, extra[tr]]
        v = np.c_[rhs, extra[te]]
        full, injury[key] = coupled(a, v, b)
        win[key] = (full * price).sum((1, 2))
        counts[key] = full.sum(1)
        if key in ("updated", "conversion", "frozen"):
            for shrink, name in [(1, "direct_"), (0.25, "shrink_")]:
                direct = logistic(np.c_[lhs, shrink * extra[tr], 4 * q], y[tr])
                odds = (np.c_[rhs, shrink * extra[te]] @ direct[:-3])[:, None] + 4 * direct[-3:]
                win[name + key] = (expit(odds) * b).sum(1)
        if key == "frozen":
            win["price"] = (full * cache[32][3]).sum((1, 2))
            for name, sel in [
                ("hp_price", slice(14, 26)),
                ("route_price", slice(-5, None)),
                ("time_price", slice(9, 13)),
            ]:
                temp = ledger[0][0].copy()
                temp[:, sel] = ledger[32][0][:, sel]
                vec = scale(temp, tr)(temp)
                pw = logistic(np.c_[vec[tr], 4 * q, VALUE[end[tr]]], y[tr])
                n = vec.shape[1]
                val = expit((vec[te] @ pw[:n])[:, None, None] + 4 * pw[None, n : n + 3, None] + VALUE @ pw[n + 3 :])
                win[name] = (full * val).sum((1, 2))
        if key == "updated":
            win["law"] = (full * cache[0][3]).sum((1, 2))
    return dict(win=win, counts=counts, wounded_death=injury)


def main():
    t, z, field = prepare()
    y = z[-1]
    targets = dict(win=y, counts=np.eye(36)[z[-2]], wounded_death=z[3][:, 0])
    init = first(t["r"] * 2 + t["side"], t["tick"], np.zeros(len(y)), np.ones(len(y), bool))
    view = field[32]["strips"][:, :, -1].any(2)
    seen = view[np.arange(len(y)), t["v"] % 5] | np.maximum.reduceat(view[t["g"], t["person"] % 5], t["begin"])
    hp = t["injured"][:, -1, 5] < t["injured"][:, 2, 5]
    helper = np.maximum.reduceat(t["now"][:, 6] > 0, t["begin"])
    masks = dict(
        all=np.arange(len(y)),
        first=init,
        later=np.setdiff1d(np.arange(len(y)), init),
        seen=np.flatnonzero(seen),
        none=np.flatnonzero(~seen),
        hurt=np.flatnonzero(hp),
        untouched=np.flatnonzero(~hp),
        support=np.flatnonzero(helper),
    )
    series = t["frame"].series.to_numpy()
    ids = series[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
    rows = []
    for s, folds in t["folds"].items():
        output = {k: {} for k in targets}
        for train, test in folds:
            tr, te = train[t["group"]], test[t["group"]]
            assert not np.any(tr & te)
            if s != "maps":
                assert not np.intersect1d(series[tr], series[te]).size
            bank = project(z, tr, te)
            for task, scores in bank.items():
                for key, value in scores.items():
                    output[task].setdefault(key, np.zeros_like(targets[task], dtype=float))[te] = value
        for task, label in targets.items():
            scores = {k: round(float(((v - label) ** 2).sum() / len(y)), 8) for k, v in output[task].items()}
            print(s, task, scores, flush=True)
            pairs = [(k, "updated") for k in scores if k != "updated"]
            if task == "win":
                pairs.extend(
                    [
                        ("direct_frozen", "direct_updated"),
                        ("frozen", "price"),
                        ("frozen", "law"),
                        ("frozen", "hp_price"),
                        ("frozen", "route_price"),
                        ("frozen", "time_price"),
                    ]
                )
            for key, ix in masks.items():
                if s != "strict" and key not in ("all", "first"):
                    continue
                frame = t["frame"].iloc[ix].reset_index(drop=True)
                report(
                    rows,
                    s,
                    task,
                    key,
                    frame,
                    label[ix].astype(float),
                    {k: v[ix] for k, v in output[task].items()},
                    pairs,
                )
    pd.DataFrame(rows).to_csv(OUT / "malachitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
