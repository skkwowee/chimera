"""Zoisite. Do projected teammate interventions improve round prices?

Primary is strict development round-win Brier of Race vs Direct on
Clinozoisite's impact timing cohort. Fit a three-way contest through
+32 ticks. A helper deals gun HP to the injurer before the victim next
fires, the victim fires first (including same tick), or neither. A
victim death before support is allowed. Separately score trades,
requiring the attacker to have killed the victim by gun and a helper
to kill that attacker by gun strictly later, both within +128 ticks.
The return shot need not have aimed at that specific enemy.

Fit both Direct and Race with the same tactical information and
casualty heads. Race also conditions each head on the specific contest
result in training. At inference enumerate contest outcomes and weight
by their forecasts. Condition on inferred enemy purchases in the same
way. Both use Zirconolite's count law and win prices. Trades are
predicted conditional on hypothetical joint deaths and helper credit.
Keep the matched Clinozoisite timer forecast as an additional benchmark.
No forecast uses actual subsequent action, death or hidden gear.

We pool friendly actions and estimate cover of possible source sectors
using anonymous gun bearings from Zirconolite, projected 300, 700 and
1400 units out from the wounded player, with proximity to that player.
A ready helper can plausibly take the next shot while the victim has no
active loaded gun or a remaining attack delay. Use impact timers as
soft estimates, not hard constraints. Compare spatial alignment alone,
cycles of availability across other helpers, and readiness 16 ticks ago.
Those three controls vary only the contest forecast, leaving conditional
casualty pricing and current aggregate timer inputs fixed. FireOnly
collapses no-response and helper-first into a single non-shooting branch.

Development only. Use the spectator-selected subset with Estuarygun
data. It required a helper within 1600 of the attacker and another living
opponent. Predictions use friendly information and spectator simulations
of possible cues. Selection depends on hidden positions. No assumption
of actual hearing, sight, intent or causal effect. Refits overlap.
First is one injury per round. Strict excludes both clubs, event and map.
Teams allows shared maps. Maps may share series. Map_series excludes
that overlap. Series intervals are conditional on fitted forecasts.
"""

import numpy as np
import pandas as pd
from clinozoisitevalue16 import compare, features, load, results, roster, timing
from ilmenitevalue16 import (
    OUT,
    POSSIBLE,
    SHORT,
    THEM,
    US,
    VALUE,
    build,
    dataset,
    expand,
    first,
    hazard,
    logistic,
    rest,
)
from ilmenitevalue16 import scale as standard
from onyxvalue16 import arrays
from peridotvalue16 import paths, recurse
from scipy.special import expit
from tourmalinitevalue16 import access
from zirconolitevalue16 import corrected, reports


def contest(t, data, hand, loaded):
    slot, live, x, hist = roster(t)
    seen, (raw, item, wait) = load(t, "estuarygun")
    ix = np.flatnonzero(seen)
    i = np.arange(len(ix))
    masks = live[seen]
    person = slot[seen]
    h = hist[
        seen,
        :,
        :,
    ]
    x = x[seen, :, -1]
    g = i[:, None], person
    wait = wait[g]
    usable = loaded[seen]
    prev = raw[:, 1][g]
    timer = np.maximum(
        np.nan_to_num(prev[:, :, 3] / 2 - prev[:, :, 0] * 64), np.nan_to_num((prev[:, :, 4] - prev[:, :, 0]) * 64)
    ).clip(0, 128)
    earlier = (prev[:, :, 8] > 0) & (prev[:, :, 9] == 0) & masks
    helper = masks & (np.arange(5) > 0)
    distance = np.linalg.norm(x[:, :, :3] - x[:, 0, None, :3], axis=-1)
    nearby = helper * np.exp(-distance / 700)
    bins = reports(data, t)[seen, 0]
    bearing = np.deg2rad(30 * np.arange(12) + x[:, 0, None, 3])
    vector = np.stack([np.cos(bearing), np.sin(bearing)], axis=2)
    direction = np.deg2rad(x[:, :, 3])
    front = np.stack([np.cos(direction), np.sin(direction)], axis=2)
    align = np.zeros_like(nearby)
    for radius in (300, 700, 1400):
        ray = x[:, 0, None, :2] + radius * vector
        dx = ray[:, None] - x[:, :, None, :2]
        cos = (dx * front[:, :, None]).sum(3) / np.linalg.norm(dx, axis=3).clip(1)
        align += (np.exp(12 * (cos - 1)) * bins[:, 0, None]).max(2) / 3
    personal = (bins * np.exp(12 * (np.cos(np.arange(12) * np.pi / 6) - 1))).max(2)
    covered = nearby * np.maximum(align, personal)
    fired = h[:, :, 6] > 0
    # Slot 0 is the injured player. Rotate the other members only.
    order = (np.arange(5) % t["size"][seen, None]) + 1
    order[:, 0] = 0
    stale = np.where(earlier, timer, 64)
    delay = np.where(usable, wait, 64)
    blocked = delay[:, 0] > 16

    def build_window(delay, plain=False):
        ready = np.exp(-delay / 16)
        fast = ready * nearby
        angle = ready * covered
        before = expit((delay[:, 0, None] - delay) / 5)
        attack = covered * before * ready
        if plain:
            fast, angle, attack = nearby, covered, covered
        return np.c_[
            fast.max(1),
            angle.max(1),
            angle.sum(1),
            attack.max(1),
            attack.sum(1),
            (attack * fired).max(1),
            (angle * blocked[:, None]).max(1),
            (fast * blocked[:, None]).max(1),
        ]

    basic = np.c_[nearby.max(1), covered.max(1), covered.sum(1), blocked, usable[:, 0], (fired * covered).max(1)]
    family = {}
    for k, val in dict(
        race=build_window(delay),
        earlier=build_window(stale),
        wrong=build_window(delay[i[:, None], order]),
        geometry=build_window(delay, True),
    ).items():
        a = np.zeros((len(seen), basic.shape[1] + val.shape[1]), "f")
        a[seen] = np.c_[basic, val]
        family[k] = a
    shot, death, hurt, trade = results(t, data[-1])
    hit = np.where(helper, hurt[ix[:, None], person], 999)
    first = shot[ix, t["v"][seen]]
    other = hit.min(1)
    result = np.zeros(len(seen), int)
    result[seen] = np.where((other < first) & (other <= 32), 2, np.where(first <= 32, 1, 0))
    info = {}
    for name, v in dict(
        first=first,
        other=other,
        who=person[i, hit.argmin(1)],
        delay=delay[:, 0],
        blocked=blocked,
        active=usable[:, 0],
        close=(nearby * (delay <= 8)).max(1) > np.exp(-1),
        held=hand[seen, 0],
    ).items():
        a = np.zeros(len(seen), v.dtype)
        a[seen] = v
        info[name] = a
    return family, result, info


def project(z, tr, te, seq, extra, report, family, result):
    x, public, moves, buy, fate, initial, code, end, y = z
    mat = standard(x, tr)
    lhs, rhs = mat(x[tr]), mat(x[te])
    mot = standard(moves, tr)
    a = np.c_[lhs, mot(moves[tr])[:, 1:]]
    v = np.c_[rhs, mot(moves[te])[:, 1:]]
    pub = standard(public, tr)
    qr = pub(public[tr])
    w = np.stack([logistic(qr, 1 - buy[tr, 0]), logistic(qr, buy[tr, 2])], 1)
    high, low = np.sort(expit(pub(public[te]) @ w), axis=1).T
    b = np.c_[1 - low, low - high, high]
    count = end[tr]
    size = 2 * np.sqrt(np.minimum(US, THEM)).astype("f")
    now = size[initial]
    q = buy[tr] * now[tr, None]

    def conversion(train, test):
        w = logistic(np.c_[train, q, VALUE[count]], y[tr])
        b = (test @ w[:-9])[:, None, None] + w[None, -9:-6, None] * now[te, None, None]
        return expit(b + VALUE @ w[-6:])

    price = conversion(lhs, rhs)
    scores = {}
    ids, branch, last, next_enemy = seq[:, tr[seq[0]]]
    local = np.cumsum(tr)[ids] - 1
    assert np.array_equal(np.flatnonzero(tr)[local], ids)
    live = (US[branch] > 0) & (THEM[branch] > 0)
    start = np.r_[True, ids[1:] != ids[:-1]]
    np.testing.assert_array_equal(ids[start], np.flatnonzero(tr))
    np.testing.assert_array_equal(branch[start], count)
    card = np.c_[VALUE, US + THEM, (US == THEM), np.abs(US - THEM), np.minimum(US, THEM) <= 2].astype("f")
    core = [0, 1, 2, 8, 10, 12, 13, 21, 22, 23]

    cnt = np.bincount(initial[tr], minlength=36)
    thick = np.minimum(US, THEM) >= 3
    hits = np.bincount(initial[tr], thick[count], minlength=36)
    freq = np.divide(hits, cnt, out=thick.astype(float), where=cnt > 0)[initial[te]]
    scale = np.maximum(size, 2)

    def path_price(left, right):
        design = np.c_[left[local], buy[ids] * scale[branch, None], card[branch]]

        def fit(mask, target):
            w = logistic(design[mask], target[mask].astype("f"))
            n = left.shape[1]
            return expit((right @ w[:n])[:, None, None] + w[None, n : n + 3, None] * scale + card @ w[n + 3 :])

        stop = fit(live, last)
        settle = fit(last > 0, y[ids])
        edge = fit(last == 0, next_enemy)
        pool = fit(np.ones_like(live), y[ids])
        roll = recurse(stop, settle, edge)
        return pool * (1 - freq[:, None, None]) + roll * freq[:, None, None]

    norm = standard(extra, tr)
    l, r = norm(extra[tr])[:, 1:] * 0.5, norm(extra[te])[:, 1:] * 0.5
    blend = 0.5 * (price + path_price(np.c_[lhs[:, core], l], np.c_[rhs[:, core], r]))
    variants = {}
    for name, raw in report.items():
        norm = standard(raw, tr)
        variants[name] = (norm(raw[tr])[:, 1:] * 0.7, norm(raw[te])[:, 1:] * 0.7)
    hurt, down, helped = fate[tr, :3].T
    pr = corrected(a, v, hurt, np.zeros_like(hurt), buy[tr], variants)
    pk = corrected(a, v, down, hurt, buy[tr], variants)
    pair = np.c_[a, 4 * buy[tr], 3 * hurt].astype("f")
    w = logistic(pair[down > 0], helped[down > 0])
    eta = (v @ w[:-4])[:, None] + 4 * w[None, -4:-1]
    ph = expit(np.stack([eta, eta + 3 * w[-1]], axis=2))
    states = (3 * hurt + down + helped).astype(int)
    branch = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, buy[tr], fate[tr], states, x[te, 1])
    law = expand(code[tr])
    prob, _ = hazard(a, v, buy[tr], branch, initial[tr], code[tr])
    prob *= POSSIBLE[initial[te], None, :]
    # Fold 36 survivor prices into six prices before varying hazards.
    value = np.zeros_like(net, dtype=float).reshape(len(v), 3, 18)
    for k in np.unique(initial[te]):
        idx = initial[te] == k
        value[idx] = blend[idx] @ SHORT[k].T + prob[idx] * (blend[idx] @ (law[k] - SHORT[k]).T)
    final = (value.reshape(net.shape) * net).sum(3).reshape(len(v), 3, 2, 3)

    # Repeat matched Clinozoisite benchmark.
    def joint(hurt, death, helper):
        survivor = np.stack([1 - hurt, hurt], axis=2) * b[:, :, None]
        return np.stack([1 - death, death * (1 - helper), death * helper], axis=3) * survivor[:, :, :, None]

    def outputs(q, key, trade):
        np.testing.assert_allclose(q.sum((1, 2, 3)), 1, atol=1e-5)
        scores["win", key] = (q * final).sum((1, 2, 3))
        scores["victim", key] = q[:, :, 1].sum((1, 2))
        scores["opponent", key] = q[:, :, :, 1:].sum((1, 2, 3))
        scores["intervention", key] = q[:, :, :, 2].sum((1, 2))
        scores["trade", key] = trade

    base = joint(pr["shared"][:, :, 0], pk["shared"], ph)
    scores["win", "timer"] = (base * final).sum((1, 2, 3))
    scores["opponent", "timer"] = base[:, :, :, 1:].sum((1, 2, 3))
    scores["victim", "timer"] = base[:, :, 1].sum((1, 2))

    # Same inputs in the forecast of the race and the casualty heads.
    base_tr = np.c_[a, variants["shared"][0]]
    base_te = np.c_[v, variants["shared"][1]]
    race_x = {}
    forecast = {}
    rr = result[tr]
    for tag, m in family.items():
        norm = standard(m, tr)
        left = np.c_[base_tr, norm(m[tr])[:, 1:] * 0.55, 4 * buy[tr]].astype("f")
        right = np.c_[base_te, norm(m[te])[:, 1:] * 0.55].astype("f")
        race_x[tag] = (left, right)

        def estimate(mask, labels, left=left, right=right):
            w = logistic(left[mask], labels[mask].astype("f"))
            return expit((right @ w[:-3])[:, None] + 4 * w[None, -3:])

        first = estimate(np.ones(len(rr), bool), rr == 1)
        assist = estimate(rr != 1, rr == 2)
        forecast[tag] = np.stack([(1 - first) * (1 - assist), first, (1 - first) * assist], 2)
        scores["cover", tag] = (forecast[tag][:, :, 2] * b).sum(1)
        scores["trigger", tag] = (first * b).sum(1)
    left, right = race_x["race"]
    for key in ("direct", "fireonly", "race"):
        state = np.eye(3, dtype="f")[:, 1:]
        if key == "direct":
            state = state[:, :0]
        if key == "fireonly":
            state = state[:, :1]

        def factor(mask, target, use_death, state=state):
            cols = np.c_[left, 3 * state[rr]]
            if use_death:
                cols = np.c_[cols, hurt * 3]
            w = logistic(cols[mask], target[mask].astype("f"))
            m = right.shape[1]
            eta = (right @ w[:m])[:, None] + 4 * w[None, m : m + 3]
            logits = eta[:, :, None] + 3 * (state @ w[m + 3 : m + 3 + state.shape[1]])
            if use_death:
                return np.stack([expit(logits), expit(logits + 3 * w[-1])], axis=-1)
            return expit(logits)

        yes = np.ones(len(rr), bool)
        wound = factor(yes, hurt, False)
        kill = factor(yes, down, True)
        help = factor(down > 0, helped, True)
        trade = factor((hurt > 0) & (helped > 0), fate[tr, 3], False)
        surv = np.stack([1 - wound, wound], axis=3)
        possibilities = np.stack([1 - kill, kill * (1 - help), kill * help], axis=4) * surv[:, :, :, :, None]
        for tag, prob in forecast.items():
            if key != "race" and tag != "race":
                continue
            weights = prob * b[:, :, None]
            q = (possibilities * weights[:, :, :, None, None]).sum(2)
            outputs(q, tag if key == "race" else key, (possibilities[:, :, :, 1, 2] * weights * trade).sum((1, 2)))
    return scores


def main():
    data = dataset()
    t = build(data, 0)
    rows = []
    report, hand, loaded = features(t, data)
    _, _, cl = timing(t, data, hand)
    seen = cl["seen"]
    family, result, info = contest(t, data, hand, loaded)
    z = arrays(data, t, 0)
    seq = paths(t, z[-2], data[-1])
    site = access(t, data[0], 0)["reach"]
    ix = np.arange(len(hand))
    one = first(t["r"], t["tick"], ix * 0, seen)
    series = t["frame"].series.to_numpy()
    ids = series[np.unique(t["group"], return_index=True)[1]]
    t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
    report2 = {"shared": np.c_[report["ready"], cl["reports"]["timer"]]}
    labels = {
        "win": z[-1],
        "victim": z[4][:, 0],
        "opponent": z[4][:, 1],
        "intervention": z[4][:, 2],
        "trade": z[4][:, 3],
        "trigger": result == 1,
        "cover": result == 2,
    }
    for s, folds in t["folds"].items():
        full = {}
        covered = np.zeros(len(ix), int)
        for train, test in folds:
            tr, te = train[t["group"]] & seen, test[t["group"]] & seen
            assert not np.any(tr & te)
            if s != "maps":
                assert not np.intersect1d(series[tr], series[te]).size
            covered[te] += 1
            for k, v in project(z, tr, te, seq, site, report2, family, result).items():
                full.setdefault(k, np.zeros(len(ix)))[te] = v
        assert np.array_equal(covered, seen)
        for name, y in labels.items():
            p = {k: v for (task, k), v in full.items() if task == name}
            if s == "strict" and name == "win":
                assert abs(np.mean((y[seen] - p["timer"][seen]) ** 2) - 0.17099706) < 1e-6
            scopes = {"all": ix[seen]}
            if s == "strict":
                locked = info["blocked"]
                scopes.update(
                    first=one,
                    blocked=ix[locked],
                    available=ix[seen & ~locked],
                    near=ix[locked & info["close"]],
                    alone=ix[locked & ~info["close"]],
                    active_lock=ix[locked & info["active"]],
                )
            for scope, idx in scopes.items():
                if len(idx) < 15:
                    continue
                pairs = [
                    (key, "race") for key in ("direct", "timer", "fireonly", "geometry", "wrong", "earlier") if key in p
                ]
                compare(t, s, name, scope, y, idx, ix, p, rows, pairs)
            if s == "strict" and name == "cover":
                for truth in (True, False):
                    sel = seen & info["blocked"] & (y == truth)
                    h = np.argmax(np.where(sel, p["race"], -np.inf))
                    print(
                        "example",
                        t["frame"].iloc[h]["map"],
                        t["frame"].iloc[h]["round"],
                        t["r"][h],
                        t["tick"][h],
                        t["v"][h],
                        info["delay"][h],
                        p["race"][h],
                        info["first"][h],
                        info["who"][h],
                        info["other"][h],
                        z[4][h],
                        z[-1][h],
                        flush=True,
                    )
        print(
            s,
            [
                (v["target"], v["ref"], round(float(v["gain"]), 7))
                for v in rows
                if v["split"] == s and v["scope"] == "all" and v["ref"] in ("direct", "timer", "geometry")
            ],
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT / "zoisitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
