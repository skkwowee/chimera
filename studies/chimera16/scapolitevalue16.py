"""Scapolite. Competing friendly responses within a two-second trade window.

Primary: strict friendly win Brier at +16. Compare Half to Axinite Memory.
Keep the forecast of the original victim's survival and the estimated
economic state from Axinite. Conditional on each buyer tier and wounded
player outcome, price every living helper's chance of dealing damage,
killing the attacker given damage, then trading or keeping the helper
alive given the kill. Fit the last trade head only on paths where the
victim also died. Integrate all these possibilities without observed
future outcomes. The original attacker is anonymous for inference.

A helper's shot competes with other friendly angles. Condition on
alternative teammates' current orientation, fire, proximity and
turn-to-bearing alignment. A helper's chance of killing the attacker
is exclusive: sum over helpers, projecting back to one only if necessary.
Linked uses this forecast and preserves the Axinite relative odds of
other vs no killer. Half averages Linked and Axinite, without any tuning.
Ranking keeps Axinite helper mass fixed within each scenario and allots
it across helpers proportional to their forecast. Standalone omits
competing helpers. Rotate assigns another helper's angular change.
Earlier substitutes prior motion. Activity keeps the focal response but
retains only proximity and recent weapons fire on the other helpers.
Stationary_peer uses their initial alignment. Wounded_lives and
Wounded_dies update only one hypothetical branch. Both average over
all possible victim outcomes, without any filtering on held labels.
These are exploratory checks following the primary result.
Alerts take first qualifying tick then highest probability per round
at .10 for trade and .20 for safety. Lead counts to the helper kill,
not to any preceding fire. No eligibility change for late effects. Freeze retains the report and initial
aim but no new alignment. Conditioning always uses observed buys and
events in training folds only. For comparability all team forecasts
retain the same price model, public history and non-helper terms.
Sequence and direct are Anorthite named-helper benchmarks.

Delays, cue assumptions and endpoint definitions follow Anorthite.
The latest 8-tick anonymous gun bin within the 24 ticks through dispatch
(16 ticks before decision) is interpreted relative to each helper's aim.
Shared team telemetry is an optimistic approximation. No claim of
audibility or intentional response. Current clock requires no death
since impact. Use all qualifying decisions, including multiple
opportunities per round. First takes one wound per round. Quiet requires
a report but no helper discharge in 32 ticks and no sampled helper sight.
Strict excludes event, teams and map; Teams allows shared maps; Maps
allows shared series; Map_series also excludes these series. Development
only. Refits overlap. Bootstrap series with fixed predictions.
"""

import numpy as np
import pandas as pd
from anorthitevalue16 import inputs, outcomes, personal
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
    intervals,
    logistic,
    rest,
)
from ilmenitevalue16 import scale as standard
from onyxvalue16 import arrays
from peridotvalue16 import paths, recurse
from scipy.special import expit
from tourmalinitevalue16 import access
from zirconolitevalue16 import corrected


def context(t, matrix, roles, frozen):
    g = t["g"]
    slots = np.arange(4)[None, :]
    idx = t["begin"][g, None] + slots
    ok = (slots < t["size"][g, None]) & (idx != np.arange(len(g))[:, None])
    idx = idx.clip(max=len(g) - 1)
    fire = t["now"][:, 6]
    gap = np.linalg.norm(t["track"][:, -1, :3] - t["injured"][g, -1, :3], axis=1)
    near = np.exp(-gap / 700)

    def enrich(q, rival=None):
        if rival is None:
            rival = q
        other = np.c_[rival[:, 1], rival[:, 1] * fire, rival[:, 2], near * fire, near]
        maximum = np.where(ok[:, :, None], other[idx], 0).max(1)
        return np.c_[q, maximum, maximum[:, 0] * q[:, 1], maximum[:, 2] * fire]

    allroles = dict(
        linked=enrich(roles["response"]),
        standalone=roles["response"],
        freeze=enrich(frozen),
        stationary_peer=enrich(roles["response"], frozen),
        activity=enrich(roles["response"], np.zeros_like(frozen)),
        earlier=enrich(roles["earlier"]),
        rotate=enrich(roles["swap"]),
    )
    return allroles


def named(z, t, matrix, ctx, labels, tr, te):
    g = t["g"]
    train = tr[g]
    test = te[g]
    buy = z[3][g][train]
    hurt = z[4][g, 0][train]
    cols = standard(matrix, train)
    a = cols(matrix[train])
    v = cols(matrix[test])
    variants = {}
    for name, val in ctx.items():
        norm = standard(val, train)
        variants[name] = norm(val[train])[:, 1:], norm(val[test])[:, 1:]
    damage = labels["damage"][train]
    kill = labels["kill"][train]
    assert not (kill & ~damage).any()
    landed = corrected(a, v, damage.astype("f"), hurt, buy, variants)

    def conditional(mask, outcome):
        trainx = np.c_[a[mask], 4 * buy[mask], 3 * hurt[mask]].astype("f")
        w = logistic(trainx, labels[outcome][train][mask].astype("f"))
        eta = (v @ w[:-4])[:, None] + 4 * w[None, -4:-1]
        return expit(np.stack([eta, eta + 3 * w[-1]], 2))

    convert = conditional(damage, "kill")
    safe = conditional(kill, "safe")
    traded = conditional(kill & (hurt > 0), "trade")
    traded[:, :, 0] = 0
    return {key: landed[key] * convert for key in ctx}, safe, traded


def project(z, tr, te, seq, extra, report, t, labels, matrix, ctx, roles):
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

    p1 = pr["shared"][:, :, 0]
    p2 = pk["shared"]
    u = np.stack([1 - p1, p1], axis=2) * b[:, :, None]
    original = p2 * ph
    rest_prob = p2 * (1 - ph) / (1 - original).clip(min=1e-8)

    def scenario(key, h):
        danger = h + (1 - h) * rest_prob
        q = np.stack([1 - danger, danger - h, h], axis=3) * u[:, :, :, None]
        scores["economic", key] = (q * final).sum((1, 2, 3))
        scores["helped", key] = (h * u).sum((1, 2))
        scores["danger", key] = (danger * u).sum((1, 2))

    scenario("anchor", original)
    decisions, safe, trade = named(z, t, matrix, ctx, labels, tr, te)
    g = t["g"]
    new = np.cumsum(te)[g[te[g]]] - 1
    start = np.flatnonzero(np.r_[True, new[1:] != new[:-1]])
    for key, paths_k in decisions.items():
        total = np.add.reduceat(paths_k, start, axis=0)
        h = total.clip(max=1)
        fraction = paths_k / total[new].clip(min=1e-10)

        def marginal(name, h, fraction=fraction):
            m = fraction * (u * h)[new]
            for what, term in (("safe", safe), ("trade", trade), ("kill", 1)):
                scores[what, name] = (m * term).sum((1, 2))

        scenario(key, h)
        marginal(key, h)
        if key == "linked":
            scenario("half", 0.5 * (original + h))
            marginal("half", 0.5 * (original + h))
            marginal("ranking", original)
            scenario("wounded_lives", np.stack([h[:, :, 0], original[:, :, 1]], axis=2))
            scenario("wounded_dies", np.stack([original[:, :, 0], h[:, :, 1]], axis=2))
    prior = personal(tr[g], te[g], matrix, roles, labels)
    for name in ("kill", "trade", "safe"):
        scores[name, "sequence"] = prior[name, "sequence"]
        scores[name, "direct"] = prior[name, "response"]
    loose = np.add.reduceat(prior["kill", "sequence"], start).clip(max=1)
    scenario("loose", np.broadcast_to(loose[:, None, None], original.shape))
    return scores


def compare(t, s, name, scope, y, idx, groups, bank, rows):
    table = t["frame"].iloc[groups[idx]]
    if "anchor" in bank:
        pairs = [("anchor", "half"), ("anchor", "linked"), ("loose", "linked")]
    else:
        pairs = [("sequence", "linked"), ("sequence", "half"), ("sequence", "ranking"), ("direct", "linked")]
    if scope == "all":
        pairs.extend(
            [(k, "linked") for k in ("freeze", "earlier", "rotate", "standalone", "activity", "stationary_peer")]
        )
    if scope == "all" and "anchor" in bank:
        pairs.extend([("anchor", "wounded_lives"), ("anchor", "wounded_dies")])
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
                age=t["age"],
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


def evaluate(t, age, s, z, variants, heard, quiet, frozen, labels, kill, output, rows):
    g = t["g"]
    n = len(t["r"])
    r = np.arange(n)
    one = first(t["r"], t["tick"], r * 0, np.ones(n, bool))
    first_mask = np.isin(g, one)
    for key, y in dict(
        kill=labels["kill"],
        trade=labels["trade"],
        safe=labels["safe"],
        economic=z[-1],
        danger=z[4][:, 1],
        helped=z[4][:, 2],
    ).items():
        bank = {k: v for (task, k), v in output.items() if task == key}
        if key == "economic" and s == "strict":
            assert abs(np.mean((bank["anchor"] - y) ** 2) - {16: 0.161837279, 32: 0.163914664}[age]) < 1e-6
        if key == "safe" and s == "strict" and age == 16:
            assert abs(np.mean((bank["sequence"] - y) ** 2) - 0.031968930) < 1e-6
        groups = g if key in labels else r
        masks = {"all": np.arange(len(groups))}
        if s == "strict":
            if key in labels:
                masks.update(quiet=np.flatnonzero(quiet & heard), first=np.flatnonzero(first_mask))
            else:
                masks.update(first=one)
        for scope, idx in masks.items():
            compare(t, s, key, scope, y, idx, groups, bank, rows)
        if key in ("trade", "safe") and s == "strict":
            threshold = 0.1 if key == "trade" else 0.2
            for model in ("sequence", "linked", "half"):
                p = bank[model]
                called = first(t["r"][g], t["tick"][g], p, p >= threshold)
                correct = called[y[called]]
                rows.append(
                    dict(
                        age=age,
                        split=s,
                        target=key,
                        scope="alert",
                        ref="fixed",
                        model=model,
                        n=len(called),
                        series=t["frame"].iloc[g[called]].series.nunique(),
                        rounds=len(called),
                        rate=y[called].mean(),
                        mean=p[called].mean(),
                        brier=np.mean((p[called] - y[called]) ** 2),
                        hits=len(correct),
                        halfsec=int((kill[correct] >= 32).sum()),
                        second=int((kill[correct] >= 64).sum()),
                    )
                )
        if key == "trade" and s == "strict":
            for sign in [True, False]:
                delta = bank["linked"] - bank["sequence"]
                ok = (y == sign) & heard & quiet
                if not ok.any():
                    continue
                j = np.argmax(np.where(ok, delta, -np.inf))
                i = g[j]
                print(
                    "example",
                    age,
                    sign,
                    t["frame"].iloc[i]["map"],
                    t["frame"].iloc[i]["round"],
                    t["r"][i],
                    t["tick"][i],
                    t["v"][i],
                    t["person"][j],
                    kill[j],
                    labels["safe"][j],
                    bank["sequence"][j],
                    bank["linked"][j],
                    output["economic", "anchor"][i],
                    output["economic", "linked"][i],
                    t["win"][i],
                    flush=True,
                )


def main():
    data = dataset()
    rows = []
    for age in (16, 32):
        t = build(data, age)
        z = arrays(data, t, age)
        seq = paths(t, z[-2], data[-1])
        labels, kill = outcomes(t, data[-1])
        site = access(t, data[0], age)["reach"]
        matrix, variants, team, heard, quiet, frozen = inputs(t, data, age)
        ctx = context(t, matrix, variants, frozen)
        np.testing.assert_array_equal(np.add.reduceat(labels["kill"].astype(int), t["begin"]), z[4][:, 2])
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        for s, folds in t["folds"].items():
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                bank = project(z, tr, te, seq, site, {"shared": team["shared"]}, t, labels, matrix, ctx, variants)
                for key, val in bank.items():
                    idx = te[t["g"]] if key[0] in labels else te
                    output.setdefault(key, np.zeros(len(idx)))[idx] = val
            assert (cover == 1).all()
            evaluate(t, age, s, z, variants, heard, quiet, frozen, labels, kill, output, rows)
            print(
                age,
                s,
                [
                    (a["target"], round(a["gain"], 7))
                    for a in rows
                    if a["age"] == age
                    and a["split"] == s
                    and a["scope"] == "all"
                    and a["ref"] in ("anchor", "sequence")
                    and a["model"] == "linked"
                ],
                flush=True,
            )
    pd.DataFrame(rows).to_csv(OUT / "scapolitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
