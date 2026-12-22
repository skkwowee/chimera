"""Vesuvianite. Track one designated survivor through the casualty process.

Strict +16 development primary is friendly round-win Brier of Role versus
the full Axinite Memory baseline. Keep the same buy posterior, two-second
six-way injury scenarios and full roster-count distribution. Modify only
the later conversion. Designate the observed T carrier, else favor a CT
with kit and the best remaining armor, HP and gear. No opponent knowledge
is needed to define the role. Assume no subsequent transfer of the role.
The current inventory is from +16 even for the separate +32 landmark.

In training only, track whether that player remains alive after two
seconds and after each subsequent death until a team runs out of players.
Same paths and tie rule as Peridot. Prices distinguish retained resources
using a survival indicator centered on current remaining count divided
by initial count. Given each possible victim fate and count, forecast
helper inclusion probabilities from a legal train-only survival fit and
a fixed-size conditional subset law. Apply the observed hypothetical
victim fate exactly. Recursion has two prices for every count pair.
If a further friendly death occurs, any remaining designated player has
one over the remaining team size chance to die. The other resources and
position stay at the initial observation. This is an approximation,
not a forecast of the actual post-fight inventory or kit recovery.

Uniform ignores all identities at two seconds. Exchangeable knows only
the victim fate and count with equal helper odds. Wrong odds rotate
the helper vulnerability assignments within team. Other retrains with
the next living teammate as role. Gear selects on resources without
carrier or kit preference. Static keeps the initial value features but
learns no interaction with retention. The survival task is staying
alive through two seconds or earlier round end. First selects one
wound per round. Baseline shares current friendly telemetry and
anonymous hearing and sight proxies as in Axinite.

Refit each clock separately, keeping those with no death through
decision. Strict excludes both teams, map and event. Teams permits map
overlap. Maps permits other demos from the same series, Map_series
blocks those. Ages and refits overlap. Series intervals condition on
forecasts without a search adjustment. No reserved data.
"""

import numpy as np
import pandas as pd
from anorthitevalue16 import inputs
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
from jaspervalue16 import allocate
from onyxvalue16 import arrays
from peridotvalue16 import recurse
from scipy.special import expit
from tourmalinitevalue16 import access
from zirconolitevalue16 import corrected


def prepare(t, age, raw, end, matrix, turn):
    k = "willowfinvalue-impact" if not age else "ulmusvalue"
    i = np.arange(len(t["r"]))
    g = t["g"]
    rank = np.arange(len(g)) - t["begin"][g] + 1
    slot = np.zeros((len(i), 5), int)
    slot[:, 0] = t["v"]
    slot[g, rank] = t["person"]
    live = np.arange(5) <= t["size"][:, None]
    assert ((slot // 5 == t["side"][:, None]) | ~live).all()
    with np.load(OUT / f"{k}-local.npz") as f:
        key = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        ok = ~key.duplicated()
        j = key[ok].get_indexer(pd.MultiIndex.from_arrays([t["r"], t["tick"] + min(16, age)]))
        assert (j >= 0).all()
        firstrow = np.flatnonzero(ok)
        fields = f["fields"]
        np.testing.assert_array_equal(fields, fields[firstrow[key[ok].get_indexer(key)]])
        carrier, drawn, zone, kit = (fields[firstrow[j, None], slot] & live[:, :, None]).transpose(2, 0, 1)
    assert carrier.sum(1).max() == 1 and not carrier[t["side"] == 1].any()
    assert not kit[t["side"] == 0].any()
    n = t["size"] + 1

    pose = np.zeros((len(i), 5, 3), "f")
    pose[:, 0] = t["injured"][:, -1, 5:8]
    pose[g, rank] = t["track"][:, -1, 5:8]
    hp, vest, gear = pose.transpose(2, 0, 1)
    material = hp / 100 + 0.25 * (vest > 0) + gear / 4000
    best = np.where(live, material, -1).argmax(1)
    pick = np.where(live, material + 10 * carrier + 5 * kit, -1).argmax(1)
    roles = dict(role=pick, gear=best, other=(pick + 1) % n)
    strength = material - material.sum(1, keepdims=True) / n[:, None]
    deadline = np.exp(-np.maximum(0, 115 - t["clock"] - age / 64) / 20)

    def terms(ix):
        return np.c_[
            np.ones(len(i)),
            2 * strength[i, ix],
            2 * carrier[i, ix],
            2 * kit[i, ix],
            deadline * carrier[i, ix] * 3,
            (hp[i, ix] / 100 - 0.75),
            gear[i, ix] / 4000 - 0.75,
        ].astype("f")

    names = {key: (a, terms(a)) for key, a in roles.items()}
    # Replay labels, never read as test features.
    events = raw[(raw[:, 5] == 1) & (raw[:, 3] >= 0)]
    lo, hi = np.searchsorted(events[:, 0], [t["r"], t["r"] + 1])
    rng = np.random.default_rng(16)
    seq = []
    alive = live.copy()
    for j, (l, r) in enumerate(zip(lo, hi, strict=True)):
        stamp = t["tick"][j] + age
        subset = events[l:r]
        elapsed = subset[:, 1] - stamp
        lost = subset[(elapsed > 0) & (elapsed <= 128), 3]
        alive[j] &= ~np.isin(slot[j], lost)
        current = alive[j].copy()
        later = subset[elapsed > 128]
        if len(np.unique(later[:, 1])) < len(later):
            later = later[np.lexsort((rng.random(len(later)), later[:, 1]))]
        state = int(end[j])
        for actor in later[:, 3]:
            if min(US[state], THEM[state]) == 0:
                break
            rival = int(actor // 5 != t["side"][j])
            seq.append((j, state, 0, rival, *current))
            current[slot[j] == actor] = False
            state -= 1 if rival else 6
        seq.append((j, state, 1, 0, *current))
    seq = np.asarray(seq, dtype=int).T
    assert np.array_equal(US[seq[1]], seq[4:].sum(0))
    return seq, dict(
        live=live,
        rank=rank,
        alive=alive,
        n=n,
        names=names,
        model=np.c_[matrix, turn, carrier[g, rank], kit[g, rank]],
        carrier=carrier.any(1),
    )


def project(z, tr, te, seq, extra, report, t, info):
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
    valid = tr[seq[0]]
    ids, branch, last, next_enemy = seq[:4, valid]
    actual = seq[4:, valid].T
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

    norm = standard(extra, tr)
    l, r = norm(extra[tr])[:, 1:] * 0.5, norm(extra[te])[:, 1:] * 0.5
    left = np.c_[lhs[:, core], l]
    right = np.c_[rhs[:, core], r]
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
    cause = 3 * states + fate[tr, 4].astype(int)
    net = rest(a, v, buy[tr], fate[tr], states, x[te, 1])
    law = expand(code[tr])
    prob, _ = hazard(a, v, buy[tr], cause, initial[tr], code[tr])
    prob *= POSSIBLE[initial[te], None, :]

    p1 = pr["shared"][:, :, 0]
    p2 = pk["shared"]
    u = np.stack([1 - p1, p1], axis=2) * b[:, :, None]
    weights = np.stack([1 - p2, p2 * (1 - ph), p2 * ph], axis=3) * u[:, :, :, None]
    prob18 = (weights.reshape(len(v), 3, 6, 1) * net).reshape(len(v), 3, 2, 9)
    full = np.zeros((len(v), 3, 2, 36))
    for k in np.unique(initial[te]):
        take = initial[te] == k
        for codeidx in (0, 1):
            ix = slice(9 * codeidx, 9 * codeidx + 9)
            pp = prob18[take, :, codeidx]
            full[take, :, codeidx] = pp @ SHORT[k, ix] + (pp * prob[take, :, ix]) @ (law[k, ix] - SHORT[k, ix])
    np.testing.assert_allclose(full.sum((1, 2, 3)), 1, atol=1e-5)
    g = t["g"]
    m = info["model"]
    tf = standard(m, tr[g])
    w = logistic(tf(m[tr[g]]), info["alive"][g, info["rank"]][tr[g]].astype("f"))
    odds = np.zeros_like(info["live"], "f")
    sel = te[g]
    odds[g[sel], info["rank"][sel]] = tf(m[sel]) @ w
    rotate = odds.copy()
    rotate[g, info["rank"]] = odds[g, info["rank"][t["wrong"]]]
    laws = {
        k: allocate(arr[te], info["live"][te])
        for k, arr in [("role", odds), ("wrong", rotate), ("exchangeable", odds * 0)]
    }
    n = info["n"]
    uniform = US[None, :] / n[te, None]
    base = np.c_[left[local], buy[ids] * scale[branch, None], card[branch]]

    def fit_price(tag, static=False):
        count_terms = 0
        if tag == "baseline":
            design = base
        else:
            idx, terms = info["names"][tag]
            retain = actual[np.arange(len(ids)), idx[ids]] - US[branch] / n[ids]
            count_terms = terms.shape[1]
            mult = 1 if static else retain[:, None]
            design = np.c_[base, terms[ids] * mult].astype("f")

        def fit(mask, target):
            w = logistic(design[mask], target[mask].astype("f"))
            m = left.shape[1]
            eta = (
                (right @ w[:m])[:, None, None]
                + w[None, m : m + 3, None] * scale
                + card @ w[m + 3 : m + 3 + card.shape[1]]
            )
            if not count_terms:
                return np.broadcast_to(expit(eta)[:, :, :, None], (*eta.shape, 2))
            coeff = (terms[te] @ w[-count_terms:])[:, None, None, None]
            active = np.ones(2) if static else np.arange(2) - uniform[:, None, :, None]
            return expit(eta[:, :, :, None] + active * coeff)

        stop = fit(live, last)
        settle = fit(last > 0, y[ids])
        edge = fit(last == 0, next_enemy)
        pooled = fit(np.ones_like(live), y[ids])
        if tag == "baseline":
            roll = np.repeat(recurse(stop[..., 0], settle[..., 0], edge[..., 0])[..., None], 2, axis=3)
        else:
            roll = settle.copy()
            for k in np.flatnonzero(np.minimum(US, THEM) > 0):
                lose = roll[:, :, k - 6].copy()
                lose[:, :, 1] += (lose[:, :, 0] - lose[:, :, 1]) / US[k]
                later = edge[:, :, k] * roll[:, :, k - 1] + (1 - edge[:, :, k]) * lose
                roll[:, :, k] = stop[:, :, k] * settle[:, :, k] + (1 - stop[:, :, k]) * later
        return 0.5 * (price[..., None] + pooled * (1 - freq[:, None, None, None]) + roll * freq[:, None, None, None])

    def integrate(key, price, present):
        scores["win", key] = (
            full * (price[:, :, None, :, 0] + present[:, None] * (price[:, :, None, :, 1] - price[:, :, None, :, 0]))
        ).sum((1, 2, 3))

    integrate("baseline", fit_price("baseline"), uniform[:, None])
    integrate("static", fit_price("role", True), uniform[:, None])
    for role, (idx, _) in info["names"].items():
        roll = fit_price(role)
        for name, law in laws.items():
            if name != "role" and role != "role":
                continue
            event = law[np.arange(len(v)), :, :, idx[te]][:, :, US]
            key = role if name == "role" else name
            integrate(key, roll, event)
            if role == "role":
                scores["retained", key] = (full * event[:, None]).sum((1, 2, 3))
        if role == "role":
            integrate("uniform", roll, uniform[:, None])
            scores["retained", "uniform"] = (full * uniform[:, None, None]).sum((1, 2, 3))
    return scores


def compare(t, s, name, scope, y, idx, bank, rows):
    table = t["frame"].iloc[idx]
    if name == "win":
        pairs = [("baseline", "role"), ("static", "role"), ("other", "role"), ("gear", "role")]
        if scope == "all":
            pairs.extend([("baseline", "gear"), ("baseline", "static")])
    else:
        pairs = []
    pairs.extend([(k, "role") for k in ("uniform", "wrong", "exchangeable")])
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
                rounds=np.unique(t["r"][idx]).size,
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
    rows = []
    for age in (16, 32):
        t = build(data, age)
        z = arrays(data, t, age)
        matrix, variants, team, heard, quiet, frozen = inputs(t, data, age)
        seq, info = prepare(t, age, data[-1], z[-2], matrix, variants["response"])
        ix = np.arange(len(t["r"]))
        np.testing.assert_array_equal(info["alive"][:, 0], z[4][:, 0] == 0)
        role = info["names"]["role"][0]
        truth = info["alive"][ix, role]
        one = first(t["r"], t["tick"], ix * 0, ix >= 0)
        site = access(t, data[0], age)["reach"]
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
                bank = project(z, tr, te, seq, site, {"shared": team["shared"]}, t, info)
                for key, val in bank.items():
                    output.setdefault(key, np.zeros(len(te)))[te] = val
            assert (cover == 1).all()
            for name, y in [("win", z[-1]), ("retained", truth)]:
                bank = {k: v for (task, k), v in output.items() if task == name}
                scores = {k: round(float(np.mean((v - y) ** 2)), 8) for k, v in bank.items()}
                print(age, s, name, scores, flush=True)
                if s == "strict" and name == "win":
                    assert abs(scores["baseline"] - {16: 0.161837279, 32: 0.163914664}[age]) < 1e-6
                    for sign in (1, -1):
                        possible = info["carrier"] & (role == 0)
                        h = np.argmax(np.where(possible, sign * (bank["role"] - bank["baseline"]), -np.inf))
                        print(
                            "example",
                            t["frame"].iloc[h]["map"],
                            t["frame"].iloc[h]["round"],
                            t["r"][h],
                            t["tick"][h],
                            t["v"][h],
                            bank["baseline"][h],
                            bank["role"][h],
                            output["retained", "role"][h],
                            truth[h],
                            y[h],
                            flush=True,
                        )
                masks = dict(all=ix)
                if s == "strict":
                    masks.update(
                        first=one,
                        carrier=ix[info["carrier"]],
                        role_hit=ix[role == 0],
                        helper=ix[role != 0],
                        defense=ix[t["side"] == 1],
                        carrier_hit=ix[info["carrier"] & (role == 0)],
                    )
                for scope, idx in masks.items():
                    compare(t, s, name, scope, y, idx, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "vesuvianitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
