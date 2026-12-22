"""Andalusite. Price recovery options, not just one kit or C4 carrier.

Strict development +16 friendly injury primary: round-win Brier comparing
Access against Vesuvianite Role and a matched static control. Keep that
model's recursive and pooled values, change only the other half of the
forecast, Class. Integrate over all 32 possible surviving friendly sets
two seconds after the landmark, both roster counts and three possible
opponent purchase classes. Actual future survivors and enemy buys only
enter training and evaluation. No held forecasts in training.

For T, estimate access by living carrier or surviving teammates near
its current position. Use a proximity penalty for height separation,
and a clock penalty for recovering and going on to plant. CT access is
at least one kit bearer retained. Consider the remaining players'
armor, health and gear and proximity to both sites. All attributes
and positions frozen at decision. Deaths only change availability.
Lost carriers are assumed to drop C4 where observed at the landmark.
Proxy labels refer to the original roster and current geometry.
These proxies do not measure an actual pickup or intent.

Follow-up recovery experiment. Forecast a verified carrier-death drop
in the next 128 ticks with both teams retaining someone through that
window and no verified pickup in the 320 ticks following the drop.
Short rounds remain in scope. Missing pickup includes round ending.
Count only unambiguous drops in Recovergrid by the current carrier.
A tied release or a different carrier will not count. The loss could
coincide with round resolution, so this is not a causal price.

Fit conditional odds on training cases where the owner dies and
both teams retain a player. Integrate over forecast casualty sets,
using the distance of the closest survivor to the carrier, the
owner's current location, health, clock and remaining headcounts.
Controls forecast the event directly, replace the conditional
probability with training prevalence, or change assignment. Burn adds
the owner-death branch and the uncollected-drop branch to the
Class price, on clocks with carrier. LostOnly omits the latter.
Contact is a direct logistic benchmark adding carrier-personal cues,
formation, injury, motion and pooled team reports. NoNear removes
distance to closest survivor in the conditional model. Alerts are
the first per round above 30% projected risk on the eligible carrier
clocks. They report lead to the actual drop, not time until pickup.
First in the Brier tables selects the first eligible injury in each
round overall, then restricts scope. FirstCarrier reverses the order. Private teammate
telemetry pooled as a friendly team, not one player's perception.
No hidden enemy positions, aim or current gear used at prediction.

Static trains on the current roster, Material only on surviving
resources, NoBackup excludes recovery and retaining spare kits,
Wrong cycles helper vulnerability estimates, Exchangeable uses equal
helper survival odds given victim fate, and Rotate reassigns inventory
and geometry across all living friendlies when training and pricing.
First is the first eligible injury per round. Strict holds out teams,
map and event. Teams allows map overlap, Maps can overlap series and
Map_series excludes that. Paired series intervals condition on fixed
predictions. Development only, no multiplicity adjustment.
"""

import numpy as np
import pandas as pd
from anorthitevalue16 import inputs
from grovegrid16 import routes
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
from vesuvianitevalue16 import prepare
from zirconolitevalue16 import corrected

PAT = ((np.arange(32)[:, None] >> np.arange(5)) & 1).astype("f")
SIZE = PAT.sum(1).astype(int)


def options(t, d, info):
    i = np.arange(len(t["r"]))
    g, rank = t["g"], info["rank"]
    live = info["live"]
    carrier = np.zeros_like(live)
    kit = np.zeros_like(live)
    carrier[g, rank], kit[g, rank] = info["model"][:, -2:].T
    # Read exact inventories, including wounded slot.
    with np.load(OUT / "ulmusvalue-local.npz") as f:
        key = pd.MultiIndex.from_arrays([f["r"], f["tick"]])
        ok = ~key.duplicated()
        j = key[ok].get_indexer(pd.MultiIndex.from_arrays([t["r"], t["tick"] + 16]))
        assert (j >= 0).all()
        fields = f["fields"][np.flatnonzero(ok)[j], t["v"]]
        carrier[:, 0], kit[:, 0] = fields[:, 0], fields[:, 3]
    np.testing.assert_array_equal(carrier.any(1), info["carrier"])
    x = np.zeros((len(i), 5, 8), "f")
    x[:, 0] = t["injured"][:, -1, :8]
    x[g, rank] = t["track"][:, -1, :8]
    xyz = x[:, :, :3]
    dist = routes(d, t["r"], xyz[:, None])[:, 0]
    owner = carrier.argmax(1)
    delta = xyz - xyz[i, owner, None]
    reach = np.linalg.norm(delta, axis=-1) + 2 * abs(delta[:, :, 2])
    available = carrier.any(1) | kit.any(1)
    backup = live & (((reach <= 350) & carrier.any(1)[:, None]) | kit)
    assert (backup.any(1) == available).all()
    now = live @ (2 ** np.arange(5))
    end = info["alive"] @ (2 ** np.arange(5))
    held = (backup.astype("f") @ PAT.T) > 0
    pick = info["names"]["role"][0]
    main = (np.arange(5) == pick[:, None]) & available[:, None]
    assert (main <= backup).all()
    inside = main.astype("f") @ PAT.T > 0
    until = np.maximum(0, 115 - t["clock"] - 0.25)
    late = np.exp(-until / 18)
    on = t["injured"][:, -1, 13] > 0
    mark = carrier.any(1) & ~on
    own = mark[:, None]

    def create(offset):
        k = (np.arange(5) + offset) % info["n"][:, None]
        loc = (i[:, None], k)
        keep = live[:, None] & PAT[None].astype(bool)
        hp, vest, gear = x[loc][:, :, 5:8].transpose(2, 0, 1)
        count = keep.sum(2)
        best = np.maximum(1, count)

        def top(value):
            return (value[:, None] * keep).max(2)

        def total(value):
            return (value[:, None] * keep).sum(2)

        funds = total(gear / 4000)
        health = total(hp / 100)
        material = np.stack(
            [funds, health, total(vest > 0), funds / best, health / best, top(gear / 4000), top(hp / 100)], axis=-1
        )
        keepmain = top(main[loc])
        zone = np.exp(-dist[loc] / 800)
        a, b = top(zone[:, :, 0]), top(zone[:, :, 1])
        site = dist[i, owner].min(1)
        main_eta = site[:, None] / 220 + 3.2 - until[:, None]
        nearest = np.where(keep, reach[loc][:, None], 1e5).min(2)
        left = expit((until[:, None] - 3.2 - site[:, None] / 220 - nearest / 220) / 2)
        coord = top(np.exp(-reach[loc] / 480))
        deadline = late[:, None]
        single = np.stack(
            [
                keepmain * own,
                keepmain * own * expit(-main_eta / 2),
                keepmain * kit.any(1)[:, None],
                np.minimum(a, b),
                np.maximum(a, b),
            ],
            axis=2,
        )
        active = top(kit[loc])
        reserve = np.stack(
            [active, active * on[:, None], own * coord, own * left, own * deadline * coord, top(backup[loc]) * own],
            axis=2,
        )
        return [part.astype("f") for part in (material, single, reserve)]

    mat, solo, recovery = create(0)
    info.update(
        options=dict(
            material=mat,
            nobackup=np.concatenate([mat, solo], 2),
            access=np.concatenate([mat, solo, recovery], 2),
            rotate=np.concatenate(create(1), 2),
        ),
        now=now,
        end=end,
        possible=available,
        multiple=backup.sum(1) > 1,
        held=held,
        replace=held & ~inside,
        owner=owner,
    )

    slots = np.zeros_like(live, int)
    slots[:, 0] = t["v"]
    slots[g, rank] = t["person"]
    who = slots[i, owner]
    with np.load(OUT / "recovergrid-local.npz") as f:
        r, tick, actor, wait = (f[k] for k in ("r", "tick", "who", "wait"))
    valid = mark & ~info["alive"][i, owner] & info["alive"].any(1)
    lag = np.zeros(len(i), int)
    delays = np.zeros_like(lag)
    for j in i[valid]:
        dt = tick - t["tick"][j] - 16
        a = np.flatnonzero((r == t["r"][j]) & (dt > 0) & (dt <= 128) & (actor == who[j]))
        assert len(a) <= 1
        if len(a):
            lag[j] = dt[a[0]]
            delays[j] = wait[a[0]]
    lost = (lag > 0) & ((delays == -1) | (delays > 320))
    near = np.where((PAT[None] > 0) & live[:, None] & ~carrier[:, None], reach[:, None], 1e5).min(2)
    k = i, owner
    hp = x[k][:, 5] / 100
    gun = x[k][:, 7] / 4000
    base = np.c_[
        np.ones(len(i)), hp, gun, owner == 0, dist[k].min(1).clip(0, 3200) / 1000, late, t["size"] / 4, t["other"] / 5
    ]
    info.update(valid=valid, lost=lost, lag=lag, wait=delays, mark=mark, who=who, near=np.exp(-near / 500), base=base)


def subsets(odds, live):
    valid = (~live).astype("f") @ PAT.T == 0
    w = np.exp(np.clip(odds @ PAT.T, -25, 25)) * valid
    ix = (1 - PAT[:, 0].astype(int)) * 6 + SIZE
    den = w @ np.eye(12)[ix]
    return w / den[:, ix].clip(1e-20)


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

    idx = info["names"]["role"][0]
    law = allocate(odds[te], info["live"][te])
    named = law[np.arange(len(v)), :, :, idx[te]][:, :, US]
    role_price = fit_price("role")
    integrate("role", role_price, named)
    other = scores["win", "role"] - 0.5 * (full * price[:, :, None, :]).sum((1, 2, 3))

    def distribution(scores):
        w = subsets(scores[te], info["live"][te])
        f = full.reshape(len(v), 3, 2, 6, 6)
        joint = f[:, :, (1 - PAT[:, 0]).astype(int), SIZE, :] * w[:, None, :, None]
        np.testing.assert_allclose(joint.sum((1, 2, 3)), 1, atol=1e-5)
        return joint

    laws = {k: distribution(arr) for k, arr in [("access", odds), ("wrong", rotate), ("exchangeable", odds * 0)]}
    for k, p in laws.items():
        for label in ("held", "replace"):
            scores[label, k] = (p.sum((1, 3)) * info[label][te]).sum(1)
    count_id = 6 * SIZE[:, None] + np.arange(6)
    for tag in ("material", "nobackup", "rotate", "static", "access"):
        fields = info["options"]["access" if tag == "static" else tag]
        # Static fixes identity mask at observed full friendly roster.
        use = info["now" if tag == "static" else "end"]
        train = fields[np.flatnonzero(tr), use[tr]]
        norm = standard(train, np.ones(len(train), bool))
        probe = fields[te] if tag != "static" else fields[np.flatnonzero(te), use[te], None]
        f = norm(train)[:, 1:] * 0.45
        test = norm(probe.reshape(-1, fields.shape[-1]))[:, 1:].reshape(len(v), -1, f.shape[-1]) * 0.45
        w = logistic(np.c_[lhs, q, VALUE[count], f], y[tr])
        offset = lhs.shape[1]
        init = (rhs @ w[:offset])[:, None] + now[te, None] * w[offset : offset + 3]
        gain = test @ w[offset + 9 :]
        charges = VALUE[count_id] @ w[offset + 3 : offset + 9]
        value = expit(init[:, :, None, None] + gain[:, None, :, None] + charges)
        for k, p in laws.items():
            if tag != "access" and k != "access":
                continue
            scores["win", tag if k == "access" else k] = other + 0.5 * (value * p).sum((1, 2, 3))

    # Conditional and direct recovery models. Only tr selects realized loss scenarios.
    i = np.arange(len(te))
    carrier = info["mark"]
    a = carrier & tr
    lost = info["lost"]
    risk = info["valid"] & (THEM[end] > 0)
    event = lost & risk
    e = tr & risk
    base = info["base"]
    near = info["near"]
    direct = np.c_[base, near[i, info["now"]]]
    m = logistic(np.c_[lhs[carrier[tr]], direct[a, 1:]], event[a].astype("f"))
    scores["burnrisk", "direct"] = expit(np.c_[rhs, direct[te, 1:]] @ m)
    # Match actor-level cue inputs for a second direct benchmark.
    helper = info["owner"] > 0
    qx = np.zeros((len(te), info["model"].shape[1]), "f")
    qx[helper] = info["model"][t["begin"][helper] + info["owner"][helper] - 1]
    px = np.c_[direct[:, 1:], qx, extra, report["shared"]]
    normal = standard(px, a)
    c = normal(px)[:, 1:] * 0.5
    m = logistic(np.c_[lhs, mot(moves[tr])[:, 1:], c[tr]][carrier[tr]], event[a].astype("f"))
    scores["burnrisk", "contact"] = expit(np.c_[v, c[te]] @ m)
    cond = np.c_[base[e], near[i[e], info["end"][e]], US[end[e]] / 4, THEM[end[e]] / 5]
    coef = logistic(cond, event[e].astype("f"))
    can = (PAT[:, info["owner"][te]].T == 0) & (SIZE > 0)
    domain = carrier[te, None, None] & can[:, :, None] & (np.arange(6) > 0)
    chance = expit(
        (base[te] @ coef[:-3])[:, None, None]
        + (coef[-3] * near[te] + coef[-2] * SIZE / 4)[:, :, None]
        + np.arange(6) * coef[-1] / 5
    )
    drop_distance = np.delete(cond, -3, axis=1)
    w = logistic(drop_distance, event[e].astype("f"))
    coarse = expit((base[te] @ w[:-2])[:, None, None] + w[-2] * SIZE[None, :, None] / 4 + np.arange(6) * w[-1] / 5)
    scores["burnrisk", "no_near"] = (coarse * domain * laws["access"].sum(1)).sum((1, 2))
    prob = chance * domain
    for k, p in laws.items():
        total = p.sum(1)
        scores["burnrisk", k] = (total * prob).sum((1, 2))
        if k == "access":
            scores["burnrisk", "flat"] = (total * domain).sum((1, 2)) * event[e].mean()
    for key in ("lostonly", "burn"):
        inputs = np.c_[lhs, q, VALUE[count], risk[tr] * 3]
        if key == "burn":
            inputs = np.c_[inputs, event[tr] * 3]
        w = logistic(inputs, y[tr])
        m = lhs.shape[1]
        init = (rhs @ w[:m])[:, None] + now[te, None] * w[m : m + 3]
        charges = VALUE[count_id] @ w[m + 3 : m + 9]
        shift = init[:, :, None, None] + charges + domain[:, None] * w[m + 9] * 3
        estimate = expit(shift)
        if key == "burn":
            estimate = estimate + prob[:, None] * (expit(shift + 3 * w[-1]) - estimate)
        change = other + 0.5 * (estimate * laws["access"]).sum((1, 2, 3))
        scores["win", key] = np.where(carrier[te], change, scores["win", "role"])
    return scores


def compare(t, s, name, scope, y, idx, bank, rows):
    table = t["frame"].iloc[idx]
    pairs = [("wrong", "access"), ("exchangeable", "access")]
    if name == "win":
        pairs.extend([(k, "access") for k in ("role", "baseline", "material", "nobackup", "rotate", "static")])
        pairs.extend([("role", "burn"), ("lostonly", "burn")])
    if name == "burnrisk":
        pairs.extend([(k, "access") for k in ("direct", "contact", "flat", "no_near")])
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
    for age in (16,):
        t = build(data, age)
        z = arrays(data, t, age)
        matrix, variants, team, heard, quiet, frozen = inputs(t, data, age)
        seq, info = prepare(t, age, data[-1], z[-2], matrix, variants["response"])
        ix = np.arange(len(t["r"]))
        np.testing.assert_array_equal(info["alive"][:, 0], z[4][:, 0] == 0)
        info["names"]["role"][0]

        options(t, data[0], info)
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

            for name, y in [
                ("win", z[-1]),
                ("burnrisk", info["lost"] & (THEM[z[-2]] > 0)),
                ("held", info["held"][ix, info["end"]]),
                ("replace", info["replace"][ix, info["end"]]),
            ]:
                bank = {k: v for (task, k), v in output.items() if task == name}
                valid = {
                    "burnrisk": info["mark"],
                    "win": ix >= 0,
                    "held": info["possible"],
                    "replace": info["multiple"],
                }[name]
                scores = {k: round(float(np.mean((v[valid] - y[valid]) ** 2)), 8) for k, v in bank.items()}
                print(age, s, name, scores, flush=True)
                if s == "strict" and name == "win":
                    assert abs(scores["baseline"] - 0.161837279) < 1e-6 and abs(scores["role"] - 0.161829611) < 1e-6
                if s == "strict" and name == "burnrisk":
                    for loss in (True, False):
                        possible = valid & info["carrier"] & (y == loss) & (info["lag"] >= 32)
                        h = np.argmax(np.where(possible, bank["access"], -np.inf))
                        print(
                            "example",
                            t["frame"].iloc[h]["map"],
                            t["frame"].iloc[h]["round"],
                            t["r"][h],
                            t["tick"][h],
                            t["v"][h],
                            info["who"][h],
                            info["lag"][h],
                            info["wait"][h],
                            bank["exchangeable"][h],
                            bank["access"][h],
                            y[h],
                            output["win", "role"][h],
                            output["win", "burn"][h],
                            z[-1][h],
                            flush=True,
                        )
                masks = dict(all=ix[valid])
                if s == "strict":
                    masks.update(
                        first=one[valid[one]],
                        carrier=ix[valid & info["carrier"]],
                        kit=ix[valid & info["possible"] & (t["side"] == 1)],
                    )
                if name == "burnrisk":
                    masks.pop("carrier", None)
                    masks.pop("kit", None)
                    masks.update(firstCarrier=first(t["r"], t["tick"], ix * 0, valid))
                    if s == "strict":
                        masks.update(own=ix[valid & (info["owner"] == 0)], elsewhere=ix[valid & (info["owner"] != 0)])
                    for key in ("access", "contact", "flat"):
                        call = first(t["r"], t["tick"], ix * 0, valid & (bank[key] >= 0.30))
                        hit = call[y[call]]
                        lead = info["lag"][hit]
                        print(
                            "calls",
                            s,
                            key,
                            len(call),
                            len(hit),
                            np.median(lead),
                            sum(lead >= 32),
                            sum(lead >= 64),
                            flush=True,
                        )
                        rows.append(
                            dict(
                                age=age,
                                split=s,
                                target=name,
                                scope="alert30",
                                model=key,
                                n=len(call),
                                series=t["frame"].iloc[call].series.nunique(),
                                rounds=len(masks["firstCarrier"]),
                                rate=y[call].mean(),
                                mean=bank[key][call].mean(),
                                hits=len(hit),
                                median_ticks=np.median(lead),
                                half_second=sum(lead >= 32),
                                second=sum(lead >= 64),
                            )
                        )
                for scope, idx in masks.items():
                    if len(idx):
                        compare(t, s, name, scope, y, idx, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "andalusitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
