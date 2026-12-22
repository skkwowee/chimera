"""Tourmalinite. Can friendly loadouts and routes explain round conversion?

Strict impact primary: Reach against Selenite Frequency and Inventory.
All retain the identical joint count distribution, inferred enemy
purchase and training-roster frequency blend. Refit the Class half
conditional on complete friendly resources plus simple inventory or
inventory and access. Leave the core recursion and pooled path price
untouched. Class already includes summed proximity to both sites. Add
the T carrier's approach, support and margin to deadline, and the CT
side's best two distinct defenders by worst site, relative to the best
single defender allowed to cover both. Use no actual plant location,
enemy pose, opponent weapon, or future casualty at prediction. Shared
proxy cues and telemetry from own team as in Onyx. This is a pooled
team perspective, not proof one person observed each detail.

Friendly equipment comes from impact and quarter-second inventory
snapshots validated by Willowfin and Ulmus. At +32 the last inventory
is +16 and geometry is current. No inference of missing C4 position.
Approximate reach by route to static radar footprints at 220 units/s
and 3.2s plant time. Project another half second of bounded progress.
Clock uses only status and phase terms. Rotate keeps inventory totals
but cycles route assignments. Other tests the farther carrier site
and forces CTs to double one site. Still and Reverse disable or reverse
extrapolation. Inventory terms unaffected. Added coefficients are
shrunk with half standardization. Recursion controls add the same
evidence also to all path-price heads. Assume no change in resources
along a hypothetical path beyond decreasing numbers.

Held development only. Strict excludes both clubs, map and event.
Teams allows shared maps. Maps can overlap series. Map_series excludes
series overlap. Refit independently at overlapping ages, eligibility
requires no death from injury to decision. First per side and round.
Fresh_round retrospectively excludes rounds with +32 observations.
Series intervals condition on fitted predictions and do not correct
for prior development iterations. Positive gain favors model.
"""

import numpy as np
import pandas as pd
from grovegrid16 import routes
from ilmenitevalue16 import OUT, THEM, US, VALUE, build, dataset, first, intervals, logistic
from ilmenitevalue16 import scale as standard
from kyanitevalue16 import basis
from onyxvalue16 import arrays, episode
from peridotvalue16 import paths, recurse
from scipy.special import expit


def access(t, d, age):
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
    xyz = np.zeros((len(i), 2, 5, 3), "f")
    xyz[:, :, 0] = t["injured"][:, [-3, -1], :3]
    xyz[g, :, rank] = t["track"][:, [-3, -1], :3]
    past, now = routes(d, t["r"], xyz).transpose(1, 0, 2, 3)
    velocity = (past - now).clip(-110, 110)
    on = t["injured"][:, -1, 13] > 0
    held = carrier.any(1)
    attack = (t["side"] == 0) & ~on
    marked = attack & held
    defend = (t["side"] == 1) & ~on
    left = 115 - t["clock"] - age / 64
    urgent = np.exp(-np.maximum(0, left) / 18)
    status = np.c_[attack & ~held, attack & drawn.any(1), attack & (zone & carrier).any(1), defend & kit.any(1)]
    phase = np.c_[status, urgent[:, None] * status, urgent * attack, urgent * defend]
    cases = {"inventory": status, "clock": phase}

    def scenario(direction, wrong=False, other=False):
        gap = np.maximum(now - direction * velocity, 0)
        ids = (np.arange(5) + int(wrong)) % n[:, None]
        gap = gap[i[:, None], ids]
        prox = np.exp(-gap / 720) * live[:, :, None]
        owner = carrier.argmax(1)
        site = gap[i, owner].argmin(1) ^ int(other)
        dist = gap[i, owner, site]
        margin = expit((3.2 + dist / 220 - left) / 2)
        near = prox[i, :, site]
        focus = near[i, owner]
        cover = near.copy()
        cover[i, owner] = 0
        # Require physically distinct defenders on separate routes.
        a = prox[:, :, 0, None]
        b = prox[:, None, :, 1]
        if other:
            b = a.transpose(0, 2, 1)
        pair = np.where(np.eye(5, dtype=bool), 0, np.minimum(a, b)).max((1, 2))
        kitreach = (prox * kit[:, :, None]).max(1).min(1)
        single = prox.min(2).max(1)
        attack_block = np.c_[focus, margin, cover.max(1), urgent * focus] * marked[:, None]
        defense_block = np.c_[pair, single, kitreach, urgent * pair] * defend[:, None]
        return np.c_[phase, attack_block, defense_block]

    cases.update(
        reach=scenario(1),
        rotate=scenario(1, True),
        other=scenario(1, False, True),
        still=scenario(0),
        reverse=scenario(-1),
    )
    print(
        "coverage",
        age,
        len(i),
        marked.sum(),
        (attack & ~held).sum(),
        defend.sum(),
        (defend & kit.any(1)).sum(),
        flush=True,
    )
    return cases


def project(z, tr, te, seq, extra):
    x, public, moves, buy, fate, initial, code, end, y = z
    lhs, rhs, _, _, full = basis(x, public, moves, buy, fate, initial, code, tr, te)
    count = end[tr]
    size = 2 * np.sqrt(np.minimum(US, THEM)).astype("f")
    now = size[initial]
    q = buy[tr] * now[tr, None]

    def mean(value):
        return (value * full).sum((1, 2))

    def conversion(train, test):
        w = logistic(np.c_[train, q, VALUE[count]], y[tr])
        b = (test @ w[:-9])[:, None, None] + w[None, -9:-6, None] * now[te, None, None]
        return expit(b + VALUE @ w[-6:])

    price = conversion(lhs, rhs)
    scores = {"class": mean(price)}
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
        return mean(pool) * (1 - freq) + mean(roll) * freq, mean(roll)

    basic, roll = path_price(lhs[:, core], rhs[:, core])
    scores["core_mix"] = 0.5 * (scores["class"] + roll)
    scores["frequency"] = 0.5 * (scores["class"] + basic)
    for name, a in extra.items():
        norm = standard(a, tr)
        l, r = norm(a[tr])[:, 1:] * 0.5, norm(a[te])[:, 1:] * 0.5
        direct = mean(conversion(np.c_[lhs, l], np.c_[rhs, r]))
        scores[name] = 0.5 * (direct + basic)
        if name in ("inventory", "reach", "rotate"):
            updated, _ = path_price(np.c_[lhs[:, core], l], np.c_[rhs[:, core], r])
            scores[name + "_both"] = 0.5 * (direct + updated)
            scores[name + "_path"] = 0.5 * (scores["class"] + updated)
    return scores


def score(age, s, t, scope, idx, bank, rows):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = t["win"][idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()

    pairs = [
        ("frequency", "reach"),
        ("inventory", "reach"),
        ("frequency", "inventory"),
        ("frequency", "reach_both"),
        ("inventory_both", "reach_both"),
        ("rotate", "reach"),
    ]
    if scope == "all" or (s == "strict" and scope in ("first", "attack", "defend")):
        pairs.extend([(k, "reach") for k in ("core_mix", "clock", "other", "still", "reverse")])
        pairs.extend(
            [
                ("reach", "reach_both"),
                ("rotate_both", "reach_both"),
                ("frequency", "inventory_both"),
                ("inventory_path", "reach_path"),
                ("frequency", "reach_path"),
            ]
        )
    losses = {}
    for key, q in bank.items():
        p = q[idx]
        target = y
        b = (p - target) ** 2
        log = -np.log(np.where(target, p, 1 - p).clip(1e-8))
        ece = abs(np.bincount(np.minimum(9, (10 * p).astype(int)), w * (target - p))).sum()
        losses[key] = b, log, ece

    def diff(k):
        return np.column_stack([losses[a][k] - losses[b][k] for a, b in pairs])

    ci = intervals(table, w, diff(0))
    for j, (a, b) in enumerate(pairs):
        rows.append(
            dict(
                age=age,
                split=s,
                scope=scope,
                ref=a,
                model=b,
                n=len(y),
                series=table.series.nunique(),
                rounds=len(np.unique(t["r"][idx])),
                base=w @ losses[a][0],
                brier=w @ losses[b][0],
                gain=w @ diff(0)[:, j],
                low=ci["series_low"][j],
                high=ci["series_high"][j],
                up=ci["series_up"][j],
                omit=ci["series_omit_min"][j],
                logloss=w @ losses[b][1],
                log_gain=w @ diff(1)[:, j],
                ece=losses[b][2],
                ref_ece=losses[a][2],
                rate=w @ y,
                mean=w @ bank[b][idx],
            )
        )


def main():
    data = dataset()
    grid = {age: build(data, age) for age in (0, 16, 32)}
    rows = []
    for age, t in grid.items():
        z = arrays(data, t, age)
        seq = paths(t, z[-2], data[-1])
        series = t["frame"].series.to_numpy()
        ids = series[np.unique(t["group"], return_index=True)[1]]
        t["folds"]["map_series"] = [(a & ~np.isin(ids, ids[b]), b) for a, b in t["folds"]["maps"]]
        n, m = z[0][:, :2].T
        idx = np.arange(len(n))
        one = first(t["r"] * 2 + t["side"], t["tick"], idx * 0, n > 0)
        masks = dict(
            all=idx,
            first=one,
            equal_round=idx,
            thin=idx[np.minimum(n, m) <= 2],
            full=idx[(n == 5) & (m == 5)],
            equal=idx[n == m],
            ahead=idx[n > m],
            behind=idx[n < m],
            solo=idx[m == 1],
        )
        masks["three"] = idx[np.minimum(n, m) == 3]
        extra = access(t, data[0], age)
        masks.update(attack=idx[t["side"] == 0], defend=idx[t["side"] == 1], late=idx[t["clock"] > 70])
        if age < 32:
            masks.update(new=idx[~episode(t).isin(episode(grid[32]))], fresh_round=idx[~np.isin(t["r"], grid[32]["r"])])
        for s, folds in t["folds"].items():
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                preds = project(z, tr, te, seq, extra)
                for key, val in preds.items():
                    output.setdefault(key, np.zeros(len(te)))[te] = val
            assert (cover == 1).all()
            losses = {k: round(float(np.mean((v - z[-1]) ** 2)), 8) for k, v in output.items()}
            print(age, s, losses, flush=True)
            if s == "strict":
                assert abs(losses["class"] - {0: 0.16558770, 16: 0.16312957, 32: 0.16570694}[age]) < 1e-6
                assert abs(losses["core_mix"] - {0: 0.16475621, 16: 0.16261416, 32: 0.16476869}[age]) < 1e-6
                assert abs(losses["frequency"] - {0: 0.164565448, 16: 0.162342722, 32: 0.164302715}[age]) < 1e-6
            for scope, ix in masks.items():
                if (s == "strict" and scope not in ("new", "solo", "ahead", "equal", "behind")) or scope == "all":
                    score(age, s, t, scope, ix, output, rows)
    pd.DataFrame(rows).to_csv(OUT / "tourmalinitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
