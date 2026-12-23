"""Teammate gun reports and return damage in a fixed half-second window.

Development only. Same landmark and original pair survival requirement as
Crocoite arc. This excludes successful immediate kills of either member.
Use the victim's other living teammates at impact, regardless of their later
status. A teammate shot identifies the source but not the target. A return
hit requires a firearm injury to the original shooter. Neither establishes
a reaction or intent. Evaluate first hit on the shooter by a teammate,
death of the shooter or victim over two seconds, and injured side win.
The closed subset loses the shooter's line at the landmark. Fresh also
requires no hit from a different attacker through that tick. Models train
on all eligible episodes, and loss is averaged within each scoring round.
Aligned weights the shot counts by clear lines and angular proximity to
that shooter at impact and landmark, using both endpoint poses. The
rotation arm cycles reports among helpers, holding geometry fixed. A
singleton keeps its reports. Neither reconstructs aim at shot time.
Fixed-prediction intervals cluster by series. Positive gains favor second arm.
"""

import numpy as np
import pandas as pd
from crocoitearcview16 import forward, g, k, m, prepare, read


def returns(r, tick, i, j):
    z = read()

    def key(rr, tt, a, b):
        return (rr.astype(np.int64) * 100 + 10 * a + b) * 10**7 + tt

    code = key(z["r"], z["tick"], z["i"], z["j"])
    order = np.argsort(code)
    goal = key(r, tick, i, j)
    ids = order[np.searchsorted(code[order], goal)]
    np.testing.assert_array_equal(code[ids], goal)
    a = np.arange(len(r))
    slot = np.arange(10)
    impact = z["x"][ids, np.flatnonzero(z["off"] == 0)[0]]
    now = z["x"][ids, np.flatnonzero(z["off"] == 32)[0]]
    mates = (slot // 5 == j[:, None] // 5) & (slot != j[:, None]) & (impact[:, :, 5] > 0)
    assert mates.any(1).all()
    enemy = (slot // 5 == i[:, None] // 5) & (slot != i[:, None]) & (impact[:, :, 5] > 0)
    clock = k.events()
    stamp = key(r[:, None], tick[:, None], 0, slot)
    pair = key(r[:, None], tick[:, None], slot, i[:, None])

    def count(name, at, lo, hi):
        return np.searchsorted(clock[name], at + hi, "right") - np.searchsorted(clock[name], at + lo, "right")

    def window(lo):
        return count("shot", stamp, lo, lo + 32), count("pair", pair, lo, lo + 32)

    old, prev = window(-32)
    shot, hit = window(0)
    active = shot > 0
    new = active & (old == 0)
    prior = (old * mates).sum(1)
    vol = (shot * mates).sum(1)
    direct = (hit * mates).sum(1)
    nonprimary = (count("give", stamp, 0, 32) - hit) * mates
    assert (nonprimary >= 0).all()
    recent = count("shot", stamp, 16, 32)
    victim = np.c_[shot[a, j], hit[a, j], shot[a, i], count("give", stamp, 0, 32)[a, i]]
    base = np.c_[mates.sum(1), prior, (prev * mates).sum(1), victim]
    control = np.c_[(old * mates).sum(1), (prev * mates).sum(1)]
    with np.load(m.OUT / "refugeally-local.npz") as c:
        stamp0 = key(c["r"], c["tick"], c["i"], c["j"])
        seq = np.argsort(stamp0)
        loc = seq[np.searchsorted(stamp0[seq], goal)]
        np.testing.assert_array_equal(goal, stamp0[loc])
        clear = c["clear"][loc]
        angles = c["angle"][loc]

    def align(time, pose):
        contact = clear[a, time, :, i] & mates & (pose[:, :, 5] > 0) & (pose[:, :, 14] <= 0)
        return contact * np.exp(-angles[a, time, :, i] / 8)

    before, after = align(1, impact), align(2, now)
    idx = np.arange(10)
    shift = np.where(mates[:, None, :], (idx[None, None, :] - idx[None, :, None] - 1) % 10, 11).argmin(2)
    rotated = shot[a[:, None], shift]
    np.testing.assert_array_equal((rotated * mates).sum(1), vol)

    def weighted(n):
        return np.c_[(n * before).sum(1), (n * after).sum(1)]

    # Earlier comparison ends at impact with the same teammates.
    raw = np.c_[mates.sum(1), victim]
    arm = np.c_[vol, direct]
    extra = np.c_[vol, direct, (new * mates).sum(1), (recent * mates).sum(1)]
    x = dict(
        early=np.c_[raw, control],
        post=np.c_[raw, arm],
        base=base,
        shots=np.c_[base, vol],
        hit=np.c_[base, direct],
        reply=np.c_[base, arm],
        detail=np.c_[base, extra],
        wrong=np.c_[base, vol, nonprimary.sum(1)],
        other=np.c_[base, (shot * enemy).sum(1), (count("give", stamp, 0, 32) * enemy).sum(1)],
    )
    geo = np.c_[base, vol, before.max(1), after.max(1)]
    x.update(
        geo=geo,
        aligned=np.c_[geo, weighted(shot)],
        rotated=np.c_[geo, weighted(rotated)],
        stale=np.c_[geo, weighted(old)],
        recent=np.c_[geo, weighted(recent)],
    )
    lag = forward(clock, pair + 32, "pair")
    lag = np.where(mates, lag, 999)
    helper = lag.argmin(1)
    finish = lag.min(1)
    death = forward(clock, stamp + 32, "dead")
    assert (now[a, i, 5] > 0).all() and (now[a, j, 5] > 0).all()
    return x, vol, direct, finish, helper, death[a, i], death[a, j], (new * mates).sum(1)


def main():
    d, r, tick, models, y, link, other, _, _, i, j, _, fresh, _, _, _ = prepare()
    x, vol, direct, lag, helper, killed, died, new = returns(r, tick, i, j)
    np.testing.assert_array_equal(died <= 128, y[:, 2])
    keys = ["future_help", "shooter_death", "victim_death", "win"]
    target = np.c_[lag <= 128, killed <= 128, y[:, 2:]]
    closed = ~link
    subset = closed & fresh
    masks = dict(all=r >= 0, closed=closed, fresh=subset, open=link)
    rows = []
    for tag, v in dict(
        quiet=vol == 0, shots=(vol > 0) & (direct == 0), return_hit=direct > 0, new_fire=new > 0
    ).items():
        mask = v & subset
        ids, inv = np.unique(r[mask], return_inverse=True)
        out = np.zeros((len(ids), len(keys)))
        np.add.at(out, inv, target[mask])
        rates = (out / np.bincount(inv)[:, None]).mean(0)
        print(tag, mask.sum(), len(ids), rates)
        for key, rate in zip(keys, rates, strict=True):
            rows.append(
                dict(panel="observed", scope="fresh", design=tag, endpoint=key, n=len(ids), events=mask.sum(), one=rate)
            )
    comparisons = [
        ("plain", "base"),
        ("plain", "reply"),
        ("base", "reply"),
        ("base", "shots"),
        ("base", "hit"),
        ("shots", "reply"),
        ("reply", "detail"),
        ("wrong", "reply"),
        ("other", "reply"),
        ("early", "post"),
    ]
    comparisons.extend([("geo", "aligned"), ("rotated", "aligned"), ("stale", "aligned"), ("aligned", "recent")])
    x["plain"] = np.empty((len(r), 0))
    for split, cv in g.clocks(d, dict(r=np.array([], int)), r):
        preds = {}
        for name, added in x.items():
            values = np.c_[models["full"], added]
            p = np.zeros_like(target)
            for tr, te in zip(*cv, strict=True):
                base, st = m.transform(values, tr)
                coef = np.stack([m.logistic(base, t, penalty=60) for t in target[tr].T], 1)
                p[te] = m.expit(st(values[te]) @ coef)
            preds[name] = p
        for scope, mask in masks.items():
            ids, inv = np.unique(r[mask], return_inverse=True)
            loss = {}
            for name, p in preds.items():
                out = np.zeros((len(ids), len(keys)))
                np.add.at(out, inv, (target[mask] - p[mask]) ** 2)
                loss[name] = out / np.bincount(inv)[:, None]
            for left, right in comparisons:
                g.summarize(
                    rows,
                    d.iloc[ids].reset_index(drop=True),
                    "brier",
                    split,
                    scope,
                    left + "_vs_" + right,
                    keys,
                    loss[left],
                    loss[right],
                )
        for tag in ("plain", "base", "reply", "aligned"):
            for col, cut in [(0, 0.25), (0, 0.5), (2, 0.5), (2, 0.7), (3, 0.8)]:
                pred = preds[tag][:, col]
                cand = np.flatnonzero(subset & (pred >= cut))
                a = cand[np.lexsort((-pred[cand], tick[cand], r[cand]))]
                a = a[np.unique(r[a], return_index=True)[1]]
                if not len(a):
                    continue
                good = a[target[a, col] > 0]
                lead = lag if col == 0 else died
                rows.append(
                    dict(
                        panel="alert",
                        scope="fresh",
                        design=tag,
                        split=split,
                        endpoint=keys[col],
                        n=len(a),
                        eligible=len(np.unique(r[subset])),
                        cut=cut,
                        hits=len(good),
                        one=pred[a].mean(),
                        two=target[a, col].mean(),
                        median_s=np.median(lead[good]) / 64 if len(good) and col != 3 else np.nan,
                    )
                )
                if split == "strict" and tag in ("reply", "aligned") and col == 0 and cut == 0.25:
                    for status in (True, False):
                        group = a[(target[a, col] > 0) == status]
                        if len(group):
                            q = group[pred[group].argmax()]
                            meta = d.iloc[r[q]]
                            print(
                                tag,
                                meta.demo,
                                meta["round"],
                                tick[q] + 32,
                                g.slot(i[q]),
                                g.slot(j[q]),
                                vol[q],
                                direct[q],
                                pred[q],
                                lag[q],
                                g.slot(helper[q]) if status else None,
                                died[q],
                                y[q, 3],
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteaidreply.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
