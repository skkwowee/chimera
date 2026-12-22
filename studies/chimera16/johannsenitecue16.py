"""Johannsenite. Is it the rival facing the shooter who just fired?

Spectator development only. Petedunnite first missed firearm reports by
living players 1..16 ticks after their own opposing kill. Issue at end
of miss tick, retaining all overlaps, early endings and no further action.
Next 64 ticks or round end: any opposing kill by the shooter and any
death, scoring the joint distribution by summed Brier. Take is opposing
gun damage received, Early is Take in 16 ticks. Death includes the rare
both outcome. Characterize the risk after firing. These are associations,
not causal effects of actions. Angles ignore occlusion and smoke. Neither
aim nor demo events measure players' perception or intent.

Combat is Petedunnite including events strictly before the miss for
the shooter and one best-aligned rival. Keep its 4x training-only kill
indicator as Legacy. Use 24x for all other conditional death fits, a
weaker penalty on the association with death. Marginalize over the kill
forecast at scoring. Geometry adds incoming pressure from all currently
living opponents using 3D headings to positions offset down 16 units in
both directions, distance, pose HP and equipment. Near adds only maximum
incoming alignment times proximity to the same rival. Separate multiplies
independent maxima. Elevated changes that incoming target offset to +16,
as implied by negating the outgoing displacement. Pooled adds maximum
and total shot, gun damage dealt and received recency across those
opponents through this tick (12 tick exponential decay). Paired also
links these events to the same rival's incoming and outgoing alignment.
Pilot matches the previous exploratory variant without unpaired totals.
Fire pairs just the shot report, Wound only pairs damage. Rotate cycles
the new paired events across living opponents with totals intact. Lag
looks up the paired events 32 ticks earlier, leaving current totals and
angles intact. Both controls refit. Fixed versions swap just at scoring.
Before excludes miss tick from new paired events. For all comparisons
keep Combat and its one rival history fixed.

Direct predicts shooter-side round victory. Price integrates predicted
kill and death states against a common resources-only conditional win
model. No outcomes available to either method at test. Strict refits omit
the event, both teams and map. Teams allows same map, Maps omits map
only. First keeps earliest qualifying miss per round. Multi requires two
or more living rivals. Different means the highest incoming and outgoing
alignments identify different rivals. Gains favor second model. Series
intervals resample 10,000 times with forecasts fixed, unadjusted for model
search. Calibration and alarms show forecast then observed rates. Report
highest score at first threshold crossing per round. Median lead times in
seconds at 64 Hz for true alarms. Examples and cutoffs are exploratory.
"""

import numpy as np
import pandas as pd
import petedunnitecue16 as p
from hedenbergitecue16 import position
from petedunnitecue16 import development, e, g, k, m


def inputs(b):
    r, t, u = b["r"], b["t"], b["actor"]
    r0, t0, u0, x, age, *_ = e.readings()
    key = m.identity(r0, u0, t0)
    ids = m.identity(r, u, t)
    idx = np.searchsorted(key, ids)
    np.testing.assert_array_equal(key[idx], ids)
    x = x[idx]
    n = len(r)
    j = np.arange(n)
    clock = k.events()
    at = (100 * r[:, None] + np.arange(10)[None, :]) * 10**7 + t[:, None]

    def lag(name, shift=0):
        ids = clock[name]
        now = at - shift
        i = np.searchsorted(ids, now, side="right") - 1
        return np.where(i >= 0, now - ids[np.maximum(i, 0)], 999).clip(0, 999)

    live = (x[:, :, 5] > 0) & (lag("dead") > age[idx, None])
    enemy = live & (np.arange(10)[None, :] // 5 != u[:, None] // 5)
    assert live[j, u].all()
    np.testing.assert_array_equal(enemy.sum(1) == 0, b["none"])
    pos, view = position(x[:, None], 0)
    vec = pos[:, None] - pos[:, :, None]
    vec[:, :, :, 2] -= 16
    dist = np.linalg.norm(vec, axis=-1).clip(1)
    degree = np.rad2deg(np.arccos(((vec * view[:, :, None]).sum(3) / dist).clip(-1, 1)))
    facing = np.exp(-degree / 6)
    focus = facing[j, u]
    danger = facing[j, :, u]
    close = np.exp(-dist[j, u] / 700)

    def best(v):
        return (enemy * v).max(1)

    def many(v):
        return (enemy * v).sum(1)

    def history(shift):
        return np.stack([np.exp(-lag(name, shift) / 12) for name in ("shot", "take", "give")], axis=2)

    def pair(hist):
        burst, hurt, dealt = hist.transpose(2, 0, 1)
        fire = np.c_[best(danger * burst), best(focus * burst), best(danger * close * burst), many(danger * burst)]
        wound = np.c_[best(danger * hurt), best(danger * dealt), best(focus * hurt), best(focus * dealt)]
        return np.c_[fire, wound]

    # Within a clock, only shuffle live enemy slots. A singleton stays put.
    counts = enemy.sum(1)
    order = np.argsort(~enemy, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    before = order[j[:, None], (rank - 1) % counts[:, None].clip(1)]
    other = np.where(enemy, before, np.arange(10)[None, :])
    hist = history(0)
    swapped = hist[j[:, None], other]
    np.testing.assert_array_equal(np.sort(hist, axis=1), np.sort(swapped, axis=1))
    assert not ((other == np.arange(10)[None, :]) & enemy & (counts[:, None] >= 2)).any()
    raw = b["forms"]["combat"]
    upward = pos[j, u, None, :] - pos
    upward[:, :, 2] += 16
    span = np.linalg.norm(upward, axis=2).clip(1)
    high = np.exp(-np.rad2deg(np.arccos(((upward * view).sum(2) / span).clip(-1, 1))) / 6)
    geom = np.c_[
        raw,
        best(danger * close),
        best(danger * x[:, :, 5] / 100),
        best(danger * x[:, :, 7] / 4500),
        many(danger),
        many(focus * danger),
    ]
    pooled = np.c_[geom, (hist * enemy[:, :, None]).max(1), (hist * enemy[:, :, None]).sum(1)]
    link = pair(hist)
    threat = np.where(enemy, degree[j, :, u], np.inf).argmin(1)
    target = np.where(enemy, degree[j, u], np.inf).argmin(1)
    b.update(
        multi=counts >= 2,
        different=threat != target,
        threatening=threat,
        target=target,
        lag=lag("shot")[j, threat],
        angle=degree[j, threat, u],
        worse=lag("shot")[j, other[j, threat]],
    )
    return dict(
        resources=b["forms"]["resources"],
        threat=b["forms"]["threat"],
        combat=raw,
        near=np.c_[raw, best(danger * close)],
        separate=np.c_[raw, best(danger) * best(close)],
        elevated=np.c_[raw, best(high * np.exp(-span / 700))],
        geometry=geom,
        pilot=np.c_[geom, link],
        pooled=pooled,
        fire=np.c_[pooled, link[:, :4]],
        wound=np.c_[pooled, link[:, 4:]],
        paired=np.c_[pooled, link],
        rotate=np.c_[pooled, pair(swapped)],
        lag=np.c_[pooled, pair(history(32))],
        before=np.c_[pooled, pair(history(1))],
    )


def fit(b, features, cv, wide):
    y = b["y"]
    take, kill, death, win = y[:, 1:].T
    early = (b["events"][:, 1] <= 16) * 1.0
    flags = y[:, 2:4] * 4
    bank = {}

    def store(key, index, values):
        if key not in bank:
            bank[key] = np.full((len(y), values.shape[1]), np.nan)
        bank[key][index] = values

    for tr, te in zip(*cv, strict=True):
        base, st = m.transform(features["resources"], tr)
        coef = m.logistic(np.c_[base, flags[tr]], win[tr], penalty=120)
        score = st(features["resources"][te]) @ coef[:-2]
        prices = m.expit(score[:, None] + 4 * np.array([0.0, coef[-2], coef[-1], coef[-2:].sum()]))
        for name, raw in features.items():
            if not wide and name in ("fire", "wound", "before", "pilot", "geometry", "elevated", "separate"):
                continue
            x, std = m.transform(raw, tr)
            weights = np.column_stack([m.logistic(x, label[tr], penalty=120) for label in (kill, take, early, win)])
            for scale in (4, 24) if name == "combat" and wide else (24,):
                cond = m.logistic(np.c_[x, scale * kill[tr]], death[tr], penalty=120)
                variants = {"legacy" if scale == 4 else name: raw}
                if name == "paired" and wide:
                    variants.update(fixed_rotate=features["rotate"], fixed_lag=features["lag"])
                for tag, x2 in variants.items():
                    xx = std(x2[te])
                    pred = m.expit(xx @ weights)
                    d0 = xx @ cond[:-1]
                    probs = p.joint(pred[:, 0], m.expit(d0), m.expit(d0 + scale * cond[-1]))
                    price = (prices * probs).sum(1)
                    store(tag, te, np.c_[probs, pred[:, 1:], price])
    for v in bank.values():
        assert np.isfinite(v).all() and v.min() >= 0 and v.max() <= 1
        np.testing.assert_allclose(v[:, :4].sum(1), 1)
    return bank


def describe(b, query, label):
    if not len(query):
        return
    idx = query[0]
    row = b["frame"].iloc[idx]
    print(
        "replay",
        label,
        row.series,
        row.demo,
        row["round"],
        b["t"][idx],
        g.slot(b["actor"][idx]),
        "aligned",
        g.slot(b["target"][idx]),
        "threat",
        g.slot(b["threatening"][idx]),
        round(float(b["angle"][idx]), 2),
        "shot lag",
        b["lag"][idx],
        "rotated",
        b["worse"][idx],
        "give/take/kill/dead",
        b["events"][idx],
        "win",
        bool(b["y"][idx, 4]),
        flush=True,
    )


def report(rows, b, split, bank):
    y = b["y"]
    targets = np.c_[y[:, 2:4], y[:, 1], b["events"][:, 1] <= 16, b["classes"][:, 1], b["classes"][:, 3]]
    keys = ["kill", "death", "take", "early", "survive", "both"]
    loss = {}
    wins = {}
    for name, v in bank.items():
        preds = np.c_[v[:, 1] + v[:, 3], v[:, 2] + v[:, 3], v[:, 4:6], v[:, 1], v[:, 3]]
        loss[name] = np.c_[((v[:, :4] - b["classes"]) ** 2).sum(1), (preds - targets) ** 2]
        wins[name + "_direct"] = (v[:, 6:7] - y[:, 4:5]) ** 2
        wins[name + "_price"] = (v[:, 7:8] - y[:, 4:5]) ** 2
        if split != "strict":
            continue
        g.summarize(
            rows,
            b["frame"],
            "calibration",
            split,
            "all",
            name,
            keys + ["direct", "price"],
            np.c_[preds, v[:, 6:8]],
            np.c_[targets, y[:, 4], y[:, 4]],
        )
        if name not in ("combat", "pilot", "paired", "pooled", "rotate"):
            continue
        for label, j, threshold, col in (("death", 1, 0.30, 3), ("early", 3, 0.3, 1), ("survive", 4, 0.15, 2)):
            pr = preds[:, j]
            idx = e.first_crossing(b, pr, threshold)
            if not len(idx):
                continue
            hit = targets[idx, j] > 0.5
            rows.append(
                dict(
                    panel="alarm",
                    split=split,
                    scope="round",
                    design=name,
                    endpoint=label,
                    n=len(idx),
                    one=pr[idx].mean(),
                    two=hit.mean(),
                    threshold=threshold,
                    hits=hit.sum(),
                    rounds=len(np.unique(b["r"])),
                    median_s=np.median(b["events"][idx[hit], col]) / 64 if hit.any() else np.nan,
                )
            )
            if name == "paired":
                for flag, mask in (("hit", hit), ("false", ~hit)):
                    controls = bank["pooled"]
                    ref = controls[:, 2] + controls[:, 3] if j == 1 else controls[:, 5 if j == 3 else 1]
                    q = idx[mask & b["different"][idx]]
                    if not len(q):
                        continue
                    order = q[np.argsort((ref - pr)[q])]
                    describe(b, order, label + " " + flag)
                    k0 = order[0]
                    print("pooled vs paired", ref[k0], pr[k0], flush=True)
    ids = np.arange(len(y))
    scopes = dict(all=ids, first=e.first(b, ids))
    if split == "strict":
        scopes.update(
            multi=np.flatnonzero(b["multi"]),
            different=np.flatnonzero(b["different"]),
            same=np.flatnonzero(b["multi"] & ~b["different"]),
            late=np.flatnonzero(b["age"] > 8),
        )
    for scope, idx in scopes.items():
        main = scope in ("all", "first")
        arms = [
            ("combat", "paired"),
            ("pooled", "paired"),
            ("rotate", "paired"),
            ("lag", "paired"),
            ("pilot", "paired"),
            ("wound", "paired"),
            ("fire", "paired"),
            ("fixed_rotate", "paired"),
            ("fixed_lag", "paired"),
            ("before", "paired"),
        ]
        if main:
            arms += [
                ("legacy", "combat"),
                ("combat", "near"),
                ("separate", "near"),
                ("elevated", "near"),
                ("near", "geometry"),
                ("combat", "pilot"),
                ("combat", "geometry"),
                ("geometry", "pooled"),
                ("pooled", "fire"),
                ("pooled", "wound"),
            ]
        p.score(rows, b, split, scope, idx, arms, loss, ["joint"] + keys, "tactical")
        compare = [
            ("combat_price", "paired_price"),
            ("paired_direct", "paired_price"),
            ("resources_direct", "paired_price"),
            ("threat_direct", "paired_price"),
            ("pooled_price", "paired_price"),
            ("rotate_price", "paired_price"),
            ("lag_price", "paired_price"),
        ]
        if main:
            compare += [
                ("legacy_price", "paired_price"),
                ("combat_price", "near_price"),
                ("near_price", "paired_price"),
                ("near_direct", "near_price"),
                ("combat_direct", "paired_direct"),
                ("pilot_price", "paired_price"),
                ("pooled_direct", "paired_direct"),
                ("rotate_direct", "paired_direct"),
                ("lag_direct", "paired_direct"),
            ]
        p.score(rows, b, split, scope, idx, compare, wins, ["actor_side"], "win")
        if split == "strict":
            rows.append(
                dict(
                    panel="cohort",
                    split=split,
                    scope=scope,
                    design="observed",
                    endpoint="joint",
                    n=len(idx),
                    neither=(b["joint"][idx] == 0).sum(),
                    survive=(b["joint"][idx] == 1).sum(),
                    death_only=(b["joint"][idx] == 2).sum(),
                    both=(b["joint"][idx] == 3).sum(),
                    wins=y[idx, 4].sum(),
                )
            )


def main():
    d = development()[0]
    b = p.sample(d)
    features = inputs(b)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        bank = fit(b, features, cv, split == "strict")
        report(rows, b, split, bank)
        print("done", split, flush=True)
    pd.DataFrame(rows).to_csv(m.OUT / "johannsenitecue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
