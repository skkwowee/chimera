"""Does a soft-label student transfer across development sources?

Hold the casualty and access forecasts fixed. Change only the outer
training outcomes for the conditional value regression. Half is the
previous teacher. Changed mixes half the teacher only after a plant or
observed casualty in the training horizon. Stable is the complementary
control. No held future state chooses the student or its blend.
Blocked repeats half with both teams excluded even inside teacher folds.
Focused applies the same inner exclusion to changed. Sparse or single-class
inner fits fall back to observed training labels. Outer exclusions are
asserted on teams and events for every split, also on map for maps/strict.

Decompose the gain as twice the product of hard-model residual and
probability shift minus the squared shift. Contributions retain the
original equal series, round and within-round weights. Subsets overlap.
Plant, continuing and terminal strata are retrospective only. Balanced
means equal survivors and total live equipment gap <=5000. Shared teams
and pairs use only the respective labels common to both pools.

Series and event intervals resample fixed predictions. Team sensitivity
omits all held rows involving each team in turn. The distinct development
pools share team identities and are not independent confirmations.
For source_gap rows, gain is extra gain minus core gain. Overlap weights
fix each cell at the smaller source mass, then renormalize both arms.
Map_state cells cross map with elapsed time (<40, 40–69, 70+ seconds),
5v5 indicator and live T minus CT equipment bands split at ±5000.
Map_pair requires an exact common pairing on that map, whereas common_both
requires separate support for map and pair without their interaction.
Filled and available count inner training rows summed across outer fits.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import labels
from anchorteach16 import next_state, soft, teach
from breachgrid16 import grid
from breachvalue16 import changes, verdict
from commitjoint16 import data
from history16 import OUT, development, load_forecasts
from leanclock16 import weights
from passageflow16 import ACCESS
from passagegrid16 import read
from passagevalue16 import score
from replymix16 import load
from scipy.special import expit
from volleyfirst16 import folds


def blocked_teacher(a, names, teachers, z, y):
    from commitjoint16 import fitlog

    pairs, index = np.unique(names, axis=0, return_inverse=True)
    disjoint = ~(pairs[:, None, :, None] == pairs[None, :, None, :]).any((2, 3))
    out = y.copy()
    filled = 0
    for group in np.unique(index[a]):
        train = a & disjoint[group, index] & z["valid"]
        test = a & (index == group) & z["valid"]
        for k, t in enumerate(teachers):
            tr = train & (z["plant"] == k)
            te = test & (z["plant"] == k)
            if te.any() and tr.sum() >= 50 and np.unique(y[tr]).size == 2:
                model = fitlog(t[tr], y[tr], 0.1)
                out[te] = model.predict_proba(t[te])[:, 1]
                filled += te.sum()
    return out, filled


def features(d):
    t = read()
    r = t["r"]
    z = labels()
    g, _ = data()
    b = grid()
    for v in [z, g, b]:
        np.testing.assert_array_equal(v["r"], r)
    np.testing.assert_array_equal(g["live"], z["before"])
    impact = changes(g)
    x = t["base"]
    train = np.c_[x, impact[np.arange(len(r)), b["code"]], ACCESS[b["state"]], 3 * z["plant"]]
    changed = (z["plant"] | (z["alive"] != g["live"]).any(1)) & z["valid"]
    teachers = next_state(d, z, t)
    stable = z["valid"] & ~changed
    assert (z["cont"][stable]).all()
    return t, z, g, train, impact, teachers, changed, stable


def refit(d, n, info, split):
    t, z, g, train, impact, teachers, changed, stable = info
    x = t["base"]
    y = t["win"].astype(float)
    r = t["r"]
    frame = d.iloc[r]
    fold = pd.factorize(frame.series, sort=True)[0] % 3
    k = x.shape[1]
    j = k + impact.shape[2]
    use, groups = folds(d, r, n, split)
    ix = r[use]
    ref = load("anchorteach", split, ix)
    pred = {k: ref[k] for k in ["previous", "half", "state"]}
    for name in ["changed", "stable", "blocked", "focused"]:
        pred[name] = np.full(len(ix), np.nan)
    p = load("breachgrid", split, ix)["pressure"][:, :, None] * load("breachflow", split, ix)["table"]
    late = load("passageflow", split, ix)["table"]
    names = np.array(frame.pair.str.split("|", regex=False).tolist())
    event = frame.event.to_numpy()
    arena = frame["map"].to_numpy()
    filled = available = 0
    for it, (a, v) in enumerate(groups):
        assert not np.intersect1d(names[a], names[v]).size
        assert not np.intersect1d(event[a], event[v]).size
        if split in ("strict", "maps"):
            assert not np.intersect1d(arena[a], arena[v]).size
        loc = v[use]
        q = p[loc] * late[loc, :, :, 0]
        h = p[loc] * late[loc, :, :, 1]
        won = (p[loc] * late[loc, :, :, 3]).sum((1, 2))
        tr = a & (z["plant"] | z["cont"])
        target = teach(a, fold, teachers, z, y)
        safe, count = blocked_teacher(a, names, teachers, z, y)
        eligible = a & z["valid"]
        filled += count
        available += eligible.sum()
        forms = dict(
            changed=(changed, target), stable=(stable, target), blocked=(z["valid"], safe), focused=(changed, safe)
        )
        if it == 0:
            forms.update(previous=(np.zeros(len(y), bool), target), half=(z["valid"], target))
        for label, (mask, pseudo) in forms.items():
            goal = y[tr] + (pseudo[tr] - y[tr]) * mask[tr] * 0.5
            beta = soft(train[tr], goal)
            base = x[v] @ beta[:k] + beta[-1]
            value = base[:, None, None] + (impact[v] @ beta[k:j])[:, :, None] + ACCESS @ beta[j:-2]
            out = won + (q * expit(value) + h * expit(value + 3 * beta[-2])).sum((1, 2))
            if label in ("previous", "half"):
                np.testing.assert_allclose(pred[label][loc], out, atol=5e-5)
            else:
                pred[label][loc] = out
        if it % 25 == 0:
            print(split, it, flush=True)
    assert all(np.isfinite(u).all() for u in pred.values())
    return use, pred, filled, available


def balance(frame, r, n, g, y, pred):
    # Common support weights. Both sources contribute precisely the
    # smaller of their two original masses in each cell, normalized.
    # This is an outcome audit, never a gate applied to predictions.
    arms = [r < n, r >= n]
    wt = np.zeros(len(r))
    for use in arms:
        wt[use] = weights(frame.iloc[use])
    names = np.array(frame.pair.str.split("|", regex=False).tolist())
    count = g["live"].reshape(-1, 2, 5).sum(2)
    gear = (g["live"] * g["gear"]).reshape(-1, 2, 5).sum(2)
    phase = np.digitize(frame.seconds.to_numpy(), [40, 70])
    full = (count == 5).all(1)
    econ = np.digitize(gear[:, 0] - gear[:, 1], [-1, 1])
    arena = pd.factorize(frame["map"])[0]
    pair = pd.factorize(frame.pair)[0]
    cells = dict(raw=[r * 0], map=[arena], map_state=[arena, phase, full, econ], pair=[pair], map_pair=[arena, pair])
    rows = []
    for key, fields in cells.items():
        ids = pd.factorize(pd.MultiIndex.from_arrays(fields))[0]
        mass = [np.bincount(ids, weights=wt * use) for use in arms]
        ref = np.minimum(*mass)
        span = ref.sum()
        assert span > 0
        per_arm = [
            wgt * ref[ids] / m[ids].clip(min=1.0e-12) / span
            for wgt, m in zip([wt * arm for arm in arms], mass, strict=True)
        ]
        for w in per_arm:
            np.testing.assert_allclose(np.bincount(ids, weights=w), ref / span, atol=1.0e-10)
        for label in ["half", "changed", "blocked"]:
            eff = (pred["previous"] - y) ** 2 - (pred[label] - y) ** 2
            core, extra = [w @ eff for w in per_arm]
            # Omit each team from both arms at once, fixing support and fits.
            leave = []
            for name in np.unique(names):
                keep = (names != name).all(1)
                if all(w[keep].sum() > 1.0e-10 for w in per_arm):
                    a, b = [w[keep] @ eff[keep] / w[keep].sum() for w in per_arm]
                    leave.append(b - a)
            item = dict(
                task="source_gap",
                scope="extra_minus_core",
                split="strict",
                model=label,
                ref="previous",
                stratum=key,
                cells=(ref > 0).sum(),
                mass=span,
                core_gain=core,
                extra_gain=extra,
                gain=extra - core,
                team_min=min(leave, default=np.nan),
                team_max=max(leave, default=np.nan),
            )
            # Resample series/events separately in each pool. Intervals
            # omit cross-pool dependence from repeated team identities.
            for block in ("series", "event"):
                estimates = []
                for arm, w in enumerate(per_arm):
                    u = w > 0
                    codes = pd.factorize(frame[block].to_numpy()[u])[0]
                    size = codes.max() + 1
                    samples = np.random.default_rng(153 + arm).multinomial(size, np.full(size, 1 / size), size=5000)
                    estimates.append(
                        (samples @ np.bincount(codes, w[u] * eff[u])) / (samples @ np.bincount(codes, w[u]))
                    )
                    item[block + ("_extra" if arm else "_core")] = size
                item[block + "_low"], item[block + "_high"] = np.quantile(estimates[1] - estimates[0], [0.025, 0.975])
            rows.append(item)
    return rows


def effects(y, base, shift, w, mask):
    # Exact decomposition of the change in Brier. Retain original
    # series/round/time weights within each arm. Subsets can overlap.
    wt = w * mask
    mass = wt.sum()
    signal = 2 * (y - base) * shift
    cost = shift**2
    net = signal - cost
    return dict(
        n=mask.sum(),
        mass=mass,
        delta=wt @ shift / mass,
        absolute=wt @ abs(shift) / mass,
        residual=wt @ (y - base) / mass,
        linear=wt @ signal / mass,
        quadratic=wt @ cost / mass,
        gain=wt @ net / mass,
        contribution=wt @ net,
    )


def audit(frame, g, z, n, pred, y, r):
    names = np.array(frame.pair.str.split("|", regex=False).tolist())
    pools = [("core", r < n), ("extra", r >= n)]
    common = {}
    for key in ["map", "pair"]:
        arms = [set(frame[key].to_numpy()[m]) for _, m in pools]
        common[key] = frame[key].isin(arms[0] & arms[1]).to_numpy()
    shared = set(names[r < n].ravel()) & set(names[r >= n].ravel())
    teams = np.isin(names, list(shared)).all(1)
    count = g["live"].reshape(-1, 2, 5).sum(2)
    even = count[:, 0] == count[:, 1]
    gear = (g["live"] * g["gear"]).reshape(-1, 2, 5).sum(2)
    gap = gear[:, 0] - gear[:, 1]
    sec = frame.seconds.to_numpy()
    rows = []
    for scope, use in pools:
        w = np.zeros(len(r))
        w[use] = weights(frame.iloc[use])
        masks = dict(
            all=use,
            full=(count == 5).all(1),
            depleted=(count < 5).any(1),
            early=sec < 40,
            mid=(sec >= 40) & (sec < 70),
            late=sec >= 70,
            equal=even,
            balanced=even & (abs(gap) <= 1),
            T_gear=even & (gap > 1),
            CT_gear=even & (gap < -1),
            T_more=count[:, 0] > count[:, 1],
            CT_more=count[:, 0] < count[:, 1],
            common_maps=common["map"],
            common_teams=teams,
            common_pairs=common["pair"],
            common_both=common["map"] & common["pair"],
            plant=z["plant"],
            continuing=z["cont"],
            terminal=~(z["plant"] | z["cont"]),
        )
        for name in ["half", "changed", "blocked"]:
            if name not in pred:
                continue
            diff = pred[name] - pred["previous"]
            for tag, subset in masks.items():
                if (subset & use).any():
                    rows.append(
                        dict(
                            task="decompose",
                            scope=scope,
                            split="strict",
                            model=name,
                            ref="previous",
                            stratum=tag,
                            **effects(y, pred["previous"], diff, w, use & subset),
                        )
                    )
    return rows


def omit(frame, loss, w):
    # The same team can occur in many events or series. Remove every
    # held observation involving one team, leaving predictions fixed.
    names = np.array(frame.pair.str.split("|", regex=False).tolist())
    unique = np.unique(names)
    vals = []
    for name in unique:
        chosen = (names != name).all(1)
        if chosen.any():
            vals.append((w[chosen] @ loss[chosen]) / w[chosen].sum())
    return dict(team_n=len(unique), team_min=min(vals), team_max=max(vals))


def main():
    d = development()[0]
    dev = load_forecasts()[0]
    n = len(dev)
    info = features(d)
    t, z, g = info[:3]
    r = t["r"]
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, pred, filled, available = refit(d, n, info, split)
        ix = r[use]
        y = t["win"][use].astype(float)
        np.savez(OUT / f"tandemshift-{split}-local.npz", r=ix, **pred)
        pairs = [(name, "previous") for name in pred if name not in ["previous", "state"]] + [
            ("changed", "half"),
            ("changed", "stable"),
            ("blocked", "half"),
            ("focused", "changed"),
        ]
        pool = dict(all=np.ones(len(ix), bool))
        if split == "strict":
            pool.update(core=ix < n, extra=ix >= n)
            rows.extend(audit(d.iloc[ix], g, z, n, pred, y, r))
            rows.extend(balance(d.iloc[ix], r, n, g, y, pred))
        for scope, mask in pool.items():
            p = {k: v[mask] for k, v in pred.items()}
            frame = d.iloc[ix[mask]]
            w = weights(frame)
            for rec in score(frame, y[mask], p, pairs, split):
                change = (p[rec["ref"]] - y[mask]) ** 2 - (p[rec["model"]] - y[mask]) ** 2
                rows.append(dict(scope=scope, filled=filled, available=available, **rec, **omit(frame, change, w)))
        if split in ["maps", "teams"]:
            for rec in verdict(dev, split, ix, pred, pairs):
                rows.append(dict(task="benchmark", scope="core", **rec))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "tandemshift.csv", index=False, float_format="%.9f")
    print(
        table.query("task=='pre' and ref=='previous'")[
            ["scope", "split", "model", "brier", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
