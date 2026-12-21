"""C4 clock warnings in spectator replays, development only.

Predict collector XY from movement at release as in leanbomb16. Training
excludes test event, teams and map. Never condition the route on recovery.
Recompute both legs via the directed graph, keeping release height. This
proxy may lie in a wall or on the wrong floor. A reversed projection is a
placebo. The agreement rule requires both projected and original warnings.
A location stress test perturbs the marker by 100 units along either axis.
A separate direction test adds one-way descents seen in earlier rounds.
A sensitivity check limits the carrier route to twice straight distance.
Neither the 220 pace nor the 3.2 second allowance is a physical bound.

One first warning per round. Matched controls choose exactly as many cases
at each clock in each pool, without replacement across clocks. They are
benchmarks, not thresholds for live use. The holder-stratified comparison
also matches inventory availability. Outcomes are consulted only after
selecting alerts. A plant contradicts the timing warning, a T win contradicts
a CT call. No plant and a CT win at 115s is a clock-end proxy. Series
bootstrap intervals condition on selected alerts and fixed forecasts.
Gain compares the stated reference against that row at matched coverage.
Uniform rows summarize 1,000 uniform reassignments, not confidence intervals.
Carrier rows count outside-zone clocks. Excess180 means a route exceeded
250 times seconds to next observed entry plus a 180-unit tolerance, conditional
on the same carrier entering within five seconds at half-second resolution.
For zero-event rows the cluster bootstrap is degenerate. A separate
one-sided 95% upper bound assumes independent rounds and is illustrative.
All alternatives are exploratory. The legacy exceptions informed design.
Requires leanbomb16's local freeze-time supplement.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from exactbridge16 import partners
from gapfresh16 import rotate
from gapradar16 import sites
from gapsitegrid16 import routes
from history16 import OUT, development, load_forecasts
from leanbomb16 import center
from leanwarn16 import first
from pairpaths16 import graph
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def projection(d, n, r, groups):
    """Only training drops supply label fields to leanbomb's XY estimator."""
    tab = pd.read_pickle(OUT / "groundclock-local.pkl")
    with np.load(OUT / "leanbomb-freeze-local.npz") as z:
        before = pd.DataFrame({k: z[k] for k in ("row", "age", "death", "x", "y", "z", "yaw")})
        assert z["before"].all()
        extra = np.c_[z["wait"], z["px"], z["py"]]
    assert len(tab) == 5001 and len(before) == 198
    raw = pd.concat([tab, before], ignore_index=True)
    raw["mx"] = raw["my"] = 0.0
    label = np.full((len(raw), 3), np.nan)
    label[len(tab) :] = extra
    for file, death in (("recovergrid", True), ("tossgrid", False)):
        with np.load(OUT / f"{file}-local.npz") as z:
            np.testing.assert_array_equal(z["lags"], [64, 32, 1, 0])
            lookup = {(groups[j], round(t * 64)): k for k, (j, t) in enumerate(zip(z["r"], z["clock"], strict=True))}
            use = tab.death.eq(death).to_numpy().nonzero()[0]
            rows = tab.row.to_numpy()[use]
            ticks = np.rint(64 * (d.seconds.to_numpy()[rows] - tab.age.to_numpy()[use]))
            ix = np.array([lookup[key] for key in zip(groups[rows], ticks, strict=True)])
            x = z["x"][ix, :, z["who"][ix]]
            raw.loc[use, "yaw"] = x[:, -2, 3]
            raw.loc[use, ["mx", "my"]] = x[:, -2, :2] - x[:, 1, :2]
            label[use] = np.c_[z["wait"][ix], z["pickup_xyz"][ix, :2]]
    order = raw.row.argsort().to_numpy()
    inputs = raw.iloc[order].reset_index(drop=True)
    np.testing.assert_array_equal(inputs.row, r)
    xyz = inputs[["x", "y", "z"]].to_numpy(float)
    ids = pd.factorize(pd.MultiIndex.from_arrays([groups[r], np.rint(64 * (d.seconds.to_numpy()[r] - inputs.age))]))[0]
    series = d.series.to_numpy()[r]
    out = np.full((len(r), 2), np.nan)
    for a, b in partners(d, r, n, "both", True):
        assert not np.isfinite(out[b]).any()
        train = inputs.assign(wait=-1.0, px=np.nan, py=np.nan)
        train.loc[a, ["wait", "px", "py"]] = label[order[a]]
        assert (train.wait[b] < 0).all() and train.loc[b, ["px", "py"]].isna().all().all()
        out[b] = center(train, xyz, ids, series)(a, b)[b]
    assert np.isfinite(out).all()
    delta = np.c_[out, np.zeros(len(out))]
    places = [xyz, xyz + delta, xyz - delta]
    for shift in np.array([[100.0, 0, 0], [0, 100.0, 0]]):
        places.extend([xyz + delta + shift, xyz + delta - shift])
    return np.stack(places, axis=1), before.row.to_numpy()


def paths(d, h, r, p, live):
    """Evaluate release, predicted, reversed and perturbed positions."""
    home = Path.home() / ".awpy"
    info = json.loads((home / "maps/map-data.json").read_text())
    results = np.empty((*p.shape[:2], 4))
    for name, ix in d.iloc[r].groupby("map").indices.items():
        tree, adj = graph(home / "navs" / f"de_{name}.json")
        xyz = h[r[ix], -1, :5, :3]
        markers = p[ix]
        err, goal = tree.query(markers)
        off, node = tree.query(xyz)
        unique = np.unique(goal)
        cost = dijkstra(adj.T, indices=unique)
        leg = cost[np.searchsorted(unique, goal)[..., None], node[:, None, :]]
        valid = (err[..., None] < 180) & (off[:, None, :] < 180) & np.isfinite(leg)
        line = np.linalg.norm(markers[:, :, None] - xyz[:, None], axis=-1)
        route = np.where(valid, np.maximum(leg, line), line)
        keep = live[r[ix], None, :5]
        reach = np.where(keep, route, np.inf).min(-1)
        direct = np.where(keep, line, np.inf).min(-1)
        pair = np.stack(
            [routes(tree, adj, root, markers)[0] for root in sites(name, tree.data, info["de_" + name])], axis=2
        ).min(2)
        results[ix] = np.stack([reach + pair[:, :, 0], direct + pair[:, :, 1], pair[:, :, 0], err], axis=2)
    assert np.isfinite(results).all()
    return results


def descents(d, h, c, base, line):
    """Test one-way shortcuts witnessed strictly earlier in this demo.

    Only positions and survival enter the historical map update. For each
    completed round, retain one-second movements ending >=140 units below
    their start with surviving player and supported navigation at both
    sampled positions. The reverse-link control uses the identical samples.
    Apply only to known carriers. This is not a walkability guarantee.
    """
    home = Path.home() / ".awpy"
    info = json.loads((home / "maps/map-data.json").read_text())
    out = np.stack([base, base], axis=1)
    carried = (h[:, -1, :, :3] * c[:, :, None]).sum(1)
    rd = d["round"].to_numpy()
    for name, ix in d.groupby("map").indices.items():
        tree, adj = graph(home / "navs" / f"de_{name}.json")
        roots = np.concatenate(list(sites(name, tree.data, info["de_" + name])))
        err, nodes = tree.query(carried[ix])
        past = h[ix, :, :, :3]
        cand = (past[:, :-2, :, 2] - past[:, 2:, :, 2] >= 140) & (h[ix, 2:, :, 5] > 0) & (h[ix, :-2, :, 5] > 0)
        j, k, l = np.nonzero(cand)
        observed = np.stack([past[j, k, l], past[j, k + 2, l]], axis=1)
        off, ends = tree.query(observed)
        starts, goals = ends.T
        shift = tree.data[starts] - tree.data[goals]
        ok = (
            (off.max(1) < 90)
            & (shift[:, 2] > 120)
            & (np.linalg.norm(observed[:, 1, :2] - observed[:, 0, :2], axis=1) <= 300)
        )
        cost = np.maximum(np.linalg.norm(shift, axis=1), 250.0)
        # Replay each demo in order, updating after all predictions of
        # a round. Never use another round's pickup, plant, or winner.
        links = {}
        for t in np.flatnonzero(ok):
            links.setdefault(j[t], []).append((starts[t], goals[t], cost[t]))
        for ids in d.iloc[ix].groupby(["series", "demo"]).indices.values():
            seen = {}
            dirty = False
            for turn in np.unique(rd[ix[ids]]):
                block = ids[rd[ix[ids]] == turn]
                use = block[c[ix[block]].any(1) & (err[block] < 180)]
                if seen and len(use):
                    if dirty:
                        bank = []
                        for reverse in (False, True):
                            pairs = [(b, a, v) if reverse else (a, b, v) for (a, b), v in seen.items()]
                            a, b, v = zip(*pairs, strict=True)
                            add = csr_matrix((v, (a, b)), shape=adj.shape)
                            # Preserve original links where already present.
                            keep = adj.sign().multiply(add)
                            bank.append(dijkstra((adj + add - keep).T, indices=roots, min_only=True))
                        distances = np.column_stack(bank)
                        dirty = False
                    u = ix[use]
                    out[u] = np.minimum(out[u], np.maximum(line[u, None], distances[nodes[use]]))
                for i in block:
                    for a, b, v in links.get(i, []):
                        if (a, b) not in seen:
                            seen[a, b] = v
                            dirty = True
    np.testing.assert_array_equal(out[~c.any(1)], np.repeat(base[~c.any(1), None], 2, axis=1))
    return out.T


def matched(reference, score, group, sec, pool, pre, status):
    # Allocate from early observations to late ones, keeping one per round.
    taken = np.zeros(group.max() + 1, bool)
    chosen = []
    blocks = np.c_[sec, pool, status]
    keys, counts = np.unique(blocks[reference], axis=0, return_counts=True)
    for key, k in zip(keys, counts, strict=True):
        ix = np.flatnonzero(pre & ~taken[group] & (blocks == key).all(1))
        assert len(ix) >= k
        call = ix[np.argsort(-score[ix], kind="stable")[:k]]
        assert len(np.unique(group[call])) == k
        taken[group[call]] = True
        chosen.extend(call)
    selected = np.asarray(chosen)
    assert len(np.unique(group[selected])) == len(reference)
    np.testing.assert_array_equal(np.unique(blocks[selected], axis=0, return_counts=True)[1], counts)
    return selected


def boot(n):
    return np.random.default_rng(16).multinomial(n, np.full(n, 1 / n), size=5000)


def null_draws(ref, group, sec, pool, pre, status, draws=1000):
    """Uniform draws at exactly the reference clocks without reusing a round."""
    rng = np.random.default_rng(16)
    taken = np.zeros((draws, group.max() + 1), bool)
    ids = np.arange(draws)[:, None]
    blocks = np.c_[sec, pool, status]
    keys, counts = np.unique(blocks[ref], axis=0, return_counts=True)
    selected = []
    for key, k in zip(keys, counts, strict=True):
        ix = np.flatnonzero(pre & (blocks == key).all(1))
        bad = taken[:, group[ix]]
        assert ((~bad).sum(1) >= k).all()
        order = np.where(bad, np.inf, rng.random(bad.shape))
        calls = ix[np.argpartition(order, k - 1, axis=1)[:, :k]]
        taken[ids, group[calls]] = True
        selected.append(calls)
    assert (taken.sum(1) == len(ref)).all()
    return np.column_stack(selected)


def arrivals(c, group, sec):
    """Post hoc zone check. Require stable holder at successive half-seconds."""
    inventory = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    zones = np.load(OUT / "zones-local.npy", mmap_mode="r")
    nextrow = {(g, s): i for i, (g, s) in enumerate(zip(group, sec, strict=True))}
    follow = np.array([nextrow.get((g, s + 5), -1) for g, s in zip(group, sec, strict=True)])
    use = follow >= 0
    ids = follow[use]
    np.testing.assert_array_equal(c[use], inventory[ids, -11, :, 0] > 0)
    same = ((inventory[ids, -10:, :, 0] > 0) & c[use, None, :]).any(2)
    seen = (zones[ids, -10:, :].astype(bool) & c[use, None, :]).any(2)
    observed = np.logical_and.accumulate(same, axis=1) & seen
    arrival = np.full(len(sec), np.inf)
    arrival[use] = np.where(observed, np.arange(1, 11) / 2, np.inf).min(1)
    return use, arrival


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    pool = np.arange(len(d)) >= n
    nuke = d["map"].eq("nuke").to_numpy()
    with np.load(OUT / "pressgrid-local.npz") as z:
        c, live, dist = z["carrier"], z["live"], z["dist"][:, :, -1].astype(float)
    held = c.any(1)
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    np.testing.assert_array_equal(c.sum(1), held)
    assert not (c & ~live).any() and not c[:, 5:].any()
    pre = ~h[:, -1, :, 13].any(1)
    left = 115 - sec
    r = np.flatnonzero(pre & ~held)
    pts, freeze = projection(d, n, r, group)
    paths3 = paths(d, h, r, pts, live)
    original, direct = (c[:, None, :, None] * dist).sum(2).min(1).T.copy()
    projected = original.copy()
    reversed_xy = original.copy()
    skip = original.copy()
    original[r], projected[r], reversed_xy[r] = paths3[:, :3, 0].T
    stress = projected.copy()
    stress[r] = paths3[:, [0, 1, 3, 4, 5, 6], 0].min(1)
    offgrid = np.zeros(len(d), bool)
    offgrid[r] = paths3[:, 1, 3] >= 180
    direct[r] = paths3[:, 1, 1]
    skip[r] = paths3[:, 1, 2]
    alt = c[np.arange(len(d))[:, None], rotate(live)] & live
    np.testing.assert_array_equal(alt.sum(1), held)
    wrong = np.where(held, (dist[:, :, :, 0] * alt[:, None]).sum(2).min(1), projected)
    with np.load(OUT / "leanclock-local.npz") as z:
        known = z["known"]
        np.testing.assert_array_equal(np.flatnonzero(pre & ~known), freeze)
        np.testing.assert_allclose(original[known], z["travel"].min(1)[known], atol=0.002)
    with np.load(OUT / "leanfield-local.npz") as z:
        np.testing.assert_array_equal(z["r"], np.flatnonzero(pre))
        ct = np.zeros(len(d))
        base = np.zeros_like(ct)
        ct[pre] = 1 - z["choice"]
        base[pre] = 1 - z["base"]
    # Probe route sensitivity to an alternate detour allowance. Do not use
    # destination or elapsed round duration to decide whether it applies.
    both = np.minimum(projected, original)
    capped = np.where(held, np.minimum(both, 2 * direct), both)
    fall, reverse_fall = descents(d, h, c, projected, direct)
    fall_origin = np.where(held, fall, original)
    assert (fall >= direct - 0.01).all() and (fall <= projected).all()
    # Blind control retains all currently live players but omits the ground
    # marker entirely, using the closest living T's route to either site.
    closest = np.where(live[:, :5], dist[:, :, :5, 0].min(1), np.inf).min(1)
    blind = np.where(held, projected, closest)
    fall_blind = np.where(held, fall, closest)
    zone = (np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -1].astype(bool) & c).any(1)

    def late(length, speed=220):
        return left < 3.2 + length / speed

    rules = dict(
        legacy=known & late(original),
        origin=late(original),
        projected=late(projected),
        stress=late(stress),
        reverse=late(reversed_xy),
        blind=late(blind),
        descent=late(fall),
        ascent=late(reverse_fall),
        descent_fast=late(fall, 250),
        descent_origin_fast=late(fall_origin, 250),
        descent_blind_fast=late(fall_blind, 250),
        skip=late(skip),
        direct=late(direct),
        wrong=late(wrong),
        agreement=late(both),
        cap=late(capped),
        fast=late(projected, 250),
        cautious=late(capped, 250),
        held=held & late(projected),
        ground=~held & late(projected),
        ground_origin=~held & late(original),
        hidden=~held & (left <= 15),
    )
    calls = {k: first(pre & v, group, sec) for k, v in rules.items()}
    reference = calls["projected"]
    np.testing.assert_array_equal(
        np.sort(reference), np.sort(matched(reference, projected, group, sec, pool, pre, held))
    )
    random = np.random.default_rng(16).random(len(d))
    controls = dict(
        time=random,
        inventory=random,
        origin=original,
        blind=blind,
        descent=fall,
        stress=stress,
        reverse=reversed_xy,
        wrong=wrong,
        skip=skip,
        direct=direct,
        cap=capped,
        base=base,
        choice=ct,
    )
    matches = {}
    for source, prefix, scores in [
        ("projected", "matched_", controls),
        (
            "descent_fast",
            "fast_matched_",
            dict(projected=projected, origin=fall_origin, blind=fall_blind, choice=ct, direct=direct, base=base),
        ),
    ]:
        for name, score in scores.items():
            status = np.zeros(len(d), bool) if name == "time" else held
            calls[prefix + name] = matched(calls[source], score, group, sec, pool, pre, status)
            matches[prefix + name] = source
    np.testing.assert_array_equal(
        np.sort(calls["descent_fast"]), np.sort(matched(calls["descent_fast"], fall, group, sec, pool, pre, held))
    )
    null = {
        name: null_draws(reference, group, sec, pool, pre, v)
        for name, v in [("time", np.zeros_like(held)), ("inventory", held)]
    }
    print("Frozen", len(reference), "prefreeze alarms", late(projected)[freeze].sum(), flush=True)
    # The rest only scores frozen decisions.
    with np.load(OUT / "leanwarn-local.npz") as z:
        np.testing.assert_array_equal(z["r"], calls["legacy"])
    delay = np.load(OUT / "plantregion-local.npz")["delay"]
    plant = np.isfinite(delay)
    t = d.win.to_numpy(bool)
    duration = round_limits(d) / 64
    clock = pre & ~plant & ~t & (duration == left)
    linked, arrival = arrivals(c, group, sec)
    rows = []

    series = pd.factorize(d.series)[0]
    for split, mask in dict(all=pre, core=pre & ~pool, extra=pre & pool, nuke=pre & nuke, other=pre & ~nuke).items():
        active = np.unique(series[mask])
        sam = boot(len(active))

        def interval(u, value, active=active, series=series, sam=sam):
            k = np.searchsorted(active, series[u])
            totals = sam @ np.bincount(k, minlength=len(active))
            counts = sam @ np.bincount(k, value, minlength=len(active))
            return counts[totals > 0] / totals[totals > 0], totals > 0

        rounds = len(np.unique(group[mask]))
        target = first(mask & clock, group, sec)
        ends = len(target)
        for name, idx in calls.items():
            source = matches.get(name, "projected")
            ref = calls[source][mask[calls[source]]]
            u = idx[mask[idx]]
            if not len(u):
                continue
            if name in matches and split in ("nuke", "other"):
                continue
            rates, _ = interval(u, ~t[u])
            lo, hi = np.quantile(rates, [0.025, 0.975])
            recall, _ = interval(target, np.isin(group[target], group[u]))
            assert np.isin(group[target], group[u]).sum() == clock[u].sum()
            recall_lo, recall_hi = np.quantile(recall, [0.025, 0.975])
            row = dict(
                split=split,
                rule=name,
                ref=source,
                rounds=rounds,
                series=len(np.unique(series[u])),
                n=len(u),
                coverage=len(u) / rounds,
                ct=(~t[u]).sum(),
                t=t[u].sum(),
                ct_rate=1 - t[u].mean(),
                ct_low=lo,
                ct_high=hi,
                ct_forecast=ct[u].mean(),
                base_forecast=base[u].mean(),
                ct_brier=((ct[u] - (~t[u])) ** 2).mean(),
                plant=plant[u].sum(),
                zero_plant_iid_upper=1 - 0.05 ** (1 / len(u)) if not plant[u].any() else np.nan,
                either_error=(plant[u] | t[u]).sum(),
                t_plant=(t[u] & plant[u]).sum(),
                clock_end=clock[u].sum(),
                possible_clock=ends,
                clock_recall=clock[u].sum() / max(ends, 1),
                recall_low=recall_lo,
                recall_high=recall_hi,
                projected_offgrid=offgrid[u].sum(),
                stable_warning=late(stress)[u].sum(),
                left_median=np.median(left[u]),
                lead_median=np.median(duration[u]),
                lead5=(duration[u] >= 5).sum(),
                lead10=(duration[u] >= 10).sum(),
                clock_lead10=(clock[u] & (duration[u] >= 10)).sum(),
                held=held[u].sum(),
                same_clock=len(np.intersect1d(u, ref)),
                same_round=len(np.intersect1d(group[u], group[ref])),
            )
            if name in matches:
                assert len(ref) == len(u)
                for score, y in [
                    ("ct", ~t),
                    ("no_plant", ~plant),
                    ("clock_end", clock),
                    ("lead10", duration >= 10),
                    ("clock_lead10", clock & (duration >= 10)),
                ]:
                    a, ka = interval(ref, y[ref])
                    b, kb = interval(u, y[u])
                    common = ka & kb
                    diff = a[common[ka]] - b[common[kb]]
                    row[score + "_gain"] = y[ref].mean() - y[u].mean()
                    row[score + "_gain_low"], row[score + "_gain_high"] = np.quantile(diff, [0.025, 0.975])
            rows.append(row)
        # For each held clock outside a zone, compare the estimate to an
        # actual near-term plant. This is a diagnostic, not an eligibility
        # rule. The replay may involve a later change of carrier.
        test = mask & held & ~zone
        boundary = (delay <= 10) & test
        reached = test & np.isfinite(arrival)
        for key, route in dict(route=projected, descent=fall, ascent=reverse_fall, cap=capped, line=direct).items():
            too_late = boundary & (3.2 + route / 250 > delay)
            rows.append(
                dict(
                    split=split,
                    rule="carrier_" + key,
                    n=test.sum(),
                    changed=(route[test] + 0.01 < projected[test]).sum(),
                    detour2=(route[test] > 2 * direct[test]).sum(),
                    short_plants=boundary.sum(),
                    overestimate=too_late.sum(),
                    overestimate_rate=too_late.sum() / max(boundary.sum(), 1),
                    linked5=(test & linked).sum(),
                    same_carrier_zone5=reached.sum(),
                    excess180=(reached & (route > 250 * arrival + 180)).sum(),
                )
            )
    for name, draw in null.items():
        totals = dict(ct=~t, clock_end=clock, plant=plant)
        row = dict(split="all", rule="uniform_" + name, n=len(reference), ref="projected")
        for key, y in totals.items():
            values = y[draw].sum(1)
            row[key] = values.mean()
            row["draw_" + key + "_low"], row["draw_" + key + "_high"] = np.quantile(values, [0.025, 0.975])
        rows.append(row)
    out = pd.DataFrame(rows)
    assert not out.duplicated(["split", "rule"]).any()
    assert np.all((out.ct + out.t == out.n)[out.t.notna()])
    out.round(8).to_csv(OUT / "commitclock.csv", index=False)
    print(
        out.query("split=='all' and ct==ct")[["rule", "n", "ct", "plant", "clock_end", "lead_median", "lead10"]]
        .round(3)
        .to_string(index=False)
    )
    for j in np.union1d(calls["legacy"], reference):
        if t[j] or plant[j]:
            print(
                j,
                d.demo.iloc[j],
                d["round"].iloc[j],
                left[j],
                held[j],
                "origin/projected/reverse/direct/cap/descent/ascent",
                np.round([original[j], projected[j], reversed_xy[j], direct[j], capped[j], fall[j], reverse_fall[j]]),
                "observed",
                delay[j],
                duration[j],
                t[j],
                "CT forecast",
                round(ct[j], 3),
                "first",
                [
                    k
                    for k in ("legacy", "projected", "stress", "cap", "descent", "fast", "descent_fast")
                    if j in calls[k]
                ],
            )


if __name__ == "__main__":
    main()
