"""Audit plant forecasts on the original preplant development grid.

Use radaralert16's first >=60% call with the bomb outside the zone, then
compare simple prospectively available gates. A suppressed snapshot may be
replaced by a later qualifying snapshot from the same round. For comparison
only, set a single stricter score cutoff yielding the same number of rounds
using held scores alone. Bootstrap series keeping selected calls fixed.
Site distance is to a rough radar footprint over the navigation mesh,
with the grid's straight-line fallback counted separately. Coverage is
the share of rounds with at least one outside snapshot in the 20 seconds
before a plant for which the first alert correctly flagged that plant.

Deaths and planter identity are reconstructed only for retrospective counts.
Join nonoverlapping five-second windows through the first of plant, round end
or +20 s. Also count confirmed defense wipes by end of a no-plant round. The holder
means the player carrying at the forecast, even if possession later changes.
The exact forecasted risk is being the first unique opposing victim within
three seconds. A later death of that player does not count against it.
Late plants, T wins without plants and CT wins without plants partition
the misses. Counts are descriptive and do not establish reasons for play.
Supply --examples for a local post-hoc replay trace of selected map cases.
"""

import argparse

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcascade16 import opening
from history16 import OUT, development
from radarwin16 import mass


def forecasts(d, h, split):
    with np.load(OUT / f"radartree-{split}-local.npz") as z:
        r, p = z["r"], z["blend"]
        tree, logit = z["tree_next"], z["logit_next"]
        np.testing.assert_allclose(p, (tree + logit) / 2)
    with np.load(OUT / f"radarwin-{split}-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        win = z["win_move_next"]
    live = h[r, -1, :, 5] > 0
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :, 0] > 0
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r, -1] > 0
    assert not h[r, -1, :, 13].any()
    assert not (inv & ~live).any() and not inv[:, 5:].any() and (inv.sum(1) <= 1).all()
    outside = inv.any(1) & ~(zone & inv).any(1)
    carrier = inv.argmax(1)
    line = np.arange(len(r))
    t, ct = live.reshape(len(r), 2, 5).sum(2).T
    victim = mass(split, r, live)["actual"][:, 1:]
    risk = victim[line, carrier]
    last = (ct == 1) * victim[:, 5:].sum(1)
    with np.load(OUT / "radargrid-local.npz") as z:
        path = z["dist"][r, :, -1, :, 0]
        nav = z["nav"][r, :, -1]
        np.testing.assert_array_equal(z["live"][r], live)
        np.testing.assert_array_equal(z["lags"][-1], 0)
    dist = path[line, :, carrier]
    near = dist.argmin(1)
    race = np.where(live, path[line, near], np.inf)
    guard = race[:, 5:].min(1)
    lead = race[:, :5].min(1)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    return dict(
        r=r,
        p=p,
        tree=tree,
        logit=logit,
        win=win,
        t=t,
        ct=ct,
        carrier=carrier,
        risk=risk,
        last=last,
        ct_risk=victim[:, 5:].sum(1),
        outside=outside,
        near=near,
        race=race,
        guard=guard,
        lead=lead,
        to_site=dist.min(1),
        rd=rd,
        fallback=~nav[line, near, carrier],
        clock=d.seconds.to_numpy()[r],
        group=pd.factorize(d.series.iloc[r])[0],
    )


def select(x):
    """No labels enter this function. Each gate can be evaluated at cutoff."""
    rd, sec, p = x["rd"], x["clock"], x["p"]
    eligible = x["outside"] & (p >= 0.6)
    safe = x["risk"] < 0.1
    contest = x["last"] < 0.2
    # A high probability of a CT death with little defense remaining
    # may end the round before any plant, even on a successful T attack.
    defend = (x["ct"] > 2) | (x["ct_risk"] < 0.3)
    agree = (x["logit"] >= 0.6) & (x["tree"] >= 0.6)
    gates = dict(
        baseline=np.ones(len(p), bool),
        high75=p >= 0.75,
        agreement=agree,
        holder=safe,
        final_defender=contest,
        thin_defense=defend,
        risk=safe & contest,
        t_favored=x["win"] >= 0.5,
        near=x["to_site"] <= 1200,
        near_defense=defend & (x["to_site"] <= 1200),
        combined=safe & contest & agree,
    )
    result = {}
    for name, gate in gates.items():
        ix = choose(rd, sec, eligible & gate)
        assert len(np.unique(rd[ix])) == len(ix)
        result[name] = ix
    # Compare at equal volume without choosing based on correct predictions.
    peak = np.zeros(rd.max() + 1)
    np.maximum.at(peak, rd[eligible], p[eligible])
    controls = {}
    for name, ix in result.items():
        threshold = np.partition(peak, -len(ix))[-len(ix)]
        # Preserve the exact original crossing time of score-only rules.
        threshold = {"baseline": 0.6, "high75": 0.75}.get(name, threshold)
        match = choose(rd, sec, eligible & (p >= threshold))
        assert len(match) == len(ix)
        controls[name] = match
    np.testing.assert_array_equal(controls["baseline"], result["baseline"])
    return result, controls


def timing(d, h):
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy(int)
    begin = np.zeros(len(d), dtype=int)
    end = np.zeros_like(begin)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"]
        begin[ix], end[ix] = bounds[d["round"].to_numpy()[ix] - 1].T
    tick = begin + 64 * sec
    assert (tick <= end).all()
    wait = np.load(OUT / "plantregion-local.npz")["delay"]
    left = (end - tick) / 64
    stop = np.minimum.reduce([wait, left, np.full(len(d), 20.0)])
    # bomb_planted events are keyed to the same ten slots as the carrier.
    label = np.load(OUT / "objective-labels-local.npy")[:, :, 0]
    a, b = np.nonzero(label)
    assert len(np.unique(rd[a])) == len(a) and (b < 5).all()
    planter = np.full(rd.max() + 1, -1)
    plant_at = np.full(rd.max() + 1, np.inf)
    planter[rd[a]] = b
    plant_at[rd[a]] = sec[a] + label[a, b] / 64
    expected = np.where(plant_at[rd] > sec, plant_at[rd] - sec, np.inf)
    np.testing.assert_array_equal(expected, wait)
    # Aggregate exact per-slot death ticks over nonoverlapping windows.
    with np.load(OUT / "outcomes-local.npz") as z:
        raw, actor = z["when"], z["who"]
    a, b = np.nonzero(raw)
    keys = np.column_stack([rd[a], b])
    assert len(np.unique(keys, axis=0)) == len(a)
    deaths = np.full((rd.max() + 1, 10), np.inf)
    killers = np.full(deaths.shape, -1, int)
    deaths[rd[a], b] = sec[a] + raw[a, b] / 64
    killers[rd[a], b] = actor[a, b]
    live = h[:, -1, :, 5] > 0
    after = np.where(live, deaths[rd] - sec[:, None], 0)
    assert (after[live] > 0).all() and (after <= 5)[live].sum() == len(a)
    np.testing.assert_array_equal(np.where((after <= 5) & live, after * 64, 0), raw)
    # A missing later snapshot cannot be treated as survival. Check
    # coverage through the requested horizon before using these labels.
    assert sec.max() < 980
    lookup = 1000 * rd + sec
    assert len(np.unique(lookup)) == len(d)
    covered = np.logical_and.reduce([(stop <= dt) | np.isin(lookup + dt, lookup) for dt in (5, 10, 15)])
    _, first, _ = opening(h)
    return dict(
        tick=tick,
        after=after,
        killers=killers[rd],
        covered=covered,
        wait=wait,
        stop=stop,
        first=first,
        win=d.win.to_numpy().astype(bool),
        left=left,
        planter=planter[rd],
    )


def outcomes(x, all_events):
    r, car = x["r"], x["carrier"]
    future = {k: v[r] for k, v in all_events.items()}
    wait, win = future["wait"], future["win"]
    assert (wait > 0).all()
    hit = wait <= 20
    late = np.isfinite(wait) & ~hit
    t_only = win & ~np.isfinite(wait)
    ct_only = ~win & ~np.isfinite(wait)
    assert (np.stack([hit, late, t_only, ct_only]).sum(0) == 1).all()
    after = future["after"]
    holder = after[np.arange(len(r)), car]

    # All remaining players on one side must be eliminated for a wipe. A
    # death coincident with the plant is excluded from preplant counts.
    def before(time, limit):
        return (time > 0) & (time <= limit) & (time < wait)

    ct_down = after[:, 5:].max(1)
    t_down = after[:, :5].max(1)
    return dict(
        **future,
        hit=hit,
        late=late,
        t_only=t_only,
        ct_only=ct_only,
        holder=holder,
        ct_down=ct_down,
        t_down=t_down,
        first_holder=future["first"] == car,
        first_ct=future["first"] >= 5,
        holder5=before(holder, 5),
        holder20=before(holder, 20),
        clear5=before(ct_down, 5),
        clear20=before(ct_down, 20),
        clear_end=before(ct_down, future["left"]),
        handoff=hit & (future["planter"] != car),
        attackers20=before(t_down, 20),
    )


def audit(x, y, split, calls, controls):
    base = calls["baseline"]
    hit, wait = y["hit"], y["wait"]
    rd, g = x["rd"], x["group"]
    events = np.unique(rd[x["outside"] & hit]).size
    m = g.max() + 1
    draws = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    rows = []

    def summary(scope, group, ix):
        assert y["covered"][ix].all()
        p, target = x["p"][ix], hit[ix]
        bins = np.minimum((p * 10).astype(int), 9)
        ece = np.abs(np.bincount(bins, p - target)).sum() / len(ix)
        good = ix[target]
        lead = wait[good]
        return dict(
            split=split,
            scope=scope,
            group=group,
            calls=len(ix),
            hits=len(good),
            misses=len(ix) - len(good),
            eligible_events=events,
            coverage=len(good) / events,
            precision=target.mean(),
            forecast=p.mean(),
            brier=((p - target) ** 2).mean(),
            ece=ece,
            lead=np.median(lead) if len(good) else None,
            early=(lead >= 5).sum(),
            ten_seconds=(lead >= 10).sum(),
            late=y["late"][ix].sum(),
            t_no_plant=y["t_only"][ix].sum(),
            ct_no_plant=y["ct_only"][ix].sum(),
            t_win=y["win"][ix].sum(),
            t_probability=x["win"][ix].mean(),
            holder_risk=x["risk"][ix].mean(),
            holder_first=y["first_holder"][ix].sum(),
            defender_risk=x["ct_risk"][ix].mean(),
            defender_first=y["first_ct"][ix].sum(),
            holder5=y["holder5"][ix].sum(),
            holder20=y["holder20"][ix].sum(),
            ct_clear5=y["clear5"][ix].sum(),
            ct_clear20=y["clear20"][ix].sum(),
            no_plant_ct_clear=(y["clear_end"][ix] & ~np.isfinite(wait[ix])).sum(),
            other_planter_hits=y["handoff"][ix].sum(),
            t_clear20=y["attackers20"][ix].sum(),
            carrier_units=np.median(x["to_site"][ix]),
            defender_units=np.median(x["guard"][ix]),
            carrier_fallback=x["fallback"][ix].sum(),
        )

    def rates(ix):
        den = draws @ np.bincount(g[ix], minlength=m)
        num = draws @ np.bincount(g[ix], hit[ix], minlength=m)
        return num / den.clip(min=1)

    original = np.full(rd.max() + 1, -1, int)
    original[rd[base]] = base
    for name, ix in calls.items():
        a = summary("alert", name, ix)
        same = controls[name]
        delta = rates(ix) - rates(same)
        lo, hi = np.quantile(delta, [0.025, 0.975])
        replaced = np.isin(rd[ix], rd[base]) & ~np.isin(ix, base)
        assert np.isin(rd[ix], rd[base]).all()
        # Moving a call later can recover a previously late plant. A
        # previously correct call can be lost only by dropping that round.
        initial = original[rd[ix]]
        delays = x["clock"][ix] - x["clock"][initial]
        np.testing.assert_array_equal(replaced, delays > 0)
        recovered = hit[ix] & ~hit[initial]
        assert y["late"][initial[recovered]].all()
        assert hit[ix][hit[initial]].all()
        dropped = base[~np.isin(rd[base], rd[ix])]
        lost = hit[dropped].sum()
        assert a["hits"] == hit[base].sum() - lost + recovered.sum()
        a.update(
            replaced=replaced.sum(),
            matched_hits=hit[same].sum(),
            delay_median=np.median(delays[replaced]) if replaced.any() else None,
            recovered_late=recovered.sum(),
            dropped_hits=lost,
            dropped_misses=len(dropped) - lost,
            matched_minimum=x["p"][same].min(),
            matched_early=(wait[same][hit[same]] >= 5).sum(),
            matched_precision=hit[same].mean(),
            matched_forecast=x["p"][same].mean(),
            precision_gain=hit[ix].mean() - hit[same].mean(),
            gain_low=lo,
            gain_high=hi,
        )
        rows.append(a)
    categories = dict(
        hit=hit,
        miss=~hit,
        late=y["late"],
        t_no_plant=y["t_only"],
        ct_no_plant=y["ct_only"],
        missed_holder5=~hit & y["holder5"],
        clear20=y["clear20"],
    )
    for name, mask in categories.items():
        ix = base[mask[base]]
        if len(ix):
            rows.append(summary("retrospective", name, ix))
    bins = dict(
        holder_low=x["risk"] < 0.05,
        holder_mid=(x["risk"] >= 0.05) & (x["risk"] < 0.1),
        holder_high=x["risk"] >= 0.1,
        final_ct=x["last"] >= 0.2,
        thin_ct=(x["ct"] <= 2) & (x["ct_risk"] >= 0.3),
        far=x["to_site"] > 1200,
    )
    for v in (6, 7, 8, 9):
        bins["score" + str(10 * v)] = (x["p"] >= v / 10) & (x["p"] < (v + 1) / 10)
    for name, mask in bins.items():
        ix = base[mask[base]]
        if len(ix):
            rows.append(summary("evidence", name, ix))
    baseline = rows[0]
    ref = (
        pd.read_csv(OUT / "radaralert.csv")
        .query("split==@split and scope=='alerts' and model=='blend' and cutoff==0.6")
        .iloc[0]
    )
    assert baseline["calls"] == ref.n and baseline["hits"] == ref.hits
    for k in ("precision", "coverage", "forecast", "lead", "early"):
        np.testing.assert_allclose(baseline[k], ref[k])
    for row in rows:
        assert row["misses"] == row["late"] + row["t_no_plant"] + row["ct_no_plant"]
    return rows


def examples(d, h, x, y, calls):
    """Print held-map spectators' timelines. Never used for selecting alerts."""

    def slot(j):
        return ("T" if j < 5 else "CT") + str(j % 5 + 1) if j >= 0 else "unknown"

    for row in (672, 876, 11695, 11371):
        base = calls["baseline"]
        start = base[x["r"][base] == row].item()
        near = calls["near"]
        later = near[x["rd"][near] == x["rd"][start]]
        for i in np.unique(np.r_[start, later]):
            r = x["r"][i]
            f = d.iloc[r]
            print(f"{f.event}, {f.demo}, round {f['round']}, {f.seconds}s (row {r}, tick {y['tick'][i]})")
            print(
                f"Carrier {slot(x['carrier'][i])}, plant {x['p'][i]:.2%}, T win {x['win'][i]:.2%}, "
                f"carrier as first unique opposing casualty in 3s {x['risk'][i]:.2%}"
            )
            print("Route units to the site closest to the carrier, with HP")
            print(
                ", ".join(
                    f"{slot(j)} {dist:.0f} ({h[r, -1, j, 5]:.0f})"
                    for j, dist in enumerate(x["race"][i])
                    if np.isfinite(dist)
                )
            )
            for j in np.argsort(y["after"][i]):
                at = y["after"][i, j]
                if 0 < at <= y["stop"][i]:
                    print(f"+{at:.3f}s {slot(y['killers'][i, j])} killed {slot(j)}")
            if np.isfinite(y["wait"][i]):
                print(f"+{y['wait'][i]:.3f}s {slot(y['planter'][i])} planted")
            else:
                print("No plant")
            print("T win" if y["win"][i] else "CT win")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", action="store_true")
    args = parser.parse_args()
    d, h, *_ = development()
    timestamps = timing(d, h)
    rows = []
    for split in ("maps", "teams", "extra"):
        x = forecasts(d, h, split)
        calls, controls = select(x)
        y = outcomes(x, timestamps)
        rows.extend(audit(x, y, split, calls, controls))
        if split == "maps" and args.examples:
            examples(d, h, x, y, calls)
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "radarmiss.csv", index=False)
    print(table.query("scope=='alert'").iloc[:, :15].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
