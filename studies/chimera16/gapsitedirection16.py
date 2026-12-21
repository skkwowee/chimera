"""Site of a plant in the next 20 seconds at a sampled opposing kill.

Development only, spectator clock at the end of the kill tick. Require
two anonymous prior-round objective regions, a live T carrying C4 and
no existing plant. The current carrier's closest route defines near.
This is the carrier at the forecast, regardless of who later plants.
An equipped C4 in zone is a proxy. Activation may have yet to begin.

One competition between two candidate regions and no event shares the
same coefficients for both sites. Swapping historical IDs merely swaps
scores, including on folds with no far-site examples. Classes in saved
forecasts are neither, historical region 0, historical region 1. Future
coordinates, assignment confidence and the eventual time are labels only.

Only current survivors count in earlier pressure and movement pools.
'response' combines T pressure at -1 s with CT progress in the following
second. 'opposite' holds the main effects fixed and pairs this pressure
with progress at the other site. These are associations. A CT rotation
may be unrelated to T pressure or inaccessible to the T players.

Equal weight per supported snapshot for scores. Series bootstrap holds
forecasts fixed. Alerts take the earliest crossing per round. For the
offline outside50 comparison, use a single cutoff per split and model
chosen by held scores alone. 'lead5' is trained separately to forecast
a plant 5-20 s away. Use 'timely' and 'timely_precision' to score that
target. 'hits' and 'precision' always use the original 20 s horizon.
Conditional site accuracy uses only actual plants, after prediction.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapcornerfit16 import race
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts


def inputs(d, t):
    with np.load(OUT / "gapsitegrid-local.npz") as grid:
        r, source, dist, live = (grid[k] for k in ("r", "source", "dist", "live"))
        np.testing.assert_array_equal(grid["lags"], [128, 64, 32, 0])
        nav = grid["nav"][:, :, -1]
    with np.load(OUT / "gaplivecache-local.npz") as cache:
        np.testing.assert_array_equal(r, cache["r"])
        tick, hp = cache["tick"], cache["x"][:, -1, :, 5]
        np.testing.assert_array_equal(hp > 0, live)
    with np.load(OUT / "gapcarrier-local.npz") as bomb:
        np.testing.assert_array_equal(r, bomb["r"])
        np.testing.assert_array_equal(tick, bomb["tick"])
        carrying = bomb["carrier"][:, -1]
        unplanted = ~bomb["planted"][:, -1]
        zone = (bomb["zone"][:, -1] & carrying).any(1)
        equipped = bomb["planting"][:, -1].any(1)
    assert (source < d["round"].to_numpy()[r]).all()
    assert not carrying[:, 5:].any() and not (carrying & ~live).any()
    valid = (source > 0) & unplanted & (carrying.sum(1) == 1)
    ix = np.flatnonzero(valid)
    idx = np.arange(len(ix))
    car = carrying[ix].argmax(1)
    routes = dist[ix, ..., 0]
    lines = dist[ix, ..., 1]
    now = routes[:, :, -1]
    r, live, hp = r[ix], live[ix], hp[ix]
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    route = now[idx, :, car]
    line = lines[idx, :, -1, car]
    near, straight = route.argmin(1), line.argmin(1)
    context = dict(
        r=r,
        tick=tick[ix],
        carrier=car,
        clock=clock,
        zone=zone[ix],
        equipped=equipped[ix],
        near=near,
        straight=straight,
        route=route,
        line=line,
        nav=nav[ix][idx, :, car].all(1),
    )

    def stack(*terms):
        return np.stack(np.broadcast_arrays(*terms), -1).astype(float)

    def combine(*blocks):
        return np.concatenate(blocks, axis=2)

    state = np.c_[
        clock / 100,
        (clock / 100) ** 2,
        t["killer"][r] // 5,
        zone[ix],
        equipped[ix],
        hp[idx, car],
        live[:, :5].sum(1),
        live[:, 5:].sum(1),
        hp[:, :5].sum(1),
        hp[:, 5:].sum(1),
    ]
    common = np.repeat(state[:, None, :], 2, axis=1)

    def distance(x):
        return stack(np.log1p(x / 500), np.exp(-x / 700), x <= x[:, ::-1])

    forms = {
        "line": combine(common, distance(line)),
        "route": combine(common, distance(route)),
        "distance": combine(common, distance(route), distance(line)),
    }
    nearby = np.exp(-now / 700) * live[:, None, :]
    peer = nearby[:, :, :5].copy()
    peer[idx, :, car] = 0
    ct = nearby[:, :, 5:]
    teammates = stack(peer.sum(2), peer.max(2))
    defence = stack(ct.sum(2), ct.max(2))
    forms["ts"] = combine(forms["distance"], teammates)
    forms["posture"] = combine(forms["ts"], defence)
    forms["wrong_site"] = combine(forms["ts"], defence[:, ::-1])

    # Signed approach to each region, bounded to avoid assigning huge
    # player velocities to changes in nearest navigation-mesh node.
    def progress(start, end, secs):
        x = (routes[:, :, start] - routes[:, :, end]) / (250 * secs)
        return x.clip(-1, 1) * live[:, None, :]

    pre = progress(0, 1, 1)
    last = progress(1, 3, 1)
    recent = progress(2, 3, 0.5)
    both = progress(0, 3, 2)
    carrier_move = stack(*(x[idx, :, car] for x in (recent, last, both)))
    support = live[:, :5].copy()
    support[idx, car] = False
    runners = stack(
        (last[:, :, :5] * support[:, None]).sum(2),
        (both[:, :, :5] * support[:, None]).sum(2),
        (last[:, :, :5] * peer).sum(2),
    )
    movement = stack(
        last[:, :, 5:].sum(2),
        both[:, :, 5:].sum(2),
        (last[:, :, 5:] * ct).sum(2),
    )
    forms["carrier_move"] = combine(forms["posture"], carrier_move)
    forms["attack"] = combine(forms["carrier_move"], runners)
    forms["rotate"] = combine(forms["attack"], movement)
    forms["wrong_rotate"] = combine(forms["attack"], movement[:, ::-1])

    pressure = np.exp(-routes[:, :, 1, :5] / 700) * live[:, None, :5]
    earlier = stack(
        pressure.sum(2),
        pressure[idx, :, car],
        (pre[:, :, :5].clip(min=0) * pressure).sum(2),
    )
    forms["prior"] = combine(forms["rotate"], earlier)
    for key, side in (("response", slice(None)), ("opposite", slice(None, None, -1))):
        reaction = last[:, side, 5:]
        pressure_change = stack(
            reaction.sum(2) * earlier[:, :, 0],
            reaction.sum(2) * earlier[:, :, 1],
            reaction.clip(min=0).sum(2) * earlier[:, :, 2],
        )
        forms[key] = combine(forms["prior"], pressure_change)

    # Earlier, sampled access by a CT to an opponent and the subsequent
    # movement of that same CT. A peer control rotates only the access
    # rows across surviving defenders, leaving progress and density intact.
    with np.load(OUT / "gapliveview-local.npz") as view:
        np.testing.assert_array_equal(view["r"][ix], r)
        np.testing.assert_array_equal(view["lags"][:5], [64, 56, 48, 40, 32])
        possible = view["possible"][ix, :5, 5:, :5].any(1)
        step = view["step"][ix, :4, :5, 5:].any(1).swapaxes(1, 2)
    access = (possible | step) & live[:, 5:, None] & live[:, None, :5]
    ids = np.broadcast_to(np.arange(5), (len(ix), 5))
    other = ids.copy()
    for j in range(4, 0, -1):
        candidate = (ids + j) % 5
        other = np.where(live[idx[:, None], 5 + candidate], candidate, other)
    for key, seen in (("cue", access), ("peer", access[idx[:, None], other])):
        # Mask dead CTs again after the cyclic reassignment.
        seen = seen & live[:, 5:, None]
        np.testing.assert_array_equal(seen.sum(1), access.sum(1))
        weight = (pressure[:, :, None, :] * seen[:, None]).sum(3)
        shift = recent[:, :, 5:]
        cues = stack(weight.sum(2), (weight * shift).sum(2), (weight * shift.clip(min=0)).sum(2))
        forms[key] = combine(forms["response"], cues)
    # Resolve whether any gain comes from team cue counts alone.
    np.testing.assert_allclose(forms["cue"][:, :, -3], forms["peer"][:, :, -3], atol=1e-6)
    forms["team_cue"] = forms["cue"][:, :, :-2]
    context["access"] = access.any((1, 2))
    context["rotators"] = (last[:, :, 5:] > 0.25).sum(2)
    assert all(np.isfinite(x).all() and x.shape[:2] == (len(r), 2) for x in forms.values())
    return context, forms


def outcome(context, t):
    r = context["r"]
    with np.load(OUT / "plantregion-local.npz") as label:
        wait = label["delay"][r] - t["first_tick"][r] / 64
        where, trusted = label["region"][r], label["trusted"][r]
    assert (wait > 0).all()
    assert np.isin(where[wait <= 20], [0, 1]).all()
    return np.where(wait <= 20, where + 1, 0), wait, trusted


def forecast(d, n, split, r, forms, y, delay):
    test = (r >= n) == (split == "extra")
    out = {k: np.full((len(r), 3), np.nan) for k in [*forms, "lead5"]}
    group = np.repeat(np.arange(len(r)), 2)
    candidate = np.tile([1, 2], len(r))
    target = y[group] == candidate
    late = target & (delay[group] >= 5)
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        for key, pred in out.items():
            x = forms["response" if key == "lead5" else key]
            score = race(
                x.reshape(len(group), -1),
                late if key == "lead5" else target,
                group,
                a[group],
                b[group],
            ).reshape(-1, 2)
            assert np.isnan(pred[b]).all()
            pred[b] = np.c_[1 - score.sum(1), score]
    for k, p in out.items():
        assert np.array_equal(np.isfinite(p).all(1), test)
        out[k] = p[test]
        assert (out[k] >= 0).all()
        np.testing.assert_allclose(out[k].sum(1), 1)
    return test, out


def thresholds(rd, clock, score, eligible):
    # Set a single cutoff using scores, without evaluating any outcomes.
    peak = np.zeros(rd.max() + 1)
    np.maximum.at(peak, rd[eligible], score[eligible])
    threshold = np.partition(peak, -50)[-50]
    assert threshold > 0
    selected = choose(rd, clock, eligible & (score >= threshold))
    assert len(selected) == 50
    return selected


def evaluate(d, split, z, out, y, delay, trusted):
    r = z["r"]
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = z["clock"]
    event = y > 0
    near = 1 + z["near"]
    line = 1 + z["straight"]
    late = event & (delay >= 5)
    nuke = d["map"].to_numpy()[r] == "nuke"
    far = event & (near != y)
    candidates = {
        "all": np.ones(len(r), bool),
        "first_supported": np.isin(np.arange(len(r)), choose(rd, clock, np.ones(len(r), bool))),
        "outside": ~z["zone"],
        "nuke": nuke,
        "other_maps": ~nuke,
        "disagree": near != line,
        "ct_access": z["access"],
    }
    # Same occurrence mass ordered by route alone. No future region
    # assignment is used as a feature or to trigger the alerts.
    nearest = np.zeros_like(out["response"])
    nearest[:, 0] = out["response"][:, 0]
    nearest[np.arange(len(r)), near] = 1 - nearest[:, 0]
    out = dict(out, nearest=nearest)
    pred = {k: p[:, 1:].argmax(1) + 1 for k, p in out.items()}
    losses = {k: ((p - np.eye(3)[y]) ** 2).sum(1) for k, p in out.items() if k != "lead5"}
    g = pd.factorize(d.series.iloc[r])[0]
    m = g.max() + 1
    boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
    rows = []
    for scope, selected in candidates.items():
        ix = np.flatnonzero(selected)
        if not len(ix):
            continue
        den = boot @ np.bincount(g[ix], minlength=m)
        for key, loss in losses.items():
            p = out[key]
            guess = pred[key]
            hit = event & (guess == y)
            label = ix[event[ix]]
            cond = p[label, y[label]] / (1 - p[label, 0])
            a = dict(
                split=split,
                model=key,
                scope=scope,
                calls=len(ix),
                rounds=np.unique(rd[ix]).size,
                events=len(label),
                far=far[ix].sum(),
                far_trusted=(far & trusted)[ix].sum(),
                trusted=trusted[label].sum(),
                near_hits=(near[label] == y[label]).sum(),
                line_hits=(line[label] == y[label]).sum(),
                hits=hit[ix].sum(),
                far_calls=(guess[ix] != near[ix]).sum(),
                far_hits=(far & hit)[ix].sum(),
                brier=loss[ix].mean(),
                binary=((1 - p[ix, 0] - event[ix]) ** 2).mean(),
                site_nll=-np.log(cond.clip(min=1e-12)).mean() if len(label) else None,
                site_accuracy=hit[label].mean() if len(label) else None,
                site_brier=((1 - cond) ** 2).mean() if len(label) else None,
                rate=event[ix].mean(),
                forecast=(1 - p[ix, 0]).mean(),
            )
            for ctrl in ("distance", "posture", "attack", "rotate", "opposite", "peer", "team_cue", "nearest"):
                by = np.bincount(g[ix], losses[ctrl][ix] - loss[ix], minlength=m)
                samples = (boot @ by)[den > 0] / den[den > 0]
                lo, hi = np.quantile(samples, [0.025, 0.975])
                a.update({ctrl + "_gain": by.sum() / len(ix), ctrl + "_low": lo, ctrl + "_high": hi})
            rows.append(a)
    base = choose(rd, clock, (~z["zone"]) & (out["response"][:, 1:].max(1) >= 0.6))
    for key, p in out.items():
        peak = p[:, 1:].max(1)
        guess = pred[key]
        for scope, ix in dict(
            first60=choose(rd, clock, peak >= 0.6),
            first75=choose(rd, clock, peak >= 0.75),
            outside60=choose(rd, clock, ~z["zone"] & (peak >= 0.6)),
            outside50=thresholds(rd, clock, peak, ~z["zone"]),
            same_clock=base,
        ).items():
            if not len(ix):
                continue
            good = ix[guess[ix] == y[ix]]
            timely = good[late[good]]
            rows.append(
                dict(
                    split=split,
                    model=key,
                    scope=scope,
                    calls=len(ix),
                    rounds=len(np.unique(rd[~z["zone"]]))
                    if scope.startswith("outside") or scope == "same_clock"
                    else len(np.unique(rd)),
                    events=event[ix].sum(),
                    hits=len(good),
                    far=far[ix].sum(),
                    far_hits=far[good].sum(),
                    far_calls=(guess[ix] != near[ix]).sum(),
                    near_hits=(near[ix] == y[ix]).sum(),
                    line_hits=(line[ix] == y[ix]).sum(),
                    trusted_hits=trusted[good].sum(),
                    none=(~event[ix]).sum(),
                    wrong_site=event[ix].sum() - len(good),
                    in_zone=z["zone"][ix].sum(),
                    equipped=z["equipped"][ix].sum(),
                    precision=len(good) / len(ix),
                    forecast=peak[ix].mean(),
                    timely=len(timely),
                    timely_precision=len(timely) / len(ix),
                    ten_seconds=(delay[good] >= 10).sum(),
                    median_s=np.median(delay[good]) if len(good) else None,
                )
            )
    return rows


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    z, forms = inputs(d, t)
    y, delay, trusted = outcome(z, t)
    result = []
    for split in ("maps", "teams", "extra"):
        test, out = forecast(d, n, split, z["r"], forms, y, delay)
        ctx = {k: v[test] for k, v in z.items()}
        np.savez_compressed(OUT / f"gapsitedirection-{split}-local.npz", **ctx, **{"p_" + k: v for k, v in out.items()})
        result.extend(evaluate(d, split, ctx, out, y[test], delay[test], trusted[test]))
        print(split, len(ctx["r"]), flush=True)
    df = pd.DataFrame(result)
    df.to_csv(OUT / "gapsitedirection.csv", index=False)
    cols = ["split", "model", "calls", "events", "far", "hits", "brier", "binary", "site_accuracy"]
    print(df.query("scope == 'all'")[cols].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
