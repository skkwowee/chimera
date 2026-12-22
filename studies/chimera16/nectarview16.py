"""Nectar. Can a previously silent helper act on a warning?

Frozen development Cedar clocks via Magnolia. No helper firearm discharge
in 64 ticks ending at decision. Primary prediction: shoot in the next
128 ticks. Compare personal anonymous step and gun signals with their
team totals, additionally stripping gunfire at the teammate's death
tick and throughout its 8-tick bin. Strict refits exclude series teams,
event and arena. No later survival or contact qualifies a forecast.
Movement, static access to the last friendly marker, team activity,
public counts and known health, equipment, timing and range are shared
controls. Never feed unseen enemy positions or source IDs to the models.
Reconstruct Cedar's near-step (1100u) and gun (2000u) pulses exactly.
Exclude self and mask bins with same-kind in-range friendly emissions.
No claim about hearing, intent or the actual radius through walls.

All uses every report. Tick removes anonymous gunfire at death. Bin
removes the entire 8-tick gun bin containing death. Wide removes gun
reports within seven ticks either side. Post keeps only post-death gun
reports in the latest bin plus history excluding the death tick. Pre
keeps gun reports strictly before death. Steps and friendly context
are fixed. Gun_onset or Step_onset requires absence of that channel
for four preceding bins after the respective intervention. The stricter
Preclear window is exactly 32 ticks before death with no anonymous step
or gun report, independent of the intervention. Presilent also disallows
all friendly signals in range. Same shooter attribution uses identities
only retrospectively. Repeated deaths and outcomes can overlap.

Pool has own history, team totals and onset counts. Step and Gun add
only that personal channel. Shared replaces latest personal gun with
the team's any gun indicator, Extra includes both. Wrong substitutes a
cyclic living helper, self if alone. Lag uses a bin 40 ticks earlier.
Pair diagnostics match different gun signals at one death under line,
readiness, direct distance, route and motion calipers. Positive score
gains lower Brier. Intervals resample series at fixed fits. Analysis
beyond the primary estimate is exploratory.

Shot and Dead are through 128 ticks. Early means under 64, late at
least 64. Duel is first gun HP exchange with the original killer or
trade within 192 ticks. Kept_trade requires a firearm trade and two
further seconds of survival or round end. Durable additionally requires
64+ ticks to trade. Calls take the earliest crossing in each round,
highest prediction then row order. Lead is in seconds on correct calls.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from cedarview16 import events
from dahliaview16 import forecast
from foxgloveview16 import matrix
from history16 import OUT, development
from magnoliaview16 import design, prepare
from refugegrid16 import read
from rotateroute16 import bootstrap


def emission(d, t, heard):
    z = read()
    ev, fall, killer, _ = events(d, z)
    a = t["a"]
    anchors = np.unique(a, return_index=True)[1]
    r, clock, death, sample, age, j = (t[k][anchors] for k in ["r", "clock", "death", "e", "age", "j"])
    assert np.array_equal(a[anchors], np.arange(len(anchors)))
    streams = np.zeros((len(r), 10, 2, 8), bool)
    own = np.zeros((len(r), 10, 8), bool)
    masks = {k: streams.copy() for k in ["tick", "bin", "wide", "post", "pre"]}
    recorded = np.zeros(len(r), bool)
    saw_kill = np.zeros((len(r), 10), bool)
    sourced = saw_kill.copy()
    post_source = saw_kill.copy()
    post_other = saw_kill.copy()
    post_quiet = saw_kill.copy()
    preclear = saw_kill.copy()
    presilent = saw_kill.copy()
    lo, hi = np.searchsorted(ev[:, 0], [r, r + 1])
    slots = np.arange(10)
    offsets = z["off"]
    for q, (u, v) in enumerate(zip(lo, hi, strict=True)):
        _, when, who, _, weapon, kind, _ = ev[u:v].T
        lag = clock[q] - when
        shot = (kind == 2) & (weapon == 1)
        valid = (who >= 0) & (lag >= 0) & (lag < 64) & (shot | (kind == 3))
        src = who[valid]
        b = lag[valid] // 8
        loud = shot[valid]
        dt = when[valid] - death[q]
        own[q, src[loud], b[loud]] = True
        # Estimate position by interpolation only through this decision.
        off = age[q] - lag[valid]
        right = offsets.searchsorted(off)
        left = right - 1
        assert (left >= 0).all() and (offsets[right] <= age[q]).all()
        alpha = ((off - offsets[left]) / (offsets[right] - offsets[left]))[:, None, None]
        x = z["x"][sample[q]]
        xyz = x[left, :, :3] * (1 - alpha) + x[right, :, :3] * alpha
        dx = xyz - xyz[np.arange(len(src)), src, None]
        close = (np.linalg.norm(dx, axis=-1) <= np.where(loud, 2000, 1100)[:, None]) & (slots != src[:, None])
        friend = slots // 5 == src[:, None] // 5
        idx = slots * 16 + loud[:, None] * 8 + b[:, None]
        quiet_friend = np.bincount(idx[close & friend], minlength=160) == 0

        def report(mask, idx=idx, close=close, quiet_friend=quiet_friend):
            code = np.bincount(idx[close & mask[:, None]], minlength=160)
            return ((code > 0) & quiet_friend).reshape(10, 2, 8)

        streams[q] = report(np.ones(len(src), bool))
        # Remove gun evidence from the anonymous channel only.
        # Keep friendly masking and known friendly activity fixed.
        masks["post"][q] = report(~loud | (dt > 0) | ((b > 0) & (dt < 0)))
        masks["pre"][q] = report(~loud | (dt < 0))
        masks["tick"][q] = report(~loud | (dt != 0))
        masks["bin"][q] = report(~loud | (b != (clock[q] - death[q]) // 8))
        masks["wide"][q] = report(~loud | (np.abs(dt) > 7))
        # Retrospective attribution only. No source identity feeds any predictor.
        person = (src == killer[r[q], j[q]]) & loud
        recorded[q] = (person & (dt == 0)).any()
        saw_kill[q] = report(person & (dt == 0))[:, 1].any(1)
        sourced[q] = report(person)[:, 1, 0]
        post_source[q] = report(person & (dt > 0))[:, 1, 0]
        post_other[q] = report(~person & (dt > 0))[:, 1, 0]
        # True pre-death window with bins anchored strictly before
        # death, independent of masking the death tick or bin.
        prior = (dt < 0) & (dt >= -32)
        code = slots * 8 + loud[:, None] * 4 + ((-dt[:, None] - 1) // 8)
        prev = close & prior[:, None]
        total_before = np.bincount(code[prev], minlength=80)
        allies_before = np.bincount(code[prev & friend], minlength=80)
        alerts = ((total_before > 0) & (allies_before == 0)).reshape(10, 2, 4)
        post_quiet[q] = ~alerts[:, 1].any(1)
        preclear[q] = ~alerts.any((1, 2))
        presilent[q] = ~close[prior].any(0)
        assert np.array_equal(post_source[q] | post_other[q], masks["post"][q, :, 1, 0])
    np.testing.assert_array_equal(heard, streams[:, :, :, :3])
    i = t["i"]
    t.update(
        quiet=~own[a, i].any(1),
        recorded=recorded[a],
        fatal=saw_kill[a, i],
        actual=sourced[a, i],
        post_source=post_source[a, i],
        post_other=post_other[a, i],
        post_quiet=post_quiet[a, i],
        preclear=preclear[a, i],
        presilent=presilent[a, i],
        delta=clock[a] - death[a],
        selfdeath=fall[r[a], i] - clock[a],
    )
    return {k: v[a, i] for k, v in dict(all=streams, **masks).items()}


def data(d):
    t, x, shots, heard, y = prepare(d)
    streams = emission(d, t, heard)
    a = t["a"]
    idx = np.arange(len(a))
    peer = np.where(a == np.roll(a, -1), idx + 1, np.searchsorted(a, a))
    assert (a[peer] == a).all()
    m, layouts = design(d, t, x, shots, heard)
    delta = t["delta"]
    near = t["near"]
    visible = t["open"]
    age8 = delta == 8
    blocks = {"base": m[:, layouts["team"]]}
    # Account for immediate lethal injury, age and lag-related interactions.
    blocks["timing"] = np.c_[
        np.eye(8)[delta - 1],
        age8 * near,
        age8 * visible,
        t["age"] == 8,
        near * (t["age"] == 8),
        visible * (t["age"] == 8),
    ]
    # Flexible range and geometry terms, spotting only the ally marker.
    bands = np.exp(-(((t["gap"][:, None] - np.arange(200, 3200, 250)) / 220) ** 2))
    blocks["distance"] = np.c_[bands, bands * age8[:, None], bands * visible[:, None]]
    t.update(motion=np.linalg.norm(x[a, 2, t["i"], :3] - x[a, 1, t["i"], :3], axis=1))

    def pool(v):
        return np.bincount(a, v)[a]

    specs = dict(geometry="base", baseline="base timing distance")
    for key, h in streams.items():
        stem = key + "_"
        foot, loud = h[:, :, 0].T
        previous = h[:, :, 1:5]
        quiet = ~previous.any((1, 2))
        still = ~previous.any(2)
        hp = previous.sum(2)
        t[stem + "silent"] = still[:, 1]
        t[stem + "newgun"] = loud & still[:, 1]
        t[stem + "newstep"] = foot & still[:, 0]
        t[stem + "gun"] = loud
        t[stem + "quiet"] = quiet
        t[stem + "changed"] = loud != loud[peer]
        t[stem + "group"] = pool(loud)

        def z(name, val, stem=stem):
            blocks[stem + name] = val
            return " " + stem + name

        pre = specs["baseline"] + z(
            "history",
            np.c_[
                previous[:, :, 0],
                hp,
                still,
                quiet,
                h[:, :, 5:].sum(2),
                hp * near[:, None],
                hp * visible[:, None],
                pool(hp[:, 0]),
                pool(hp[:, 1]),
            ],
        )
        group = pre + z(
            "total",
            np.c_[
                pool(foot),
                pool(loud),
                pool(foot) * near,
                pool(loud) * near,
                pool(foot * still[:, 0]),
                pool(loud * still[:, 1]),
            ],
        )

        def response(v, k, still=still, quiet=quiet):
            return np.c_[v, v * near, v * visible, v * age8, v * t["ready"], v * still[:, k], v * quiet]

        step = z("step", response(foot, 0))
        gun = z("gun", response(loud, 1))
        specs[key] = group + step + gun
        specs[stem + "plain"] = group + step + z("plain", response(loud, 1)[:, :5])
        specs[stem + "pool"] = group
        specs[stem + "step"] = group + step
        specs[stem + "gun"] = group + gun
        anygun = pool(loud) > 0
        certain = z("shared", response(anygun, 1))
        specs[stem + "shared"] = group + step + certain
        specs[stem + "extra"] = group + step + certain + gun
        if key in ["all", "bin"]:
            specs[stem + "proxy"] = group + step + z("proxy", response(anygun & (t["gap"] <= 2000), 1))
        specs[stem + "wrong"] = group + step + z("swap", response(loud[peer], 1))
        specs[stem + "lag"] = group + step + z("lag", response(h[:, 1, 5], 1))
        specs[stem + "prior"] = pre
    # Keep the same acoustic blocks and remove other information in
    # matched alternatives to distinguish actor movement and age.
    support = layouts["team"][len(layouts["path"]) :]
    blocks["static"] = m[:, np.r_[layouts["nav"], support]]
    blocks["peer"] = m[:, np.r_[layouts["wrong"][: len(layouts["path"])], support]]
    for k in ["all", "bin"]:
        specs[k + "_static"] = specs[k].replace("base ", "static ")
        specs[k + "_peer"] = specs[k].replace("base ", "peer ")
        specs[k + "_no_age"] = specs[k].replace("timing ", "")
        specs[k + "_simple_range"] = specs[k].replace("distance ", "")
    y.update(dead=t["selfdeath"] <= 128, fire_live=y["shot"] & (t["selfdeath"] > 128), early_shot=t["fire"] < 64)
    # No earlier exchange of HP by firearm and no earlier shot.
    y["early_dead"] = t["selfdeath"] < 64
    y["late_dead"] = (t["selfdeath"] >= 64) & (t["selfdeath"] <= 128)
    y["clean_shot"] = y["late_shot"] & (t["contact"] >= 64)
    y["kept_trade"] = y["any_trade"] & (t["selfdeath"] > t["wait"] + 128)
    assert np.array_equal(y["durable"], y["kept_trade"] & y["late"])
    sel = t["quiet"]
    assert not t["active"][sel].any()
    features, forms = matrix({k: v[sel] for k, v in blocks.items()}, specs)
    return {k: v[sel] for k, v in t.items()}, features, forms, {k: v[sel] for k, v in y.items()}


def pairs(t, flag, sel):
    """Within the same death, one closest pair per arm comparison."""
    a = t["a"]
    starts = np.searchsorted(a, a)
    peers = starts[:, None] + np.arange(4)
    valid = peers < np.searchsorted(a, a, "right")[:, None]
    i, j = np.where(valid)
    j = peers[i, j]
    ok = sel[i] & sel[j] & flag[i] & ~flag[j]
    i, j = i[ok], j[ok]

    def difference(k):
        return np.abs(t[k][i] - t[k][j])

    # Proximity and recent speed calipers, plus exact line and readiness.
    sep = difference("gap") / 350 + difference("route") / 500 + difference("motion") / 24
    accept = (t["ready"][i] == t["ready"][j]) & (t["open"][i] == t["open"][j]) & (sep <= 2)
    ix = np.flatnonzero(accept)
    order = ix[np.lexsort((j[ix], i[ix], sep[ix], a[i[ix]]))]
    at = order[np.unique(a[i[order]], return_index=True)[1]]
    return i[at], j[at]


def score(d, t, y, split, p, rows):
    r = t["r"]
    checks = ("all", "tick", "bin", "post", "pre", "wide")
    primary = ("shot", "dead", "early_duel", "late_duel", "durable")
    extra = (
        "early_shot",
        "late_shot",
        "clean_shot",
        "fire_live",
        "early_dead",
        "late_dead",
        "kept_trade",
        "any_trade",
        "win",
        "clean",
    )
    strict = split == "strict"
    scopes = {"all": t["quiet"]}
    if strict:
        scopes.update(age8=t["delta"] == 8, earlier=t["delta"] < 8, near=t["gap"] <= 500, far=t["gap"] > 500)
    for scope, sel in scopes.items():
        stats = bootstrap(d, r[sel])
        for mode in checks:
            if (not strict or scope != "all") and mode not in ("all", "bin"):
                continue
            for label in primary + (extra if strict and scope == "all" and mode in ("all", "bin") else ()):
                if scope != "all" and label not in ("shot", "early_duel", "dead"):
                    continue
                refs = ["pool", "shared"]
                if strict and scope == "all":
                    refs += ["wrong", "step", "gun", "lag"]
                    if label in primary:
                        refs += ["plain", "prior"]
                        if mode in ("all", "bin"):
                            refs += ["proxy", "static", "peer", "no_age", "simple_range"]
                tests = [(mode, mode + "_" + ref) for ref in refs]
                if strict and scope == "all" and label in primary:
                    tests.append((mode + "_extra", mode + "_shared"))
                    tests.append((mode, "baseline"))
                    if mode != "all":
                        tests.append(("all", mode))
                z = y[label][sel]
                for key, ref in tests:
                    q = p[key][label][sel]
                    a = (q - z) ** 2
                    b = (p[ref][label][sel] - z) ** 2
                    rows.append(
                        dict(
                            test="score",
                            split=split,
                            scope=scope,
                            label=label,
                            model=key,
                            ref=ref,
                            n=len(a),
                            hits=z.sum(),
                            forecast=q.mean(),
                            rate=z.mean(),
                            brier=a.mean(),
                            baseline=b.mean(),
                            **stats(b - a),
                        )
                    )


def alerts(d, t, y, p, rows):
    r = t["r"]
    for key in ["all", "all_pool", "bin", "bin_shared", "tick", "wide", "post"]:
        for label, lag, threshold in [
            ("shot", "fire", 0.50),
            ("late_shot", "fire", 0.20),
            ("early_duel", "delay", 0.30),
            ("dead", "selfdeath", 0.20),
            ("durable", "wait", 0.12),
        ]:
            risk = p[key][label]
            scopes = dict(all=t["quiet"])
            if key in ("all", "bin"):
                scopes.update(gun_onset=t[key + "_newgun"], step_onset=t[key + "_newstep"])
            if key in ("bin", "post"):
                scopes.update(preclear=t["preclear"] & t[key + "_gun"], presilent=t["presilent"] & t[key + "_gun"])
            for scope, sel in scopes.items():
                ix = first(r, t["clock"], risk, (risk >= threshold) & sel)
                if not len(ix):
                    continue
                h = ix[y[label][ix]]
                lead = t[lag][h]
                ci = bootstrap(d, r[ix])(y[label][ix].astype(float))
                rows.append(
                    dict(
                        test="call",
                        scope=scope,
                        label=label,
                        model=key,
                        n=len(ix),
                        rounds=len(np.unique(r[sel])),
                        hits=len(h),
                        false=len(ix) - len(h),
                        threshold=threshold,
                        rate=len(h) / len(ix),
                        forecast=risk[ix].mean(),
                        series=ci["series"],
                        low=ci["low"],
                        high=ci["high"],
                        lead_s=np.median(lead) / 64 if len(h) else None,
                        lead1=(lead >= 64).sum(),
                        trade=y["any_trade"][ix].sum(),
                        durable=y["durable"][ix].sum(),
                        death=y["dead"][ix].sum(),
                        win=y["win"][ix].sum(),
                    )
                )
                if key == "bin" and scope == "preclear" and label in ("shot", "dead"):
                    for k in np.r_[h[:1], h[lead >= 64][:1], ix[~y[label][ix]][:1]]:
                        print(
                            "example",
                            label,
                            r[k],
                            d.iloc[r[k]]["map"],
                            "tick",
                            t["clock"][k],
                            "slot",
                            t["i"][k],
                            "friend",
                            t["j"][k],
                            "route",
                            round(t["route"][k]),
                            "q",
                            round(risk[k], 3),
                            "lag",
                            t[lag][k] if y[label][k] else None,
                            "trade",
                            y["any_trade"][k],
                            "win",
                            y["win"][k],
                        )


def audit(d, t, y, rows):
    for key in ["all", "tick", "bin", "post", "pre", "wide"]:
        gun = t[key + "_gun"]
        step = t[key + "_newstep"]
        groups = dict(reported=gun, gun_onset=t[key + "_newgun"], step_onset=step)
        if key == "all":
            groups["fatal_tick"] = t["fatal"]
        if key in ("post", "bin"):
            groups.update(preclear=gun & t["preclear"], presilent=gun & t["presilent"])
        if key == "post":
            groups.update(
                before_quiet=gun & t["post_quiet"],
                same_only=gun & t["post_source"] & ~t["post_other"],
                different_only=gun & ~t["post_source"],
                mixed=gun & t["post_source"] & t["post_other"],
            )
        for scope, sel in groups.items():
            rows.append(
                dict(
                    test="exposure",
                    model=key,
                    scope=scope,
                    n=sel.sum(),
                    rounds=len(np.unique(t["r"][sel])),
                    age8=(t["delta"][sel] == 8).sum(),
                    recorded=t["recorded"][sel].sum(),
                    post_source=t["post_source"][sel].sum(),
                    post_other=t["post_other"][sel].sum(),
                    shot=y["shot"][sel].sum(),
                    early=y["early_duel"][sel].sum(),
                    late=y["late_duel"][sel].sum(),
                    death=y["dead"][sel].sum(),
                    trade=y["any_trade"][sel].sum(),
                    durable=y["durable"][sel].sum(),
                    win=y["win"][sel].sum(),
                )
            )
        if key not in ("all", "bin", "post"):
            continue
        for scope, sel in dict(all=t["quiet"], onset=t[key + "_silent"]).items():
            i, j = pairs(t, gun, sel)
            if not len(i):
                continue
            ci = bootstrap(d, t["r"][i])
            for label in ["shot", "early_duel", "dead", "durable"]:
                z = y[label]
                rows.append(
                    dict(
                        test="pair",
                        model=key,
                        scope=scope,
                        label=label,
                        n=len(i),
                        hits=z[i].sum(),
                        control=z[j].sum(),
                        distance=t["gap"][i].mean(),
                        other_gap=t["gap"][j].mean(),
                        **ci(z[i].astype(float) - z[j]),
                    )
                )


def main():
    d = development()[0]
    t, x, forms, y = data(d)
    rows = []
    print("quiet helpers, deaths, rounds", len(x), len(np.unique(t["a"])), len(np.unique(t["r"])), flush=True)
    for split, p in forecast(d, t, x, forms, y):
        score(d, t, y, split, p, rows)
        if split == "strict":
            alerts(d, t, y, p, rows)
            audit(d, t, y, rows)
    pd.DataFrame(rows).to_csv(OUT / "nectarview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
