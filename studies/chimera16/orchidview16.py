"""Orchid. After a teammate dies, is a quiet helper hit before firing?

Development-only Nectar sample. The helper was silent for the preceding
second. Forecast at the first 8-tick sample strictly after a teammate
dies to opposing gunfire. The killer is publicly alive. No requirement
on future activity, survival or opportunity. Primary label is opposing
firearm HP damage before the helper's first discharge in 128 ticks or to
round end, whichever comes first. A same-tick shot fails the strict test.

Primary contrast adds anonymous directional reports and competing bearings
to Nectar and matched event totals. Simulated bearings summarize nearby
demo emissions, never actual hearing. Only the public roster, friendly
telemetry, map and anonymous acoustic proxies enter predictors. No enemy
identity, gaze, weapon, exact position or known presence as a source.
Source and later victim identities are used only to score outcomes.
"""

import numpy as np
import pandas as pd
from camelliaview16 import first
from cedarview16 import events
from dahliaview16 import forecast
from foxgloveview16 import matrix
from history16 import OUT, development
from nectarview16 import data
from refugegrid16 import read
from rotateroute16 import bootstrap


def reports(d, t, truth):
    z = read()
    ev, fall, killer, _ = events(d, z)
    a = t["a"]
    start, counts = np.unique(a, return_index=True, return_counts=True)[1:]
    n = len(a)
    r, i, clock, sample, death = [t[k] for k in ["r", "i", "clock", "e", "death"]]
    yaw = np.deg2rad(z["x"][sample, z["off"].searchsorted(t["age"]), i, 3])
    prior_yaw = np.deg2rad(z["x"][sample, z["off"].searchsorted(t["age"] - 16), i, 3])
    pos = z["x"][sample, z["off"].searchsorted(t["age"]), i, :3]
    prev = z["x"][sample, z["off"].searchsorted(t["age"] - 8), i, :3]
    marker = z["x"][sample, z["off"].searchsorted(np.where(t["death"] == t["tick"], -1, t["age"] - 8)), t["j"], :3]
    lag = np.full((n, 2), 999)
    assert np.all(t["fire"] > 0)
    # Candidate index, step/gun, 8-tick bin newest first, azimuth sector.
    angles = np.zeros((n, 2, 8, 8), np.uint8)
    masked = np.zeros((n, 2, 4, 8), np.uint8)
    ongoing = np.zeros_like(masked)
    frozen = np.zeros_like(masked)
    source_count = np.zeros(n, int)
    lo, hi = np.searchsorted(ev[:, 0], [r[start], r[start] + 1])
    for k, count, l, b in zip(start, counts, lo, hi, strict=True):
        ids = np.arange(k, k + count)
        helpers = i[ids]
        _, tick, src, dst, gun, kind, hp = ev[l:b].T
        age = clock[k] - tick
        emit = (src >= 0) & (age >= 0) & (age < 64) & (((kind == 2) & (gun == 1)) | (kind == 3))
        who = src[emit]
        loud = kind[emit] == 2
        bins = age[emit] // 8
        delta = tick[emit] - death[k]
        offset = t["age"][k] - age[emit]
        right = z["off"].searchsorted(offset)
        left = right - 1
        assert (left >= 0).all() and (z["off"][right] <= t["age"][k]).all()
        weight = ((offset - z["off"][left]) / (z["off"][right] - z["off"][left]))[:, None, None]
        frame = z["x"][sample[k]]
        xyz = frame[left, :, :3] * (1 - weight) + frame[right, :, :3] * weight
        v = xyz[np.arange(len(who)), who, None] - xyz[:, helpers]
        near = (np.linalg.norm(v, axis=-1) <= np.where(loud, 2000, 1100)[:, None]) & (who[:, None] != helpers)
        friend = who[:, None] // 5 == helpers // 5
        code = np.arange(count) + count * (bins[:, None] + 8 * loud[:, None])
        clear = np.bincount(code[near & friend], minlength=count * 16) == 0
        u, h = np.where(near & clear[code])
        side = np.arctan2(v[u, h, 1], v[u, h, 0]) - yaw[ids[h]]
        sector = np.rint(side * 4 / np.pi).astype(int) % 8
        token = (ids[h], loud[u].astype(int), bins[u], sector)
        np.add.at(angles, token, 1)
        # Bin removal uses the same 8-tick bins as Nectar. Ongoing
        # retains steps plus only reports strictly after the kill.
        fresh = bins[u] < 4
        earlier_side = side + yaw[ids[h]] - prior_yaw[ids[h]]
        old = np.rint(earlier_side * 4 / np.pi).astype(int) % 8
        np.add.at(frozen, (ids[h[fresh]], loud[u[fresh]].astype(int), bins[u[fresh]], old[fresh]), 1)
        keep = ~loud[u] | (bins[u] != (clock[k] - death[k]) // 8)
        for cube, flag in [(masked, keep), (ongoing, ~loud[u] | (delta[u] > 0))]:
            np.add.at(cube, tuple(idx[fresh & flag] for idx in token), 1)
        # Labels and source attribution only below.
        for idx, helper in enumerate(ids):
            source_count[helper] = len(np.unique(who[u[fresh & (h == idx)]]))
        killer_slot = killer[r[k], t["j"][k]]
        assert fall[r[k], killer_slot] > clock[k]
        future = (
            (age < 0)
            & (age >= -128)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
        )
        for idx, helper in zip(ids, helpers, strict=True):
            match = future & (dst == helper)
            np.minimum.at(lag[idx], (src[match] != killer_slot).astype(int), -age[match])
    np.testing.assert_array_equal(angles[:, 1, 0].any(1), t["all_gun"])
    np.testing.assert_array_equal(masked[:, 1, 0].any(1), t["bin_gun"])
    np.testing.assert_array_equal(ongoing[:, 1, 0].any(1), t["post_gun"])
    earlier = lag.min(1)
    target = earlier < t["fire"]
    other = target & (lag[:, 1] < lag[:, 0])
    same = target & (lag[:, 0] < lag[:, 1])
    tie = target & ~other & ~same
    assert np.all(t["fire"] <= 999)
    y = dict(
        hit=target,
        other=other,
        same=same,
        tie=tie,
        late=target & (earlier >= 64),
        late_other=other & (earlier >= 64),
        gun_first=t["fire"] < earlier,
        coincident=(earlier == t["fire"]) & (earlier <= 128),
        survive=target & ~truth["dead"],
        dead=truth["dead"],
        trade=truth["kept_trade"],
        win=truth["win"],
    )
    y.update(
        early_fire=y["gun_first"] & (t["fire"] < 64),
        late_fire=y["gun_first"] & (t["fire"] >= 64),
        firing=truth["shot"],
        safe_fire=y["gun_first"] & ~truth["dead"],
        exchanged=y["gun_first"] & (earlier <= 128),
        unhurt=y["gun_first"] & (earlier > 128),
    )
    assert np.array_equal(y["gun_first"], y["early_fire"] | y["late_fire"])
    t.update(lag=earlier, source_count=source_count)

    def bearing(v):
        return np.rint((np.arctan2(v[:, 1], v[:, 0]) - yaw) * 4 / np.pi).astype(int) % 8

    t.update(
        toward=bearing(marker - pos),
        motion_sector=bearing(pos - prev),
        moving=np.linalg.norm(pos[:, :2] - prev[:, :2], axis=1) > 3,
    )
    return dict(all=angles[:, :, :4], previous=angles[:, :, 4:], bin=masked, post=ongoing, frozen=frozen), y


def blocks(t, m, forms, cubes):
    n = len(m)
    a = t["a"]
    _, idx = np.unique(a, return_inverse=True)
    first_idx = np.searchsorted(idx, idx)
    peer = np.where(np.roll(idx, -1) == idx, np.arange(n) + 1, first_idx)
    assert (idx[peer] == idx).all()

    def average(v):
        scale = np.bincount(idx)[idx]
        return np.stack([np.bincount(idx, z)[idx] / scale for z in v.T], 1)

    def separation(u, v):
        dist = (np.asarray(u) - np.asarray(v)) % 8
        return np.minimum(dist, 8 - dist)

    wide = separation(np.arange(8)[:, None], np.arange(8)) >= 2

    def split(z):
        left, right = z.any(2).transpose(1, 0, 2)
        either = left | right

        def conflict(p, q):
            return ((p @ wide) & q).any(1)

        risk = conflict(either, either)
        return np.c_[
            risk,
            conflict(left, left),
            conflict(right, right),
            conflict(left, right),
            conflict(z[:, :, :2].any((1, 2)), z[:, :, 2:].any((1, 2))),
            either.sum(1) > 2,
            risk * t["near"],
            risk * t["open"],
            risk * t["ready"],
        ]

    def track(z):
        cone = np.arange(8)
        front = separation(cone, 0) <= 1
        rear = separation(cone, 0) >= 3
        parallel = separation(cone, t["toward"][:, None]) <= 1
        heading = (separation(cone, t["motion_sector"][:, None]) <= 1) & t["moving"][:, None]
        chunks = []
        for key in (0, 1):
            u = z[:, key].any(1)
            now = z[:, key, :2].any(1)
            facing = (u & front).any(1)
            blocked = (u & rear).any(1)
            aligned = (u & parallel).any(1)
            chunks.append(
                np.c_[
                    facing,
                    blocked,
                    aligned,
                    (u & heading).any(1),
                    (now & front).any(1),
                    (now & rear).any(1),
                    (now & parallel).any(1),
                    aligned * t["open"],
                    aligned * t["near"],
                    facing * t["near"],
                    blocked * t["near"],
                ]
            )
        return np.column_stack(chunks)

    def counts(z):
        cnt = z.sum(3).reshape(n, -1)
        total = cnt.sum(1)
        own = np.log1p(cnt)
        flags = cnt > 0
        return np.c_[
            own,
            flags,
            average(flags),
            total >= 2,
            total >= 4,
            np.log1p(total),
            z[:, 0].any((1, 2)) & z[:, 1].any((1, 2)),
            flags * t["near"][:, None],
            flags * t["open"][:, None],
        ]

    bins = separation(np.arange(8), t["toward"][:, None])
    base = m[:, forms["baseline"]]
    values = dict(base=base, orient=np.c_[bins <= 1, np.eye(8)[t["motion_sector"]] * t["moving"][:, None]])
    specs = dict(no_sound="base orient")
    rotate = np.random.default_rng(16).integers(1, 8, n)
    old = cubes["previous"]
    values["old"] = np.c_[track(old), split(old)]
    t.update(multi=split(cubes["all"])[:, 0].astype(bool), different=peer != np.arange(n))
    for key in ("all", "bin", "post"):
        cube = cubes[key]
        tag = key + "_"

        def add(name, z, tag=tag):
            values[tag + name] = z
            return " " + tag + name

        cnt = specs["no_sound"] + add("count", counts(cube))
        bearing = track(cube)
        spread = split(cube)
        direct = add("bearing", bearing)
        multi = add("spread", spread)
        specs[tag + "count"] = cnt
        specs[tag + "bearing"] = cnt + direct
        specs[tag + "spread"] = cnt + multi
        specs[key] = cnt + direct + multi
        both = np.c_[bearing, spread]
        specs[tag + "peer"] = cnt + add("peer", both[peer])
        specs[tag + "group"] = cnt + add("group", average(both))
        specs[tag + "old"] = cnt + " old"
        shifted = np.take_along_axis(cube, (np.arange(8) - rotate[:, None, None, None]) % 8, axis=3)
        specs[tag + "rotate"] = cnt + add("rotate", track(shifted)) + multi
        t[tag + "any"] = cube.any((1, 2, 3))
        t[tag + "number"] = cube.sum((1, 2, 3))
        t[tag + "split"] = spread[:, 0].astype(bool)
        t[tag + "cross"] = spread[:, 3].astype(bool)
        if key == "all":
            specs["frozen"] = cnt + add("old_heading", np.c_[track(cubes["frozen"]), split(cubes["frozen"])])
            specs["feet"] = cnt + add("feet", bearing[:, :11])
            specs["guns"] = cnt + add("guns", bearing[:, 11:])
    return matrix(values, specs)


def match(t, groups, strict):
    """One matched pair per ally death. Hold fixed live situation, pulse
    activity and coarse geometry. Pair exposure is simultaneous."""
    a = t["a"]
    ranged = t["all_number"] >= 2
    first0 = np.searchsorted(a, a)
    other = first0[:, None] + np.arange(4)
    i, k = np.where(other < np.searchsorted(a, a, "right")[:, None])
    j = other[i, k]
    valid = t["multi"][i] & ~t["multi"][j] & ranged[j]
    i, j = i[valid], j[valid]
    counts = groups["all"].sum((2, 3)).astype(float)

    def gap(field):
        return np.abs(t[field][i] - t[field][j])

    diff = np.abs(counts[i] - counts[j])
    cost = gap("gap") / 500 + gap("route") / 800 + gap("motion") / 30 + diff.sum(1) * 0.4
    ok = (t["open"][i] == t["open"][j]) & (t["ready"][i] == t["ready"][j]) & (cost < 3)
    if strict:
        ok &= ~diff.any(1)
    order = np.flatnonzero(ok)
    order = order[np.lexsort((j[order], i[order], cost[order], a[i[order]]))]
    take = order[np.unique(a[i[order]], return_index=True)[1]]
    return i[take], j[take]


def score(d, t, y, split, p, rows):
    r = t["r"]
    scopes = dict(all=r >= 0)
    if split == "strict":
        scopes.update(split=t["multi"], activity=t["all_number"] >= 2, near=t["gap"] < 500, prior_cover=~t["open"])
    for scope, keep in scopes.items():
        stats = bootstrap(d, r[keep])
        for label in (
            "hit",
            "other",
            "same",
            "late",
            "late_other",
            "dead",
            "gun_first",
            "trade",
            "win",
            "early_fire",
            "late_fire",
            "safe_fire",
            "exchanged",
            "unhurt",
            "firing",
        ):
            if scope != "all" and label not in ("hit", "other", "trade", "gun_first"):
                continue
            if split != "strict" and label not in (
                "hit",
                "other",
                "late",
                "trade",
                "gun_first",
                "early_fire",
                "late_fire",
            ):
                continue
            for name in ("all", "bin", "post"):
                if scope != "all" and name != "all":
                    continue
                refs = ["count", "bearing"]
                if split == "strict" and label not in ("exchanged", "unhurt", "firing", "safe_fire"):
                    refs += ["peer", "group", "old", "rotate", "spread"]
                methods = [(name, name + "_" + ref) for ref in refs]
                if split == "strict" and name == "all" and scope == "all":
                    methods.extend(
                        [
                            ("all", "no_sound"),
                            ("all", "feet"),
                            ("all", "guns"),
                            ("all_spread", "all_count"),
                            ("all", "frozen"),
                            ("all_bearing", "guns"),
                            ("all_bearing", "feet"),
                        ]
                    )
                for model, ref in methods:
                    q = p[model][label][keep]
                    z = y[label][keep]
                    v = (q - z) ** 2
                    b = (p[ref][label][keep] - z) ** 2
                    rows.append(
                        dict(
                            split=split,
                            test="score",
                            label=label,
                            scope=scope,
                            model=model,
                            ref=ref,
                            n=len(q),
                            hits=z.sum(),
                            rate=z.mean(),
                            pred=q.mean(),
                            brier=v.mean(),
                            baseline=b.mean(),
                            **stats(b - v),
                        )
                    )


def calls(d, t, y, p, rows):
    r = t["r"]
    for scope, mask in dict(all=r >= 0, multi=t["multi"]).items():
        for name in ["all", "all_count", "bin", "post"]:
            for key, threshold, clock in [
                ("hit", 0.15, "lag"),
                ("hit", 0.25, "lag"),
                ("other", 0.10, "lag"),
                ("late", 0.08, "lag"),
                ("gun_first", 0.5, "fire"),
                ("late_fire", 0.15, "fire"),
                ("safe_fire", 0.4, "fire"),
            ]:
                q = p[name][key]
                ix = first(r, t["clock"], q, mask & (q >= threshold))
                h = ix[y[key][ix]]
                if not len(ix):
                    continue
                lag = t[clock][h]
                stats = bootstrap(d, r[ix])(y[key][ix].astype(float))
                rows.append(
                    dict(
                        test="first",
                        scope=scope,
                        model=name,
                        label=key,
                        threshold=threshold,
                        n=len(ix),
                        rounds=len(np.unique(r[mask])),
                        hits=len(h),
                        false=len(ix) - len(h),
                        rate=len(h) / len(ix),
                        pred=q[ix].mean(),
                        low=stats["low"],
                        high=stats["high"],
                        series=stats["series"],
                        lead_s=np.median(lag) / 64 if len(lag) else None,
                        lead1=(lag >= 64).sum(),
                        hit_dead=y["dead"][h].sum(),
                        hit_trade=y["trade"][h].sum(),
                        hit_won=y["win"][h].sum(),
                        other=y["other"][ix].sum(),
                        same=y["same"][ix].sum(),
                    )
                )
                if scope == "multi" and name == "all" and ((key == "hit" and threshold == 0.15) or key == "gun_first"):
                    for j in np.r_[h[lag >= 64][:1], h[:1], ix[~y[key][ix]][:1]]:
                        print(
                            "case",
                            key,
                            r[j],
                            d.iloc[r[j]]["map"],
                            "slot",
                            t["i"][j],
                            "ally",
                            t["j"][j],
                            "clock",
                            t["clock"][j],
                            "route",
                            round(t["route"][j]),
                            "q",
                            round(q[j], 3),
                            "damage",
                            t["lag"][j],
                            "shot",
                            t["fire"][j],
                            "other",
                            y["other"][j],
                            "dead",
                            y["dead"][j],
                            "team",
                            y["win"][j],
                        )


def diagnostics(d, t, cubes, y, p, rows):
    r = t["r"]
    scopes = dict(
        all=r >= 0,
        no_pulse=~t["all_any"],
        single=t["all_number"] == 1,
        clustered=(t["all_number"] >= 2) & ~t["multi"],
        multi=t["multi"],
        cross=t["all_cross"],
        bin=t["bin_split"],
        post=t["post_split"],
    )
    for scope, m in scopes.items():
        rows.append(
            dict(
                test="observed",
                scope=scope,
                n=m.sum(),
                rounds=len(np.unique(r[m])),
                hits=y["hit"][m].sum(),
                rate=y["hit"][m].mean(),
                pred=p["all_count"]["hit"][m].mean(),
                several=(t["source_count"][m] > 1).sum(),
                other=y["other"][m].sum(),
                same=y["same"][m].sum(),
                tie=y["tie"][m].sum(),
                late=y["late"][m].sum(),
                dead=y["dead"][m].sum(),
                trade=y["trade"][m].sum(),
                won=y["win"][m].sum(),
                fire=y["gun_first"][m].sum(),
            )
        )
    for strict in (False, True):
        i, j = match(t, cubes, strict)
        if not len(i):
            continue
        ci = bootstrap(d, r[i])
        for label in ("hit", "other", "dead", "late", "trade", "gun_first"):
            v = y[label].astype(float)
            for adjustment in ("raw", "residual"):
                if adjustment == "residual":
                    v = v - p["all_count"][label]
                rows.append(
                    dict(
                        test="match",
                        label=label,
                        scope="exact" if strict else "caliper",
                        model=adjustment,
                        n=len(i),
                        hits=y[label][i].sum(),
                        control=y[label][j].sum(),
                        direct=t["gap"][i].mean(),
                        control_gap=t["gap"][j].mean(),
                        **ci(v[i] - v[j]),
                    )
                )


def main():
    d = development()[0]
    t, m, f, truth = data(d)
    cubes, y = reports(d, t, truth)
    x, forms = blocks(t, m, f, cubes)
    del m
    rows = []
    for split, p in forecast(d, t, x, forms, y):
        score(d, t, y, split, p, rows)
        if split == "strict":
            calls(d, t, y, p, rows)
            diagnostics(d, t, cubes, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "orchidview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
