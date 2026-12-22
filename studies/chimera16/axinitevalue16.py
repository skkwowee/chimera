"""Axinite. Value of delayed, buffered friendly gun reports at wounds.

Primary strict impact injured-side win Brier compares Memory with Count.
Zirconolite pricing, controls and sampling, with no inferred future
shooter pose. The injured player retains their own impact sectors.
Each other live teammate dispatches an anonymous message 16 ticks
before the current decision, with the latest nonempty eight-tick
bin out of three. Count has message presence weighted by helper
distance and freshness. Memory adds angular agreement with helpers'
current aim. At impact the dispatch spans wound -39 through -16
inclusive. At +16 it spans -23 through zero, at +32 it spans -7
through +16. A response therefore need not be caused by the wound.

All ages retain current friendly telemetry, public events and common
estimates of screen and sound. The standard comparison only delays
the additional bearings. Clean is a separate strict refit removing
all pooled enemy gun indicators from the original forecasting model
before adding delayed bearings. It still assumes instantaneous friendly
telemetry, anonymous screen flags and step proxies. All_late also
delays the victim reports. No evidence anyone actually heard these.
The legacy Shared comparator has instant sectors at impact as in
Zirconolite. Local uses no remote packets in the added features.

Use 30-degree bins at dispatch yaw. Interpolate between samples no
later than that dispatch. Use a nominal 2000-unit radius. Other
friendly gunfire masks a listener's whole bin. Instant and Stale use
0 and 32 ticks of latency. Brief and Brief_count only use the newest
eight ticks. Spin rotates each message by random multiples of 30
degrees. Swap permutes peer world bearings to another living ally.
Frozen uses dispatch aim. Drop retains about half the messages with
one fixed seed. Report death of original shooter and victim at two
seconds or earlier round end as mechanism checks. Shots may be from
any opponent. No opposing slot identifier enters the forecasts.

Development only. Strict removes event, club and map overlap. Teams
allows common maps. Maps permits other maps of the same series.
Map_series removes them. First selects one earliest eligible injury
per entire round with ties in original order. Opening selects only
the first such clock within demo round one. Disjoint eliminates
rounds appearing in the +32 sample after prediction only. Unseen
requires no sampled enemy screen on the side at any of four times
in the last half second. Independently refitted ages and splits
overlap; only whole-series bootstrap intervals conditional on the
forecasts. Positive gain favors the model.
"""

import numpy as np
import pandas as pd
from ilmenitevalue16 import OUT, build, dataset, first, intervals
from onyxvalue16 import arrays, observations
from peridotvalue16 import paths
from tourmalinitevalue16 import access
from zirconolitevalue16 import cues, project


def packets(t, data, age):
    _, _, _, raw = data
    with np.load(OUT / "refugegrid-local.npz") as a:
        loc = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k] for k in ("r", "tick", "v")])
        )
        assert loc.min() >= 0
        last = a["off"].searchsorted(age, side="right")
        off = a["off"][:last]
        pose = a["x"][loc, :last, :, :6]
    assert off[-1] == age
    fire = raw[(raw[:, 4] == 1) & (raw[:, 5] == 2) & (raw[:, 2] >= 0)]
    lo, hi = np.searchsorted(fire[:, 0], [t["r"], t["r"] + 1])
    size = hi - lo
    i = np.arange(len(size))
    u = np.repeat(i, size)
    k = np.arange(len(u)) + (lo - size.cumsum() + size)[u]
    lag = fire[k, 1] - t["tick"][u]
    take = (lag >= age - 55) & (lag <= age)
    u, lag, src = u[take], lag[take], fire[k[take], 2]
    b = off.searchsorted(lag)
    a = b - 1
    w = ((lag - off[a]) / (off[b] - off[a]))[:, None, None]
    x = pose[u, a, :, :3] * (1 - w) + pose[u, b, :, :3] * w
    delta = x[np.arange(len(u)), src, None] - x
    inside = (np.linalg.norm(delta, axis=2) <= 2000) & (np.arange(10) != src[:, None])
    rival = src // 5 != t["side"][u]

    def packet(delay):
        end = age - delay
        d = off.searchsorted(end)
        assert off[d] == end
        # Relative angles are re-expressed in dispatch frame.
        yaw = pose[:, d, :, 3]
        buffer = np.zeros((*yaw.shape, 12), bool)
        stamp = np.full(yaw.shape, 3)
        for j in range(3):
            sel = (lag <= end - 8 * j) & (lag > end - 8 * (j + 1))
            event, who = np.where(inside & sel[:, None])
            assert (off[b[event]] <= end).all()
            row = u[event]
            masked = np.zeros(yaw.shape, bool)
            friendly = ~rival[event]
            masked[row[friendly], who[friendly]] = True
            ok = (~masked[row, who]) & (stamp[row, who] == 3)
            event, row, who = event[ok], row[ok], who[ok]
            bearing = np.degrees(np.arctan2(delta[event, who, 1], delta[event, who, 0]))
            slot = ((bearing - yaw[row, who] + 15) // 30).astype(int) % 12
            buffer[row, who, slot] = True
            stamp[row, who] = j
        assert np.array_equal(buffer.any(2), stamp < 3)
        return buffer, stamp, yaw

    g = t["g"]
    person = t["person"]
    v = t["v"]
    current = pose[:, -1, :, 3]
    np.testing.assert_allclose(current[g, person], t["track"][:, -1, 3])
    np.testing.assert_allclose(current[i, v], t["injured"][:, -1, 3])
    near = np.exp(-np.linalg.norm(t["track"][:, -1, :3] - t["injured"][g, -1, :3], axis=1) / 700)

    def pool(z):
        return np.add.reduceat(z, t["begin"])

    base = cues(data, t, age)
    # Count columns 2,3 also encode peer data in Zirconolite.
    own = base["personal"][:, [0, 1, 4, 5, 6]]
    out = dict(shared=base["shared"], local=own)
    rng = np.random.default_rng(175)
    spin = rng.integers(0, 12, len(g)) * 30
    keep = rng.random(len(g)) < 0.5

    def agreement(hit, heading):
        cos = np.cos(np.deg2rad(heading))
        return (cos * hit).sum(1) / hit.sum(1).clip(1), (np.exp((cos - 1) * 5) * hit).max(1)

    def features(z, option):
        message, clock, yaw = z
        local = own
        if option == "all_late":
            p = message[i, v]
            u, f = agreement(p, np.arange(12) * 30 + (yaw[i, v] - current[i, v])[:, None])
            local = np.c_[p.any(1), p.sum(1) > 1, u, f, u * (t["injured"][:, 2, 5] < 45)]
        ids = t["wrong"] if option == "swap" else np.arange(len(g))
        bins = message[g, person][ids]
        when = clock[g, person][ids]
        if option == "brief":
            bins = bins & (when[:, None] == 0)
        if option == "drop":
            bins = bins & keep[:, None]
        world = yaw[g, person][ids]
        if option == "spin":
            world = world + spin
        listener = (yaw if option == "frozen" else current)[g, person]
        a, b = agreement(bins, np.arange(12) * 30 + (world - listener)[:, None])
        heard = bins.any(1)
        count = np.c_[local, pool(heard), pool(near * heard), pool(heard * when)]
        full = np.c_[count, pool(a), pool(b * near), np.maximum.reduceat(b, t["begin"]), local[:, 2] * pool(b * near)]
        return count, full

    z = packet(16)
    out["count"], out["memory"] = features(z, "memory")
    out["brief_count"], out["brief"] = features(z, "brief")
    for option in ("spin", "swap", "frozen", "drop", "all_late"):
        out[option] = features(z, option)[1]
    for name, d in [("instant", 0), ("stale", 32)]:
        out[name + "_count"], out[name] = features(packet(d), name)
    print(
        "reports",
        age,
        len(i),
        (out["count"][:, 5] > 0).sum(),
        (out["brief_count"][:, 5] > 0).sum(),
        (out["count"][:, 7] > 0).sum(),
        flush=True,
    )
    return out


def score(age, s, t, scope, idx, bank, rows, task, target_labels):
    table = t["frame"].iloc[idx].reset_index(drop=True)
    y = target_labels[idx].astype(float)
    w = np.ones(len(idx))
    if scope == "equal_round":
        _, inv, n = np.unique(t["r"][idx], return_inverse=True, return_counts=True)
        w = 1 / n[inv]
    w = w / w.sum()

    pairs = [("count", "memory"), ("base", "memory")]
    if scope == "all":
        pairs.extend(
            [
                (k, "memory")
                for k in ("brief", "local", "spin", "swap", "frozen", "drop", "all_late", "instant", "shared", "stale")
            ]
        )
        pairs.extend([(k + "_count", k) for k in ("instant", "brief", "stale")])
        pairs.extend([("base", "local"), ("base", "all_late")])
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
                task=task,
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

        one = first(t["r"], t["tick"], idx * 0, n > 0)
        assert len(np.unique(t["r"])) == len(one)
        extra = access(t, data[0], age)["reach"]
        report = packets(t, data, age)
        obs = observations(t, age)
        masks = dict(
            all=idx,
            first=one,
            opening=one[t["frame"]["round"].to_numpy()[one] == 1],
            equal_round=idx,
            received=idx[report["count"][:, 5] > 0],
            unseen=idx[~obs["strips"].any((1, 2, 3))],
        )
        if age < 32:
            masks.update(disjoint=idx[~np.isin(t["r"], grid[32]["r"])])
        trials = dict(t["folds"])
        trials["clean"] = trials["strict"]
        for s, folds in trials.items():
            # Drop the last 16 sound columns (enemy gun note summary)
            # from all clocks before fitting the separate clean model.
            current = z if s != "clean" else (*z[:2], z[2][:, :-16], *z[3:])
            output = {}
            cover = np.zeros(len(series), int)
            for train, test in folds:
                tr, te = train[t["group"]], test[t["group"]]
                assert not np.any(tr & te)
                if s != "maps":
                    assert not np.intersect1d(series[tr], series[te]).size
                cover[te] += 1
                preds = project(current, tr, te, seq, extra, report)
                for key, val in preds.items():
                    output.setdefault(key, np.zeros(len(te)))[te] = val
            assert (cover == 1).all()
            for task, prefix, target in [
                ("win", "", z[-1]),
                ("injured", "victim_", z[4][:, 0]),
                ("attacker", "opponent_", z[4][:, 1]),
            ]:
                bank = {key: output[prefix + key] for key in ["base", *report]}
                losses = {k: round(float(np.mean((v - target) ** 2)), 8) for k, v in bank.items()}
                if task == "win":
                    print(age, s, task, losses, flush=True)
                if s == "strict" and task == "win":
                    assert abs(losses["shared"] - {0: 0.164097846, 16: 0.161833125, 32: 0.163877563}[age]) < 1e-6
                    for sign in (-1, 1):
                        h = np.argmax(sign * (bank["memory"] - bank["count"]))
                        print(
                            "example",
                            t["frame"].iloc[h]["map"],
                            t["frame"].iloc[h]["round"],
                            t["r"][h],
                            t["tick"][h],
                            t["v"][h],
                            report["memory"][h].round(2),
                            bank["count"][h],
                            bank["memory"][h],
                            target[h],
                            z[4][h],
                            flush=True,
                        )
                for scope, ix in masks.items():
                    if (
                        scope == "all"
                        or (s in ("strict", "clean") and scope in ("first", "unseen", "received"))
                        or (s == "strict" and task == "win")
                    ):
                        score(age, s, t, scope, ix, bank, rows, task, target)
    pd.DataFrame(rows).to_csv(OUT / "axinitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
