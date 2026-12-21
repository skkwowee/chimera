"""Postplant death by the official round end, at fixed survivor landmarks.

Only as-of poses and the known plant marker/clock feed the forecasts. Verify
unknown-attacker damage and deaths against bomb_exploded. Keep early endings
as competing outcomes, including uneventful rounds. No buy/carryover inference.
Age -1 denotes the first all-CT withdrawal in fuseform16, not a fixed horizon.
Shared logistic models pool all clocks, while simple radial alternatives fit
separately at +38 and +40 s. Brier intervals cluster repeated players by series.
A call uses 0.20. Top picks one live player per round within each subgroup.
"""

import numpy as np
import pandas as pd
from fuseclock16 import rounds
from fusekit16 import DemoParser, schedule, sources
from gapdouble16 import setup
from gaplanehold16 import transfer
from gaprecovery16 import geometry
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

AGES = np.array([10, 20, 30, 35, 38, 40])
FILE = OUT / "fuseblast-local.npz"


def extract(d):
    folder = OUT / "fuseblast_local"
    folder.mkdir(exist_ok=True)
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    blocks = []
    for path, name in sources():
        if name not in groups:
            continue
        key = name.replace("/", "_")
        f = folder / (key + ".npz")
        if not f.exists():
            r, start, plant = schedule(d, groups[name], key)
            stop = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"][d["round"].to_numpy()[r] - 1, 1]
            i, j = np.where(plant[:, None] + 64 * AGES < stop[:, None])
            tick = plant[i] + 64 * AGES[j]
            times = tick[:, None] - np.array([128, 64, 0])
            parser = DemoParser(str(path))
            cols = ["X", "Y", "Z", "health", "armor_value", "is_defusing", "has_defuser", "is_bomb_planted"]
            z = parser.parse_ticks(["team_num", *cols], ticks=np.unique(np.r_[start, times.ravel()]).tolist())
            z = z[z.team_num.isin([2, 3])].set_index(["tick", "steamid"])
            ids = []
            for s in start:
                w = z.loc[s]
                teams = [sorted(w.index[(w.team_num == t) & (w.health > 0)]) for t in (2, 3)]
                assert list(map(len, teams)) == [5, 5]
                ids.append(teams[0] + teams[1])
            idx = pd.MultiIndex.from_arrays(
                [np.repeat(times.ravel(), 10), np.broadcast_to(np.array(ids)[i, None], (*times.shape, 10)).ravel()]
            )
            x = z.reindex(idx)[cols].fillna(0).to_numpy("f").reshape(-1, 3, 10, len(cols))
            ev = dict(parser.parse_events(["bomb_exploded"]))
            exploded = np.zeros(len(r), int)
            if "bomb_exploded" in ev:
                for t in ev["bomb_exploded"].tick:
                    q = (plant < t) & (stop >= t)
                    exploded[q] = t - plant[q]
            tmp = f.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, r=r[i], age=AGES[j], x=x, blasts=np.c_[r, exploded])
            tmp.replace(f)
            if len(blocks) % 10 == 0:
                print(name, len(blocks), flush=True)
        with np.load(f) as z:
            blocks.append(dict(z))
    assert len(blocks) == len(groups)
    data = {k: np.concatenate([v[k] for v in blocks]) for k in blocks[0]}
    with np.load(OUT / "fuseclock-local.npz") as clock:
        loc = np.searchsorted(clock["r"], data["r"])
        np.testing.assert_array_equal(clock["r"][loc], data["r"])
        data["bomb"] = clock["bomb"][loc]
    data["line"], data["route"], _ = geometry(d, data["r"], data["x"][..., :3], data["bomb"])
    np.savez_compressed(FILE, **data)


def design(d):
    with np.load(FILE) as z:
        r, age, x, bomb, line, route, explosions = [z[k] for k in ("r", "age", "x", "bomb", "line", "route", "blasts")]
    with np.load(OUT / "fuseclock-local.npz") as clock:
        order = np.argsort(explosions[:, 0])
        np.testing.assert_array_equal(explosions[order, 0], clock["r"])
        np.testing.assert_array_equal(explosions[order, 1], np.where(clock["end"] == 2624, 2624, 0))
    blast = np.zeros(len(d), int)
    blast[explosions[:, 0]] = explosions[:, 1]
    a, t, i, j, gun, death = np.load(OUT / "fusecover-events-local.npz")["events"].T
    assert (j >= 0).all()
    hit = (blast[a] == t) & (i < 0) & (gun == 0)
    # Damage from an unidentified source outside the explosion tick is excluded.
    labels = {}
    for key, event in dict(
        harm=hit & (death == 0),
        blast=hit & (death == 1),
        gun=(gun == 1) & (death == 1),
        other=(gun == 0) & (death == 1) & ~hit,
    ).items():
        bag = np.zeros((len(d), 10), int)
        np.maximum.at(bag, (a[event], j[event]), t[event])
        labels[key] = bag[r] > age[:, None] * 64
        print(key, event.sum(), len(np.unique(a[event])))
    assert np.all(~labels["blast"] | labels["harm"])
    # No timing from the outcome is an input. The clock to expected detonation
    # uses the same fixed 41 s constant even when a round ends earlier.
    live = x[:, -1, :, 3] > 0
    assert not np.any((labels["gun"] | labels["blast"] | labels["harm"]) & ~live)
    assert (x[:, -1, :, 7].max(1) > 0).all()
    u, v = np.where(live)
    y = {k: z[u, v] for k, z in labels.items()}
    y["any"] = y["blast"] | y["gun"] | y["other"]
    state = x[u, :, v]
    assert (state[:, :, 3] > 0).all()
    hp, armor, tap, kit = state[:, -1, 3:7].T
    ct = v >= 5
    t_left = 41 - age[u]
    peers = live[u] & ((np.arange(10) >= 5) == ct[:, None])
    rivals = live[u] & ~peers
    pos = state[..., :3] - bomb[u, None]
    nearest = np.where(rivals, np.linalg.norm(x[u, -1, :, :3] - state[:, -1, None, :3], axis=2), np.inf).min(1)
    close = np.exp(-nearest / 750)
    dist = line[u, -1, v]
    nav = route[u, -1, v]
    z = pos[:, -1, 2]
    basic = np.c_[
        ct, t_left, np.log(t_left), hp, np.log(hp), armor, armor > 0, tap, kit, peers.sum(1), rivals.sum(1), close
    ]
    flat = np.linalg.norm(pos[:, -1, :2], axis=1)

    def radial(q):
        s = q.clip(max=2600) / 1000
        return np.c_[s, s * s, s / t_left, s * np.exp(-t_left / 5)]

    now = np.c_[basic, radial(dist)]
    geo = np.c_[now, abs(z), nav.clip(max=4500) - dist, dist - flat]
    step = pos[:, -1] - pos[:, -2]
    speed = np.linalg.norm(step, axis=1)

    def motion(delta):
        toward = np.linalg.norm(pos[:, -1] + delta, axis=1) - dist
        projected = np.linalg.norm(pos[:, -1] + delta * np.minimum(t_left[:, None], 4), axis=1)
        return np.c_[geo, speed, toward, toward / t_left, radial(projected)]

    features = dict(
        state=basic,
        planar=np.c_[basic, radial(flat)],
        distance=now,
        geometry=geo,
        forward=motion(step),
        reverse=motion(-step),
        lag=motion(pos[:, 1] - pos[:, 0]),
    )
    # At the two final landmarks fit low-dimensional radial models separately.
    # Effective HP assumes 50% armor reduction until the armor budget runs out.
    effective = hp + np.minimum(hp, 2 * armor)

    def radius(delta):
        length = np.linalg.norm(pos[:, -1] + delta * t_left[:, None], axis=1).clip(max=2400)
        return (length / 1000) ** 2

    for label, delta in dict(
        hold=0, project=step, backward=-step, prior=pos[:, 1] - pos[:, 0], half=0.5 * step
    ).items():
        features[label] = np.c_[np.log(effective), radius(delta)]
    # Exact preceding one-eighth second avoids averaging over a turn.
    brief = np.zeros_like(step)
    late = age[u] >= 38
    seen = np.zeros(len(u), bool)
    for row, _, _, states, _ in rounds(d):
        for a0 in (38, 40):
            loc = np.flatnonzero(late & (r[u] == row) & (age[u] == a0))
            if not len(loc):
                continue
            slots = v[loc]
            np.testing.assert_allclose(states[64 * a0, slots, 2:5], state[loc, -1, :3], atol=0.01)
            prev = states[64 * a0 - 8, slots]
            assert (prev[:, 0] > 0).all()
            brief[loc] = (state[loc, -1, :3] - prev[:, 2:5]) * 8
            seen[loc] = True
    np.testing.assert_array_equal(seen, late)
    features["brief"] = np.c_[np.log(effective), radius(brief)]
    features["range_only"] = np.c_[radius(0)]
    features["health_only"] = np.c_[np.log(hp), radius(0)]
    features["planar_hold"] = np.c_[np.log(effective), (flat.clip(max=2400) / 1000) ** 2]
    features["unarmored"] = np.c_[np.log(hp), radius(step)]
    features["heightless"] = np.c_[
        np.log(effective),
        np.minimum(2.4, np.linalg.norm(pos[:, -1, :2] + step[:, :2] * t_left[:, None], axis=1) / 1000) ** 2,
    ]
    return r[u], age[u], v, y, features, dist, speed


def run():
    d = development()[0]
    n = len(load_forecasts()[0])
    if not FILE.exists():
        extract(d)
    r, age, j, y, x, dist, speed = design(d)
    late = dict(
        hold="distance",
        project="hold",
        brief="hold",
        range_only="hold",
        health_only="hold",
        planar_hold="hold",
        backward="hold",
        prior="hold",
        half="hold",
        unarmored="project",
        heightless="project",
    )
    rows = []
    retreat = np.full(len(d), 100)
    with np.load(OUT / "fuseform-flags-local.npz") as z:
        retreat[z["r"][z["marked"]]] = z["age"][z["marked"]]
    # Attribution at first uninjured withdrawal, including the +3/+5 clocks.
    with np.load(OUT / "fusepulse-local.npz") as z:
        at = z["age"] == retreat[z["r"]]
        row, slot = np.where(z["live"] & at[:, None])
        rr = z["r"][row]
    assert len(np.unique(rr)) == (retreat < 100).sum()
    a, t, i, jj, g, dead = np.load(OUT / "fusecover-events-local.npz")["events"].T
    later = t > retreat[a] * 64
    for name, mask in [("core", rr < n), ("extra", rr >= n)]:
        for side in ("T", "CT"):
            selected = mask & ((slot >= 5) == (side == "CT"))
            for key, event in dict(
                gun=(g > 0) & (dead == 1),
                blast=(i < 0) & (t == 2624) & (dead == 1),
                harm=(i < 0) & (t == 2624) & (dead == 0),
                any=dead > 0,
            ).items():
                event = event & later
                match = np.isin(10 * rr[selected] + slot[selected], 10 * a[event] + jj[event])
                rows.append(
                    dict(
                        split=name,
                        age=-1,
                        side=side,
                        label=key,
                        model="at_first_retreat",
                        n=selected.sum(),
                        rounds=len(np.unique(rr[selected])),
                        events=match.sum(),
                        affected=len(np.unique(rr[selected][match])),
                    )
                )
    for split in ("teams", "maps", "extra"):
        held = (r >= n) if split == "extra" else (r < n)
        pred = {}
        trials = list(transfer(d, n) if split == "extra" else folds(d, split == "maps"))
        for _, _, train, test in trials:
            a = np.flatnonzero(np.isin(r, train))
            b = np.flatnonzero(np.isin(r, test))
            if not len(b):
                continue
            assert set(d.series.iloc[r[a]]).isdisjoint(d.series.iloc[r[b]])
            for model, values in x.items():
                if model in late:
                    p = pred.setdefault(("blast", model), np.full(len(r), np.nan))
                    for period in [38, 40]:
                        train_late = a[age[a] == period]
                        test_late = b[age[b] == period]
                        if not len(test_late):
                            continue
                        assert np.isnan(p[test_late]).all()
                        estimator = LogisticRegression(C=10, max_iter=200)
                        p[test_late] = estimator.fit(values[train_late], y["blast"][train_late]).predict_proba(
                            values[test_late]
                        )[:, 1]
                    continue
                scale = StandardScaler().fit(values[a])
                xa = scale.transform(values[a]).clip(-6, 6)
                xb = scale.transform(values[b]).clip(-6, 6)
                for key in ["blast", "harm", "gun", "any"]:
                    if key != "blast" and model not in ("state", "distance", "forward"):
                        continue
                    p = pred.setdefault((key, model), np.full(len(r), np.nan))
                    assert np.isnan(p[b]).all()
                    p[b] = LogisticRegression(C=0.3, max_iter=200).fit(xa, y[key][a]).predict_proba(xb)[:, 1]
        np.savez_compressed(
            OUT / f"fuseblast-{split}-local.npz",
            r=r[held],
            age=age[held],
            j=j[held],
            dist=dist[held],
            speed=speed[held],
            withdrawn=retreat[r[held]] <= age[held],
            **{k: q[held] for k, q in y.items()},
            **{k + "_" + m: q[held] for (k, m), q in pred.items()},
        )
        for period in AGES:
            for side in ["all", "T", "CT", "withdraw_CT", "withdraw_T"]:
                if side != "all" and period not in [30, 40]:
                    continue
                q = held & (age == period)
                if side != "all":
                    q &= (j >= 5) == side.endswith("CT")
                    if side.startswith("withdraw"):
                        q &= retreat[r] <= age
                assert len(set(zip(r[q], j[q], strict=True))) == q.sum()
                diff = setup(d, r[q])
                for (key, model), v in pred.items():
                    if model in late and period not in [38, 40]:
                        continue
                    if side != "all" and model not in ("forward", "project", "hold"):
                        continue
                    if key != "blast" and period not in [10, 30, 38, 40]:
                        continue
                    p = v[q]
                    assert np.isfinite(p).all()
                    target = y[key][q]
                    loss = (p - target) ** 2
                    ref = dict(
                        planar="state",
                        distance="state",
                        geometry="distance",
                        forward="distance",
                        lag="distance",
                        reverse="distance",
                        state="state",
                        **late,
                    )[model]
                    call = p >= 0.2
                    # Select one live player per round, including misses.
                    order = np.lexsort((j[q], -p, r[q]))
                    top = order[np.unique(r[q][order], return_index=True)[1]]
                    near_order = np.lexsort((j[q], dist[q], r[q]))
                    nearest = near_order[np.unique(r[q][near_order], return_index=True)[1]]
                    rows.append(
                        dict(
                            split=split,
                            age=period,
                            side=side,
                            label=key,
                            model=model,
                            ref=ref,
                            n=q.sum(),
                            rounds=len(top),
                            events=target.sum(),
                            affected=len(np.unique(r[q][target])),
                            expected=p.sum(),
                            brier=loss.mean(),
                            calls=call.sum(),
                            hits=target[call].sum(),
                            top=target[top].sum(),
                            nearest=target[nearest].sum(),
                            top_calls=call[top].sum(),
                            top_hits=(target[top] & call[top]).sum(),
                            **diff((pred[key, ref][q] - target) ** 2 - loss),
                        )
                    )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "fuseblast.csv", index=False, float_format="%.8g")
    print(table.query("label=='blast' and side=='all' and model=='forward'").round(5).to_string(index=False))


if __name__ == "__main__":
    run()
