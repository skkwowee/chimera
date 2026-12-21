"""Defender approaches within 5 seconds of a plant in development demos.
An approach reduces straight distance by at least 250 units while alive.
Two simultaneous approaches are a movement label only. No intent,
communication or perception is inferred. All features stop at plant.
Movement and health are observed through the plant tick. The two prior
half-second event bins end one tick before plant. Steps are emitted events.
Threat weights T events by plant-time distance to each CT. They are not
audibility estimates. Wrong assigns the next live teammate's evidence.
A separate direct model estimates whether any two CTs simultaneously meet
the approach criterion. Independence estimates any two approaches, without
overlap timing. It is a heuristic comparator. Count scores use squared error.
"""

import numpy as np
import pandas as pd
from fireclock16 import GUNS, DemoParser, sources
from fuseclock16 import rounds
from history16 import DEST, OUT, development, folds, load_forecasts


def events(d):
    """Return representative row -> (absolute plant tick, counts, step stream available).
    Counts are [two 32-tick bins, ten players, firearm/step/hurt as victim].
    Ticks span [plant - 64, plant) and use player order sorted within T then CT.
    """
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    directory = OUT / "fusepush_local"
    directory.mkdir(exist_ok=True)
    records = []
    for path, name in sources():
        if name not in groups:
            continue
        key = name.replace("/", "_")
        file = directory / (key + ".npz")
        frame = d.iloc[groups[name]]
        if not file.exists():
            first = frame.groupby("round", sort=False).head(1)
            bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
            plant = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
            rnd = first["round"].to_numpy() - 1
            use = np.isfinite(plant[rnd])
            rnd = rnd[use]
            start = bounds[rnd, 0]
            tick = start + plant[rnd].astype(int)
            parser = DemoParser(str(path))
            raw = parser.parse_ticks(["health", "team_num"], ticks=start.tolist())
            raw = raw[(raw.health > 0) & raw.team_num.isin([2, 3])]
            ev = dict(parser.parse_events(["weapon_fire", "player_sound", "player_hurt"]))
            count = np.zeros((len(rnd), 2, 10, 3), int)
            for p, s in enumerate(start):
                roster = raw[raw.tick == s]
                ids = [str(i) for team in [2, 3] for i in sorted(roster.loc[roster.team_num == team, "steamid"])]
                assert len(set(ids)) == 10
                for idx, label in enumerate(["weapon_fire", "player_sound", "player_hurt"]):
                    if label not in ev:
                        continue
                    tab = ev[label]
                    chosen = tab[(tab.tick >= tick[p] - 64) & (tab.tick < tick[p])]
                    if idx == 0:
                        chosen = chosen[chosen.weapon.str.removeprefix("weapon_").isin(GUNS)]
                    if idx == 1:
                        chosen = chosen[chosen.step == 1]
                    if len(chosen):
                        slot = pd.Index(ids).get_indexer(chosen.user_steamid.astype(str))
                        assert (slot >= 0).all()
                        np.add.at(count[p, :, :, idx], ((chosen.tick.to_numpy(int) - tick[p] + 64) // 32, slot), 1)
            tmp = file.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, r=first.index.to_numpy()[use], tick=tick, count=count, steps="player_sound" in ev)
            tmp.replace(file)
        with np.load(file) as z:
            assert np.isin(z["r"], frame.groupby("round", sort=False).head(1).index).all()
            records.extend((i, t, v, z["steps"].item()) for i, t, v in zip(z["r"], z["tick"], z["count"], strict=True))
    assert len({i for i, *_ in records}) == len(records)
    return {i: (t, v, ok) for i, t, v, ok in records}


def assemble(d, ev):
    """Future frames define outcomes only. A round ending early stays in the denominator."""
    cache = {}
    for i, t, bomb, x, _ in rounds(d):
        assert i in ev
        times = x[:321, 5:]
        alive = times[..., 0] > 0
        distance = np.linalg.norm(times[..., 2:5] - bomb, axis=2)
        hit = alive & alive[0] & (distance[0] - distance >= 250)
        first = np.where(hit.any(0), hit.argmax(0), -1)
        # At the later crossing both must still be 250 units closer. First crossings are within 64 ticks.
        tight = any((hit[k] & (first >= k - 64)).sum() >= 2 for k in first[first >= 0])
        cache[i] = (
            t,
            bomb,
            x[0],
            hit.any(0),
            hit.sum(1).max() >= 2,
            len(x) <= 320,
            (~x[:321].any((1, 2))).sum(),
            tight,
            first,
        )
    assert set(cache) == set(ev)
    r = np.array(sorted(cache))
    tick, bomb, anchor, hit, duo, short, holes, tight, first = map(np.asarray, zip(*(cache[i] for i in r)))
    event_tick, count, stream = map(np.asarray, zip(*(ev[i] for i in r)))
    np.testing.assert_array_equal(tick, event_tick)
    with np.load(OUT / "fusekit-local.npz") as archive:
        loc = np.searchsorted(archive["r"], r)
        np.testing.assert_array_equal(archive["r"][loc], r)
        np.testing.assert_array_equal(archive["tick"][loc], tick)
        np.testing.assert_array_equal(archive["lags"], [64, 32, 0])
        x = archive["x"][loc]
        clock = archive["clock"][loc]
        kit = archive["kit"][loc, -1]
        present = archive["present"][loc]
    live = x[:, -1, :, 5] > 0
    np.testing.assert_array_equal(x[:, -1, :, 5], anchor[:, :, 0])
    np.testing.assert_allclose(x[:, -1, :, :3][live], anchor[:, :, 2:5][live], atol=0.1)
    assert (present.all(1) | ~live).all()
    assert not (hit & ~live[:, 5:]).any()
    assert not (duo & (hit.sum(1) < 2)).any()
    assert not (tight & ~duo).any()
    return r, bomb, x, kit, count, clock, hit, duo, short, stream, holes, tight, first


def features(bomb, x, kit, count, clock):
    from social16 import peer_index

    live = x[:, -1, :, 5] > 0
    ct = live[:, 5:]
    pos = x[..., 5:, :3]
    dist = np.linalg.norm(pos - bomb[:, None, None], axis=3)
    now = dist[:, -1]
    can = ct & (now >= 250)
    progress = -np.diff(dist, axis=1)
    stride = np.linalg.norm(np.diff(pos, axis=1), axis=3)
    yaw = np.deg2rad(x[:, -1, 5:, 3])
    offset = bomb[:, None] - pos[:, -1]
    heading = np.cos(yaw - np.arctan2(offset[:, :, 1], offset[:, :, 0]))
    a, j = np.where(ct)
    peer = peer_index(live)[a, j + 5] - 5
    side = live.reshape(-1, 2, 5).sum(2)
    tdist = np.linalg.norm(x[:, -1, :5, :3] - bomb[:, None], axis=2)
    support = np.exp(-np.linalg.norm(pos[:, -1, :, None] - pos[:, -1, None], axis=3) / 500) * ct[:, None]
    near = support.sum(2) - 1
    base = np.c_[
        clock,
        side,
        can.sum(1),
        kit[:, 5:].sum(1),
        (np.exp(-tdist / 500) * live[:, :5]).sum(1),
        (now * ct).sum(1) / ct.sum(1).clip(min=1),
        (x[:, -1, 5:, 7] * ct).sum(1),
        (x[:, -1, :5, 7] * live[:, :5]).sum(1),
    ]
    gap = np.linalg.norm(pos[:, -1, :, None] - x[:, -1, None, :5, :3], axis=3)
    proximity = np.exp(-gap / 650) * live[:, None, :5]
    threat = proximity @ count[:, :, :5].sum(1)
    current = np.c_[
        proximity[a, j].sum(1),
        proximity[a, j].max(1),
        base[a],
        now[a, j],
        np.exp(-now[a, j] / 500),
        np.abs(offset[a, j, 2]),
        near[a, j],
        kit[a, j + 5],
        x[a, -1, j + 5, 5],
        x[a, -1, j + 5, 7],
        heading[a, j],
    ]
    speed = np.stack([stride[:, 0], stride[:, 1], progress[:, 0], progress[:, 1]], axis=2)
    side_motion = (speed * ct[:, :, None]).sum(1)
    movement = np.c_[current, side_motion[a], speed[a, j]]
    team = count.sum(1).reshape(len(x), 2, 5, 3).sum(2).reshape(len(x), -1)
    pool = np.c_[movement, team[a]]
    recent = count[:, 1, 5:, :]
    event = count[:, :, 5:, :].sum(1)
    own = event[a, j]
    individual = dict(
        state=current,
        move=movement,
        squad_motion=np.c_[current, side_motion[a]],
        wrong_motion=np.c_[current, side_motion[a], speed[a, peer]],
        team=pool,
        actual=np.c_[pool, own],
        wrong=np.c_[pool, event[a, peer]],
        latest=np.c_[pool, recent[a, j]],
        older=np.c_[pool, count[a, 0, j + 5]],
        threat=np.c_[pool, own, threat[a, j]],
        other=np.c_[pool, own, threat[a, peer]],
        no_step=np.c_[pool, own[:, [0, 2]]],
        no_shot=np.c_[pool, own[:, 1:]],
        no_hurt=np.c_[pool, own[:, :2]],
    )

    def aggregate(z):
        return np.c_[(z * ct).sum(1), np.where(ct, z, -np.inf).max(1)]

    assert ct.any(1).all()
    group = np.c_[
        base,
        aggregate(np.exp(-now / 500)),
        aggregate(heading),
        aggregate(near),
        aggregate(np.abs(offset[:, :, 2])),
        aggregate(x[:, -1, 5:, 5]),
    ]
    move = np.c_[group, side_motion, aggregate(progress.sum(1)), (ct & (progress.sum(1) > 75)).sum(1)]
    squad = np.c_[move, team]

    def combine(v):
        # Test whether events belong to the nearer CTs, controlling total counts.
        return np.c_[
            squad,
            np.column_stack([np.bincount(a, weights=np.exp(-now[a, j] / 700) * f, minlength=len(x)) for f in v.T]),
        ]

    sync = dict(state=group, move=move, team=squad, actual=combine(own), wrong=combine(event[a, peer]))
    return a, j, individual, sync, can, progress.sum(1)


def fit(d, r, n, split, idx, forms, y, possible):
    from gaplanehold16 import transfer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    pred = {k: np.full(len(idx), np.nan) for k in forms}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        train = np.isin(r[idx], tr) & possible
        test = np.isin(r[idx], te)
        if not test.any():
            continue
        assert not set(d.series.iloc[r[idx[train]]]) & set(d.series.iloc[r[idx[test]]])
        if name:
            assert name not in set(d["map"].iloc[r[idx[train]]])
        for k, X in forms.items():
            sc = StandardScaler()
            model = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(X[train]), y[train])
            assert np.isnan(pred[k][test]).all() and model.n_iter_.max() < 300
            pred[k][test] = model.predict_proba(sc.transform(X[test]))[:, 1] * possible[test]
    held = (r[idx] >= n) == (split == "extra")
    assert not (y & ~possible).any()
    for p in pred.values():
        np.testing.assert_array_equal(np.isfinite(p), held)
    return held, pred


def score(d, r, idx, y, pred, held, split, task, rows, subgroups):
    for subset, mask in {"all": held, **subgroups}.items():
        use = held & mask
        if not use.any():
            continue
        group = pd.factorize(d.series.iloc[r[idx[use]]])[0]
        m = group.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, 4000)
        truth = y[use]
        compare = [("move", "state"), ("team", "move"), ("actual", "team"), ("actual", "wrong"), ("actual", "state")]
        if "older" in pred:
            compare.extend([("move", "squad_motion"), ("move", "wrong_motion")])
            compare.extend(
                [
                    ("threat", "actual"),
                    ("threat", "other"),
                    ("latest", "older"),
                    ("actual", "no_step"),
                    ("actual", "no_shot"),
                    ("actual", "no_hurt"),
                ]
            )
        if "independent" in pred:
            compare.append(("move", "independent"))
        for key, ref in compare:
            p = pred[key][use]
            error = (truth - p) ** 2
            baseline = (truth - pred[ref][use]) ** 2
            delta = baseline - error
            sim = boot @ np.bincount(group, delta) / (boot @ np.bincount(group))
            rows.append(
                dict(
                    split=split,
                    task=task,
                    subset=subset,
                    model=key,
                    ref=ref,
                    n=use.sum(),
                    series=m,
                    events=truth.sum(),
                    rate=truth.mean(),
                    forecast=p.mean(),
                    brier=error.mean(),
                    baseline=baseline.mean(),
                    baseline_mean=pred[ref][use].mean(),
                    gain=delta.mean(),
                    low=np.quantile(sim, 0.025),
                    high=np.quantile(sim, 0.975),
                )
            )


def study(d, ev):
    r, bomb, x, kit, count, clock, hit, duo, short, stream, holes, tight, first = assemble(d, ev)
    a, j, individual, sync, can, progress = features(bomb, x, kit, count, clock)
    n = len(load_forecasts()[0])
    pair = can.sum(1) >= 2
    rows = []
    for split in ["teams", "maps", "extra"]:
        test = (r >= n) == (split == "extra")
        rows.append(
            dict(
                split=split,
                task="coverage",
                n=test.sum(),
                series=d.series.iloc[r[test]].nunique(),
                events=duo[test].sum(),
                short=short[test].sum(),
                step_stream=stream[test].sum(),
                missing_post_ticks=holes[test].sum(),
                multiple=pair[test].sum(),
                any_shot=(count[test, :, :, 0].sum((1, 2)) > 0).sum(),
                any_step=(count[test, :, :, 1].sum((1, 2)) > 0).sum(),
                any_damage=(count[test, :, :, 2].sum((1, 2)) > 0).sum(),
            )
        )
        y = hit[a, j]
        use, pred = fit(d, r, n, split, a, individual, y, can[a, j])
        score(
            d,
            r,
            a,
            y,
            pred,
            use,
            split,
            "individual",
            rows,
            dict(multiple=pair[a] & can[a, j], slow=(progress[a, j] < 75) & can[a, j]),
        )
        # Expected count sums individual probabilities. The paired label is estimated separately.
        counts = {k: np.bincount(a, p, minlength=len(r)) for k, p in pred.items() if k in sync}
        score(d, r, np.arange(len(r)), hit.sum(1), counts, test, split, "count_mse", rows, {})
        test2, prob = fit(d, r, n, split, np.arange(len(r)), sync, duo, pair)
        np.testing.assert_array_equal(test, test2)
        p = np.zeros_like(can, dtype=float)
        p[a, j] = pred["move"]
        # Bernoulli convolution for probabilities of zero or one successes.
        zero, one = np.ones(len(r)), np.zeros(len(r))
        for col in p.T:
            zero, one = zero * (1 - col), one * (1 - col) + zero * col
        prob["independent"] = (1 - zero - one).clip(0, 1)
        score(d, r, np.arange(len(r)), duo, prob, test, split, "simultaneous", rows, dict(multiple=pair))
        _, direct = fit(d, r, n, split, np.arange(len(r)), sync, tight, pair)
        score(d, r, np.arange(len(r)), tight, direct, test, split, "cross_within_second", rows, {})
        for key in ["state", "move", "actual", "independent"]:
            alerts = np.flatnonzero(test & (prob[key] >= 0.4))
            if len(alerts):
                rows.append(
                    dict(
                        split=split,
                        task="duo_alert",
                        model=key,
                        n=len(alerts),
                        events=duo[alerts].sum(),
                        rate=duo[alerts].mean(),
                        forecast=prob[key][alerts].mean(),
                        both_within_second=tight[alerts].sum(),
                    )
                )
        if split == "extra":
            for flag in [tight, ~duo]:
                example = np.flatnonzero(test & (prob["move"] >= 0.4) & flag)
                if len(example):
                    q = example[0]
                    print(d["map"].iloc[r[q]], clock[q], prob["move"][q], progress[q, can[q]], first[q, can[q]])
        # Top defender among at least two candidates, conditional on at least one actual approach.
        cases = test & pair & hit.any(1)
        for k, p in pred.items():
            board = np.full_like(can, -np.inf, dtype=float)
            board[a, j] = p
            chosen = board.argmax(1)
            good = hit[np.arange(len(r)), chosen]
            rows.append(
                dict(
                    split=split,
                    task="choice",
                    model=k,
                    n=cases.sum(),
                    events=good[cases].sum(),
                    rate=good[cases].mean(),
                    chance=(hit.sum(1)[cases] / can.sum(1)[cases]).mean(),
                )
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = development()[0]
    ev = events(d)
    out = study(d, ev)
    out.to_csv(OUT / "fusepush.csv", index=False)
    print(
        out.query("subset=='all' and task in ['individual','simultaneous']")[
            ["split", "task", "model", "ref", "n", "rate", "gain", "low", "high"]
        ]
        .round(6)
        .to_string(index=False)
    )
