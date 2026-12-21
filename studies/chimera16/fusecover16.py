"""Retrospective spectator predictions at the first CT death after plant.

One anchor per plant, excluding tied deaths, dead attackers and plants
without a surviving CT. Current state is end of observed death tick.
Trade requires a live CT to kill that specific T in ticks 1 through 128
inclusive. Short rounds remain at risk of no reply. Coordinates and
geometry are estimates, not player knowledge, intent or actual vision.
Only the current and earlier postplant poses enter the predictors.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fireclock16 import GUNS, DemoParser, sources
from fuseclock16 import rounds
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from recoverfield16 import rays
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

RAW = OUT / "fusecover-events-local.npz"
FILE = OUT / "fusecover-local.npz"


def extract(path, key, rows, planted):
    demo = DemoParser(str(path))
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    events = dict(demo.parse_events(["player_death", "player_hurt"]))
    roster = demo.parse_ticks(["team_num", "health"], ticks=np.unique(bounds[:, 0]).tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    blocks = []
    for number, frame in rows.groupby("round"):
        r = frame.index.min()
        if r not in planted:
            continue
        start, end = bounds[number - 1]
        freeze = roster.loc[start]
        ids = [sorted(freeze.index[(freeze.team_num == t) & (freeze.health > 0)]) for t in (2, 3)]
        assert list(map(len, ids)) == [5, 5]
        players = pd.Index(list(map(str, ids[0] + ids[1])))
        for name in ("player_death", "player_hurt"):
            table = events[name]
            use = table[(table.tick > planted[r]) & (table.tick <= end)].sort_values("tick", kind="stable")
            if name == "player_hurt":
                use = use[use.dmg_health > 0]
            if use.empty:
                continue
            attacker = players.get_indexer(use.attacker_steamid.astype(str))
            victim = players.get_indexer(use.user_steamid.astype(str))
            gun = use.weapon.str.removeprefix("weapon_").isin(GUNS).to_numpy()
            blocks.append(
                np.column_stack(
                    [
                        np.full(len(use), r),
                        use.tick.to_numpy(int) - planted[r],
                        attacker,
                        victim,
                        gun,
                        np.full(len(use), name == "player_death"),
                    ]
                )
            )
    return np.vstack(blocks).astype(int) if blocks else np.empty((0, 6), int)


def events(d):
    with np.load(OUT / "fuseclock-local.npz") as data:
        planted = dict(zip(data["r"], data["tick"], strict=True))
    group = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    done = set()
    records = []
    if RAW.exists():
        with np.load(RAW) as z:
            done = set(z["done"].tolist())
            records.append(z["events"])
    for path, name in sources():
        if name in done or name not in group:
            continue
        records.append(extract(path, name.replace("/", "_"), d.iloc[group[name]], planted))
        done.add(name)
        if len(done) % 5 == 0 or len(done) == len(group):
            np.savez_compressed(RAW, events=np.vstack(records), done=sorted(done))
            print(len(done), sum(map(len, records)), flush=True)
    assert done == set(group)
    return np.vstack(records)


def verify(d, log):
    # Independently compare first postplant death timing and attribution
    # when the older forecast windows cover these ticks.
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    with np.load(OUT / "fusekit-local.npz") as plants:
        age = dict(zip(plants["r"], 64 * plants["clock"], strict=True))
    when, who = (np.load(OUT / "outcomes-local.npz")[k] for k in ("when", "who"))
    cut = 64 * d.seconds.to_numpy()
    checked = np.zeros(len(d), int)
    for r, t, a, b, _, death in log:
        if not death or b < 0:
            continue
        relative = age[r] + t
        ix = np.flatnonzero((group == group[r]) & (cut < relative) & (cut >= relative - 320))
        if len(ix):
            np.testing.assert_array_equal(when[ix, b], relative - cut[ix])
            assert (who[ix, b] == a).all()
            checked[r] += 1
    return checked


def assemble(d, log):
    """Build one record per eligible plant, retaining all failures as labels."""
    with np.load(OUT / "fusekit-local.npz") as bank:
        timing = {key: (tick, clock) for key, tick, clock in zip(bank["r"], bank["tick"], bank["clock"], strict=True)}
    anchors = []
    counts = []
    for r, tick, site, x, e in rounds(d):
        t, a, b, gun, death = log[log[:, 0] == r, 1:].T
        rows = np.flatnonzero((b >= 5) & (death == 1))
        assert timing[r][0] == tick and (t < len(x)).all()
        reasons = dict(r=r, first=bool(len(rows)), tied=False, team_or_world=False, posthumous=False, alone=False)
        counts.append(reasons)
        if not len(rows):
            continue
        pos = rows[t[rows].argmin()]
        time, i, j = t[pos], a[pos], b[pos]
        if np.sum((death == 1) & (t == time)) > 1:
            reasons["tied"] = True
            continue
        if i < 0 or i >= 5:
            reasons["team_or_world"] = True
            continue
        live = x[time, :, 0] > 0
        assert x[time - 1, j, 0] > 0 and not live[j] and time > 0
        if not live[i]:
            reasons["posthumous"] = True
            continue
        if not live[5:].any():
            reasons["alone"] = True
            continue

        # Response windows are labels only. A CT killed on the response
        # tick is not counted as a living responder. Other fights can
        # intervene. Keep full negatives through the end of short rounds.
        lag = t - time
        responder = (a >= 5) & live[a] & (x[t, a, 0] > 0)
        reply = (lag > 0) & (lag <= 128) & responder & (b == i)
        trade = reply & (death == 1)
        hurt = reply & (death == 0) & (gun == 1)
        damage = (lag >= -31) & (lag <= 0) & (death == 0) & (gun == 1)
        pair = np.zeros((10, 10), bool)
        known = damage & (a >= 0) & (b >= 0)
        pair[a[known], b[known]] = True
        past = x[np.maximum(0, time - np.array([32, 16, 1, 0]))]
        pose = np.zeros((4, 10, 14), dtype="f")
        pose[..., :5] = past[..., 2:7]
        pose[..., 5] = past[..., 0]
        pose[..., 11] = past[..., 7]
        pose[..., 12] = past[..., 1]
        first_hit = hurt & (lag == lag[hurt].min(initial=129))
        hitters = np.unique(a[first_hit])
        hitby = hitters[0] if len(hitters) == 1 else (-2 if len(hitters) else -1)
        # tapclock16 stores non-step player_sound at 3 and gunfire at 4.
        if gun[pos]:
            assert e[max(0, time - 31) : time + 1, i, 4].any()
        first_shot = np.full(10, 129, int)
        for q in np.flatnonzero(live):
            after = e[time + 1 : time + 129, q, 4]
            if after.any():
                first_shot[q] = after.argmax() + 1
        anchors.append(
            dict(
                r=r,
                age=time,
                clock=timing[r][1] + time / 64,
                i=i,
                j=j,
                firearm=gun[pos],
                site=site,
                x=pose,
                fire=e[max(0, time - 31) : time + 1, :, 4].any(0),
                prior=pair,
                trade=lag[trade].min(initial=129),
                hurt=lag[hurt].min(initial=129),
                helper=a[trade][0] if trade.any() else -1,
                hitby=hitby,
                first_shot=first_shot,
                end=len(x) - 1 - time,
            )
        )
    bank = {key: np.asarray([a[key] for a in anchors]) for key in anchors[0]}
    r = bank["r"]
    assert len(r) == len(set(r))
    now = bank["x"][:, -1]
    angles = degrees(now)
    earlier = bank["x"][:, 1]
    assert (earlier[..., 5][now[..., 5] > 0] > 0).all()
    # Extrapolate a quarter second, or less when the first death
    # follows an immediate plant. These are straight-line hypotheses,
    # not collision-aware path simulations. Freeze smoke and orientation.
    shift = (now[..., :3] - earlier[..., :3]).copy()
    shift *= np.minimum(1, 65 / np.linalg.norm(shift, axis=2, keepdims=True).clip(1))
    view = np.tile(now, (3, 1, 1))
    view[len(r) : 2 * len(r), :, :3] += shift
    view[2 * len(r) :, :, :3] -= shift
    frame = d.iloc[np.tile(r, 3)].reset_index(drop=True)
    boundary, screen = rays(frame, view, np.tile(bank["clock"], 3))
    wall, smoke = boundary[: len(r)], screen[: len(r)]
    future, reverse = np.split((boundary & ~screen)[len(r) :], 2)
    ahead, back = np.split(degrees(view[len(r) :]), 2)
    bank.update(future=future, reverse=reverse, ahead=ahead, back=back)
    bank.update(angle=angles, old=degrees(earlier), wall=wall, smoke=smoke)
    table = pd.DataFrame(counts)
    assert set(table.r) == set(timing)
    checked = verify(d, log)
    np.savez_compressed(
        FILE, **bank, checked=checked[table.r], **{f"count_{k}": table[k].to_numpy() for k in table.columns}
    )
    return bank


def features(z):
    r, i, j = z["r"], z["i"], z["j"]
    idx = np.arange(len(r))
    x = z["x"][:, -1]
    live = x[..., 5] > 0
    ct, ts = live[:, 5:], live[:, :5]
    assert ct.any(1).all() and ts[idx, i].all()
    marker = z["x"][idx, -2, j, :3]
    dist_site = np.linalg.norm(x[..., :3] - z["site"][:, None], axis=2)
    dist_friend = np.linalg.norm(x[:, 5:, :3] - marker[:, None], axis=2)
    team = [z["age"] / 640, z["firearm"], (x[:, 5:, 12] * ct).any(1)]
    for slots in (slice(5), slice(5, 10)):
        active = live[:, slots]
        team.extend(
            [
                active.sum(1),
                (x[:, slots, 5] * active).sum(1) / 100,
                (z["fire"][:, slots] & active).any(1),
                np.where(active, dist_site[:, slots], np.inf).min(1) / 1000,
            ]
        )

    # T by CT candidate matrices. Assign the same geometry to a different
    # living target for a negative control. No player IDs enter the fits.
    def towards(v):
        return v[:, 5:, :5].transpose(0, 2, 1)

    delta = x[:, :5, None, :3] - x[:, None, 5:, :3]
    valid = ts[:, :, None] & ct[:, None]
    closeness = np.exp(-np.linalg.norm(delta, axis=3) / 650) * valid
    theta = towards(z["angle"])
    wall = towards(z["wall"]) & valid
    clear = wall & ~towards(z["smoke"])
    aim = np.exp(-theta / 12) * valid
    threat = np.exp(-z["angle"][:, :5, 5:] / 12) * valid
    shot = z["fire"][:, None, 5:] & valid
    known = towards(z["prior"]) & valid
    sight = clear & (theta <= 50)
    rank = np.where(ts, np.arange(5), 6)
    other = np.where(rank > i[:, None], rank, 6).min(1)
    wrong = np.where(other < 5, other, rank.min(1))
    assert ((i == wrong) == (ts.sum(1) == 1)).all()
    team = np.column_stack(team)
    distance = np.column_stack(
        [
            team,
            (np.exp(-dist_friend / 400) * ct).max(1),
            closeness.max((1, 2)),
            closeness[idx, i].max(1),
            x[idx, i, 5] / 100,
            known[idx, i].any(1),
            (shot[idx, i] * closeness[idx, i]).max(1),
        ]
    )
    pooled = np.column_stack(
        [distance, clear.any((1, 2)), aim.max((1, 2)), (clear * aim).max((1, 2)), (clear * threat).max((1, 2))]
    )

    def directed(k, access):
        return np.column_stack(
            [
                pooled,
                aim[idx, k].max(1),
                access[idx, k].any(1),
                (access[idx, k] * aim[idx, k]).max(1),
                (access[idx, k] * threat[idx, k]).max(1),
            ]
        )

    actual = directed(i, clear)
    wrong_actor = directed(wrong, clear)
    prior = np.exp(-towards(z["old"]) / 12) * valid
    motion = np.column_stack(
        [actual, prior[idx, i].max(1), ((aim - prior) * clear)[idx, i].max(1), (aim * clear * shot)[idx, i].max(1)]
    )

    def extrapolate(a, o):
        line = towards(z[a]) & valid
        facing = np.exp(-towards(z[o]) / 12) * valid
        return np.column_stack([motion, line[idx, i].any(1), facing[idx, i].max(1), (line * facing)[idx, i].max(1)])

    forms = dict(
        team=team,
        distance=distance,
        pooled=pooled,
        wall=directed(i, wall),
        actual=actual,
        wrong=wrong_actor,
        motion=motion,
        forward=extrapolate("future", "ahead"),
        reverse=extrapolate("reverse", "back"),
    )
    return forms, dict(
        sight=sight[idx, i],
        clear=clear[idx, i],
        wall=wall[idx, i],
        aim=aim[idx, i],
        close=closeness[idx, i],
        ct=ct,
        many=ts.sum(1) > 1,
        prior=known[idx, i].any(1),
        shot=shot[idx, i].any(1),
    )


def audit(d, z, states):
    n = len(load_forecasts()[0])
    r = z["r"]
    trade = z["trade"] <= 128
    hit = z["hurt"] <= 128
    both = states["ct"].sum(1) >= 2
    close = states["close"].argmax(1) + 5
    aim = states["aim"].argmax(1) + 5
    cover = (states["aim"] * (1 + 9 * states["clear"])).argmax(1) + 5
    inside = states["sight"].any(1)
    ready = ((states["aim"] >= np.exp(-1)) & states["clear"]).any(1)
    wall = states["wall"].any(1)
    open_line = states["clear"].any(1)
    idx = np.arange(len(r))
    helper = z["helper"]
    fresh = trade & (z["age"] >= 32) & ~z["fire"][idx, helper] & ~z["prior"][idx, helper, z["i"]]
    delayed = fresh & (z["first_shot"][idx, helper] >= 13) & (z["first_shot"][idx, helper] <= z["trade"])
    records = []
    for split, use in (("scored", r < n), ("extra", r >= n)):
        pools = z["count_r"] < n if split == "scored" else z["count_r"] >= n
        totals = {k: v[pools].sum() for k, v in z.items() if k.startswith("count_") and k != "count_r"}
        assert totals["count_first"] - sum(v for k, v in totals.items() if k != "count_first") == use.sum()
        records.append(
            dict(split=split, scope="plants", n=pools.sum(), checked_deaths=z["checked"][pools].sum(), **totals)
        )
        for name, q in dict(
            all=np.ones(len(r), bool),
            blocked=~wall,
            screened=wall & ~open_line,
            away=open_line & ~inside,
            sight=inside & ~ready,
            aligned=ready,
            aligned_no_prior=ready & ~states["prior"] & ~states["shot"] & (z["age"] >= 32),
            not_aligned_no_prior=~ready & ~states["prior"] & ~states["shot"] & (z["age"] >= 32),
            responders=both,
        ).items():
            s = q & use
            records.append(
                dict(
                    split=split,
                    scope=name,
                    n=s.sum(),
                    ctwin=(1 - d.win.to_numpy()[r[s]]).sum(),
                    trade=trade[s].sum(),
                    hurt=hit[s].sum(),
                    tied_hit=(z["hitby"][s] == -2).sum(),
                    fresh_trade=fresh[s].sum(),
                    fresh_delayed=delayed[s].sum(),
                    late_trade=((z["trade"] >= 32) & trade & s).sum(),
                    late_hurt=((z["hurt"] >= 32) & hit & s).sum(),
                    short=(z["end"][s] < 128).sum(),
                    prior=states["prior"][s].sum(),
                    recent=states["shot"][s].sum(),
                    name_distance=(close[s] == z["helper"][s]).sum(),
                    name_aim=(aim[s] == z["helper"][s]).sum(),
                    name_cover=(cover[s] == z["helper"][s]).sum(),
                    name_hit_distance=(close[s] == z["hitby"][s]).sum(),
                    name_hit_aim=(aim[s] == z["hitby"][s]).sum(),
                    name_hit_cover=(cover[s] == z["hitby"][s]).sum(),
                )
            )
    return records


def evaluate(d, z, forms, states):
    r = z["r"]
    n = len(load_forecasts()[0])
    results = []
    endpoints = dict(trade=z["trade"] <= 128, hurt=z["hurt"] <= 128, ctwin=d.win.to_numpy()[r] == 0)
    refs = {
        "team": "team",
        "distance": "team",
        "pooled": "distance",
        "wall": "pooled",
        "actual": "pooled",
        "wrong": "pooled",
        "motion": "actual",
        "forward": "motion",
        "reverse": "motion",
    }
    for split in ("maps", "teams", "extra"):
        pred = {k: {m: np.full(len(r), np.nan) for m in forms} for k in endpoints}
        held = r >= n if split == "extra" else r < n
        for _, _, train, test in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a, b = np.flatnonzero(np.isin(r, train)), np.flatnonzero(np.isin(r, test))
            if not len(b):
                continue
            assert set(d.series.iloc[r[a]]).isdisjoint(d.series.iloc[r[b]])
            for m, values in forms.items():
                v = StandardScaler().fit(values[a]).transform(values).clip(-5, 5)
                for key, y in endpoints.items():
                    assert np.isnan(pred[key][m][b]).all()
                    estimate = LogisticRegression(C=0.05).fit(v[a], y[a])
                    pred[key][m][b] = estimate.predict_proba(v[b])[:, 1]
        for scope, q in (("all", held), ("multiple_t", held & states["many"])):
            diff = setup(d, r[q])
            for key, y in endpoints.items():
                loss = {k: (p[q] - y[q]) ** 2 for k, p in pred[key].items()}
                for m, v in loss.items():
                    if scope != "all" and m not in ("actual", "wrong", "pooled"):
                        continue
                    assert np.isfinite(v).all()
                    record = dict(
                        split=split,
                        scope=scope,
                        model=m,
                        outcome=key,
                        n=q.sum(),
                        positive=y[q].sum(),
                        predicted=pred[key][m][q].mean(),
                        brier=v.mean(),
                        ref=refs[m],
                    )
                    for tag, ctrl in (("ref", refs[m]), ("distance", "distance"), ("wrong", "wrong")):
                        record.update({f"{tag}_{k}": value for k, value in diff(loss[ctrl] - v).items()})
                    if key != "ctwin":
                        lag = z[key][q]
                        delta = loss["distance"] - v
                        record.update(
                            early_gain=np.mean(delta * (lag < 32)),
                            late_gain=np.mean(delta * ((lag >= 32) & (lag <= 128))),
                            negative_gain=np.mean(delta * (lag > 128)),
                        )
                    results.append(record)
    return results


def names(d, z, forms):
    """Name the first CT damaging the killer by gun in the next two seconds.

    Treat no hit and simultaneous multi-helper hits together as no unique
    responder. Softmax logits share weights across live CTs. Relative
    probabilities are conditioned on there being a unique hit only for
    decomposition. The Brier denominator includes every eligible anchor.
    """
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    r, i = z["r"], z["i"]
    idx = np.arange(len(r))
    n = len(load_forecasts()[0])
    x = z["x"][:, -1]
    live = x[..., 5] > 0
    ts, ct = live[:, :5], live[:, 5:]
    possible = np.c_[ct, np.ones(len(ct), bool)]
    recipient = np.where(z["hitby"] < 0, 5, z["hitby"] - 5)
    assert possible[idx, recipient].all()
    y = np.eye(6)[recipient]

    def near(target):
        return np.exp(-np.linalg.norm(x[:, 5:, :3] - target[:, None, :], axis=2) / 600)

    base = np.stack(
        [
            x[:, 5:, 5] / 100,
            near(z["site"]),
            near(x[idx, i, :3]),
            near(z["x"][idx, -2, z["j"], :3]),
            z["fire"][:, 5:],
            z["prior"][idx, 5:, i],
        ],
        2,
    )

    def roles(target):
        line = (z["wall"] & ~z["smoke"])[idx, 5:, target]
        facing = np.exp(-z["angle"][idx, 5:, target] / 12)
        counter = np.exp(-z["angle"][idx, target, 5:] / 12)
        return np.concatenate([base, np.stack([line, facing, facing * line, counter * line], 2)], 2)

    nxt = (i[:, None] + np.arange(1, 6)) % 5
    wrong = nxt[idx, ts[idx[:, None], nxt].argmax(1)]
    assert ((i == wrong) == (ts.sum(1) == 1)).all()
    variants = dict(distance=base, actual=roles(i), wrong=roles(wrong))

    def fit(v, a, b):
        block, mask = v[a], possible[a]
        truth = y[a, :5]

        def score(beta):
            logits = block @ beta
            raw = np.c_[logits, np.zeros(len(a))]
            raw[~mask] = -np.inf
            value = (logsumexp(raw, axis=1) - (truth * logits).sum(1)).sum()
            grad = np.einsum("ij,ijk->k", softmax(raw, axis=1)[:, :5] - truth, block)
            return value + 10 * beta @ beta, grad + 20 * beta

        fit = minimize(score, np.zeros(v.shape[2]), method="L-BFGS-B", jac=True)
        assert fit.success
        raw = np.c_[v[b] @ fit.x, np.zeros(len(b))]
        return softmax(np.where(possible[b], raw, -np.inf), axis=1)

    results = []
    for split in ("maps", "teams", "extra"):
        held = r >= n if split == "extra" else r < n
        pred = {m: np.full_like(y, np.nan) for m in variants}
        for _, _, train, test in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a, b = np.flatnonzero(np.isin(r, train)), np.flatnonzero(np.isin(r, test))
            if not len(b):
                continue
            assert set(d.series.iloc[r[a]]).isdisjoint(d.series.iloc[r[b]])
            common = StandardScaler().fit(forms["pooled"][a]).transform(forms["pooled"]).clip(-5, 5)
            joint = np.broadcast_to(common[:, None], (*ct.shape, common.shape[1]))
            for m, own in variants.items():
                train_role = own[a][ct[a]]
                slot = ((own - train_role.mean(0)) / train_role.std(0).clip(0.08)).clip(-5, 5)
                v = np.concatenate([joint, slot, np.ones((*ct.shape, 1))], 2)
                pred[m][b] = fit(v, a, b)
        for scope, q in (("all", held), ("multiple_ct", held & (ct.sum(1) > 1))):
            diff = setup(d, r[q])
            for match in (False, True):
                loss = {}
                for m, p in pred.items():
                    prob = p[q].copy()
                    if match:
                        prob[:, :5] *= (pred["distance"][q, :5].sum(1) / prob[:, :5].sum(1))[:, None]
                        prob[:, 5] = pred["distance"][q, 5]
                    np.testing.assert_allclose(prob.sum(1), 1)
                    loss[m] = ((prob - y[q]) ** 2).sum(1)
                for m, v in loss.items():
                    top = pred[m][q, :5].argmax(1)
                    result = dict(
                        split=split,
                        scope=scope,
                        model=m,
                        outcome="fixed_name" if match else "name",
                        n=q.sum(),
                        positive=(recipient[q] < 5).sum(),
                        brier=v.mean(),
                        correct=(top == recipient[q]).sum(),
                    )
                    for ctrl in ("distance", "wrong"):
                        result.update({f"{ctrl}_{k}": value for k, value in diff(loss[ctrl] - v).items()})
                    results.append(result)
    return results


def main():
    d = development()[0]
    assemble(d, events(d))
    with np.load(FILE) as bank:
        z = dict(bank)
    forms, states = features(z)
    report = audit(d, z, states)
    print(pd.DataFrame(report).to_string(index=False), flush=True)
    scores = evaluate(d, z, forms, states)
    print(
        pd.DataFrame(scores)
        .query("scope=='all' and model in ['distance','pooled','actual','wrong','forward']")
        .round(5)
        .to_string(index=False),
        flush=True,
    )
    named = names(d, z, forms)
    pd.DataFrame(report + scores + named).to_csv(OUT / "fusecover.csv", index=False)


if __name__ == "__main__":
    main()
