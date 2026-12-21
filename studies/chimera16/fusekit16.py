"""End-of-plant clock and two preceding poses from development demos only.

Rows use sorted first development indices for each round. The indices are
join keys only. x follows gaplivecache16.FIELDS plus raw has_defuser.
kit marks living carriers. No subsequent ticks enter the cache.
"""

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import DEST, OUT, development, load_forecasts

FILE = OUT / "fusekit-local.npz"
LAGS = np.array([64, 32, 0])
COLS = [*FIELDS, "has_defuser"]


def schedule(d, rows, key):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    plant = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
    rnd = np.flatnonzero(np.isfinite(plant))
    assert (plant[rnd] == plant[rnd].astype(int)).all()
    age = plant[rnd].astype(int)
    start, end = bounds[rnd].T
    tick = start + age
    assert (tick <= end).all() and (age >= LAGS.max()).all()
    first = {d["round"].iloc[j]: j for j in rows[::-1]}
    r = np.array([first[k + 1] for k in rnd], int)
    return r, start, tick


def extract(path, r, start, tick):
    times = tick[:, None] - LAGS
    ticks = np.unique(np.r_[start, times.ravel()])
    parser = DemoParser(str(path))
    frame = parser.parse_ticks(["team_num", "inventory", *COLS], ticks=ticks.tolist())
    frame = frame[frame.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert frame.index.is_unique
    ids = []
    for s in start:
        roster = frame.loc[s]
        order = [sorted(roster.index[(roster.team_num == team) & (roster.health > 0)]) for team in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        ids.append(order[0] + order[1])
    actors = np.asarray(ids, dtype=np.uint64)
    query = pd.MultiIndex.from_arrays(
        [np.repeat(times.ravel(), 10), np.broadcast_to(actors[:, None, :], (*times.shape, 10)).ravel()]
    )
    rec = frame.reindex(query)
    present = rec.team_num.notna().to_numpy().reshape(-1, 3, 10)
    x = rec[COLS].fillna(0).to_numpy("f").reshape(-1, 3, 10, len(COLS))
    live = x[..., 5] > 0
    kit = (x[..., -1] > 0) & live
    c4 = rec.inventory.apply(lambda v: isinstance(v, list) and "C4 Explosive" in v).to_numpy()
    c4 = c4.reshape(live.shape) & live
    freeze = frame.reindex(pd.MultiIndex.from_arrays([np.repeat(start, 10), actors.ravel()]))
    freeze_kit = freeze.has_defuser.fillna(0).to_numpy().reshape(-1, 10) > 0
    missing = rec.has_defuser.isna().to_numpy().reshape(live.shape)
    return dict(
        r=r,
        tick=tick,
        clock=(tick - start) / 64,
        x=x,
        kit=kit,
        c4=c4,
        present=present,
        freeze_kit=freeze_kit,
        missing=missing,
    )


def main():
    d = development()[0]
    groups = d.groupby(d.series.astype(str) + "/" + d.demo).indices
    schedules = {s: schedule(d, rows, s.replace("/", "_")) for s, rows in groups.items()}
    expected = np.sort(np.concatenate([v[0] for v in schedules.values()]))
    records = []
    done = set()
    if FILE.exists():
        with np.load(FILE) as z:
            done = set(z["done"].tolist())
            records.append({k: z[k] for k in z.files if k not in ("lags", "done")})
    for path, name in sources():
        if name in done or name not in groups:
            continue
        args = schedules[name]
        if len(args[0]):
            records.append(extract(path, *args))
        done.add(name)
        if len(done) % 5 == 0 or len(done) == len(groups):
            data = {k: np.concatenate([v[k] for v in records]) for k in records[0]}
            ix = np.argsort(data["r"])
            np.savez_compressed(FILE, done=np.array(sorted(done)), lags=LAGS, **{k: v[ix] for k, v in data.items()})
            print(len(done), len(ix), flush=True)
    assert done == set(groups)
    with np.load(FILE) as archive:
        np.testing.assert_array_equal(archive["r"], expected)
        report(d, archive)


def pressure(d, bank):
    """Outcome-only audit of starts while an opponent is still alive.

    Restrict to starts when living CTs at the start include both original
    kit holders and others. Later pickups can change actual kit status.
    No postplant variables here enter any prediction.
    """
    from fuseclock16 import rounds

    n = len(load_forecasts()[0])
    holder = dict(zip(bank["r"], bank["kit"][:, -1, 5:], strict=True))
    observed = []
    for r, _, _, x, _ in rounds(d):
        starts = np.flatnonzero(((x[:, 5:, 0] > 0) & (x[:, 5:, 1] > 0)).any(1))
        if not len(starts):
            continue
        first = x[starts[0]]
        alive = first[5:, 0] > 0
        attempter = alive & (first[5:, 1] > 0)
        assert attempter.sum() == 1
        kit = holder[r]
        if (kit & alive).any() and (~kit & alive).any():
            observed.append(
                dict(
                    split="scored" if r < n else "extra",
                    scope="opposition" if (first[:5, 0] > 0).any() else "clear",
                    attempts=1,
                    kit_actual=(kit & attempter).sum(),
                    kit_random=kit[alive].mean(),
                )
            )
    return pd.DataFrame(observed).groupby(["split", "scope"], as_index=False).sum()


def kit_study(d, bank):
    """CT risk set at plant. First defuse flag includes unfinished attempts.

    One conditional logit choice among CTs and the no-attempt alternative.
    The unassigned baseline knows counts and each CT's equipment value,
    which may indirectly encode kit status. Rotate only kit ownership among
    survivors. Use the same strictly plant-time summaries for win/attempt.
    """
    from gapdouble16 import setup
    from gaplanehold16 import transfer
    from history16 import folds
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax
    from sklearn.linear_model import LogisticRegression

    n = len(load_forecasts()[0])
    labels = np.load(OUT / "fuseclock-local.npz")
    r, ix, iy = np.intersect1d(bank["r"], labels["r"], return_indices=True)
    np.testing.assert_array_equal(bank["tick"][ix], labels["tick"][iy])
    valid = (bank["x"][ix, -1, 5:, 5] > 0).any(1)
    r, ix, iy = r[valid], ix[valid], iy[valid]
    x = bank["x"][ix]
    slot = np.arange(len(r))
    kit = bank["kit"][ix, -1, 5:]
    c = labels["ct"][iy]
    recipient = np.where(c < 0, 5, c - 5)
    assert (recipient >= 0).all() and ((c < 0) == (labels["wait"][iy] < 0)).all()
    target = np.eye(6)[recipient]
    live = x[:, -1, :, 5] > 0
    np.testing.assert_array_equal(labels["both"][iy], live[:, :5].any(1))
    ct = live[:, 5:]
    feasible = np.c_[ct, np.ones(len(r), bool)]
    assert feasible[slot, recipient].all()
    planter = bank["c4"][ix, 1].argmax(1)
    assert (bank["c4"][ix, 1].sum(1) == 1).all()
    bomb = x[slot, -1, planter, :3]
    dist = np.linalg.norm(x[..., :3] - bomb[:, None, None], axis=3)
    prox = np.exp(-dist[:, -1] / 850)
    closing = np.clip((dist[:, 0] - dist[:, -1]) / 220, -1, 1)
    yaw = np.deg2rad(x[:, -1, :, 3])
    ray = np.stack([np.cos(yaw), np.sin(yaw)], axis=2)
    vec = bomb[:, None, :2] - x[:, -1, :, :2]
    facing = (ray * vec).sum(2) / np.linalg.norm(vec, axis=2).clip(min=1)
    hp, armor, gear = (x[:, -1, :, k] / v for k, v in ((5, 100), (6, 100), (7, 5000)))
    count = live.reshape(-1, 2, 5).sum(2)
    assignment = np.tile(np.arange(5), (len(r), 1))
    for step in range(4, 0, -1):
        other = (np.arange(5) + step) % 5
        assignment = np.where(ct & ct[:, other], other, assignment)
    rotated = np.take_along_axis(kit, assignment, axis=1)
    np.testing.assert_array_equal(rotated.sum(1), kit.sum(1))
    state = [count, count == 1, bank["clock"][ix] / 90, kit.sum(1), kit.any(1)]
    for v in (hp, armor, gear, prox, closing):
        state.append((v * live).reshape(-1, 2, 5).sum(2))
    state.append((prox * live).reshape(-1, 2, 5).max(2))
    base = np.column_stack(state)
    role = np.stack([prox, closing, facing, hp, armor, gear], axis=2)[:, 5:]
    closest = (ct * prox[:, 5:]).argmax(1)
    forms = {}
    for key, flagged in (("count", np.zeros_like(kit)), ("actual", kit), ("rotated", rotated)):
        centered = flagged - flagged.sum(1, keepdims=True) / ct.sum(1, keepdims=True)
        contrast = centered * ct
        own = np.concatenate([role, contrast[:, :, None]], axis=2)
        team = np.c_[base, contrast[slot, closest], (contrast[:, :, None] * role[:, :, :2]).sum(1)]
        forms[key] = own, team

    def standardize(v, train):
        return (v - train.mean(0)) / train.std(0).clip(min=0.08)

    def choice(v, a, b):
        block, mask = v[a], feasible[a]
        truth = target[a, :5]

        def score(beta):
            raw = np.c_[block @ beta, np.zeros(len(a))]
            raw[~mask] = -np.inf
            value = (logsumexp(raw, axis=1) - (truth * (block @ beta)).sum(1)).sum()
            err = softmax(raw, axis=1)[:, :5] - truth
            grad = np.einsum("ij,ijk->k", err, block)
            return value + 5 * beta @ beta, grad + 10 * beta

        fit = minimize(score, np.zeros(v.shape[2]), method="L-BFGS-B", jac=True)
        assert fit.success
        raw = np.c_[v[b] @ fit.x, np.zeros(len(b))]
        return softmax(np.where(feasible[b], raw, -np.inf), axis=1)

    outcomes = dict(first=target, attempt=(c >= 0).astype(float), ctwin=1 - d.win.to_numpy(float)[r])
    rows = []
    for split in ("maps", "teams", "extra"):
        held = r >= n if split == "extra" else r < n
        pred = {k: {m: np.full_like(y, np.nan) for m in forms} for k, y in outcomes.items()}
        for _, _, train, test in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            a, b = np.flatnonzero(np.isin(r, train)), np.flatnonzero(np.isin(r, test))
            if not len(b):
                continue
            assert set(d.series.iloc[r[a]]).isdisjoint(d.series.iloc[r[b]])
            for m, (own, team) in forms.items():
                t = standardize(team, team[a])
                o = standardize(own, own[a][ct[a]])
                v = np.concatenate(
                    [o, np.broadcast_to(t[:, None], (*ct.shape, t.shape[1])), np.ones((*ct.shape, 1))], 2
                )
                pred["first"][m][b] = choice(v, a, b)
                for k in ("attempt", "ctwin"):
                    model = LogisticRegression(C=0.1).fit(t[a], outcomes[k][a])
                    pred[k][m][b] = model.predict_proba(t[b])[:, 1]
        # Isolate the contribution of naming the responder. Retain each
        # model's relative slot probabilities, but force the same probability
        # of any attempt as the count baseline in every held round.
        first = pred["first"]
        pred["fixed"] = {}
        for key, prob in first.items():
            same = first["count"].copy()
            mass = same[held, :5].sum(1) / prob[held, :5].sum(1)
            same[held, :5] = prob[held, :5] * mass[:, None]
            np.testing.assert_allclose(same[held].sum(1), 1.0)
            pred["fixed"][key] = same
        for group, use in (("all", held), ("mixed", held & kit.any(1) & (ct & ~kit).any(1))):
            diff = setup(d, r[use])
            for k, y in {**outcomes, "fixed": target}.items():
                loss = {}
                for m, p in pred[k].items():
                    assert np.isfinite(p[use]).all()
                    loss[m] = ((p[use] - y[use]) ** 2).reshape(use.sum(), -1).sum(1)
                for m, v in loss.items():
                    record = dict(
                        split=split,
                        scope=group,
                        outcome=k,
                        model=m,
                        n=use.sum(),
                        attempts=(c[use] >= 0).sum(),
                        brier=v.mean(),
                    )
                    if k in ("first", "fixed"):
                        top = np.where(ct, pred[k][m][:, :5], -np.inf).argmax(1)
                        record["correct_name"] = (top[use] == recipient[use]).sum()
                        record["nearest_correct"] = (closest[use] == recipient[use]).sum()
                        record["kit_actual"] = (target[use, :5] * kit[use]).sum()
                        record["kit_predicted"] = (pred[k][m][use, :5] * kit[use]).sum()
                        record["kit_random"] = (kit[use].mean(1) * 5 / ct[use].sum(1) * (c[use] >= 0)).sum()
                    for ctrl in ("count", "rotated"):
                        record.update({f"{ctrl}_{q}": val for q, val in diff(loss[ctrl] - v).items()})
                    rows.append(record)
    return pd.DataFrame(rows)


def report(d, bank):
    n = len(load_forecasts()[0])
    r, x, kit, c4 = (bank[k] for k in ("r", "x", "kit", "c4"))
    assert np.isfinite(x).all() and np.all(np.diff(r) > 0)
    live = x[..., 5] > 0
    assert not kit[:, :, :5].any() and not c4[:, :, 5:].any()
    assert not (bank["missing"] & live).any()
    assert not (live[:, 1:] & ~live[:, :-1]).any()
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    first = np.full(group.max() + 1, len(d))
    np.minimum.at(first, group, np.arange(len(d)))
    np.testing.assert_array_equal(first[group[r]], r)
    freeze = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 0, :, 5] > 0
    np.testing.assert_array_equal(freeze, bank["freeze_kit"])
    # Compare the end pose to the position in the event log independently.
    plant = np.zeros((len(r), 4))
    for (series, demo), ix in d.iloc[r].groupby(["series", "demo"]).indices.items():
        logs = np.load(DEST / "clock_local" / f"{series}_{demo}.npy")
        plant[ix] = logs[d["round"].to_numpy()[r[ix]] - 1]
    np.testing.assert_array_equal(plant[:, 0], bank["clock"] * 64)
    holder = c4[:, 1].argmax(1)
    xy = x[np.arange(len(r)), -1, holder, :3]
    error = np.linalg.norm(xy - plant[:, 1:], axis=1)
    expected = (x[..., 13] > 0) == (LAGS[None, :, None] == 0)
    state = (expected | ~live).all((1, 2))
    match = (c4[:, :2].sum(2) == 1).all(1) & (c4[:, 0] == c4[:, 1]).all(1) & ~c4[:, 2].any(1)
    cts = live[:, -1, 5:]
    held = kit[:, -1, 5:]
    # This estimate uses only distances at the plant. The log position
    # is for audit only. Use prior C4 inventory to identify the planter.
    dist = np.linalg.norm(x[:, -1, 5:, :3] - xy[:, None], axis=2)
    closest = np.where(cts, dist, np.inf).argmin(1)
    mixed = held.any(1) & (cts & ~held).any(1)
    nearest = held[np.arange(len(r)), closest]
    potential = held.sum(1) / cts.sum(1).clip(1)
    rows = []
    for name, use in (("scored", r < n), ("extra", r >= n)):
        eligible = use & mixed & match
        rows.append(
            dict(
                split=name,
                demos=len(d.iloc[r[use]].groupby(["series", "demo"])),
                plants=use.sum(),
                all_poses_present=bank["present"][use].all((1, 2)).sum(),
                plant_flag_match=state[use].sum(),
                carrier_match=match[use].sum(),
                planter_xyz_within_one=(error[use] <= 1).sum(),
                planter_xyz_missing=(~np.isfinite(error[use])).sum(),
                live_t=live[use, -1, :5].sum(),
                live_ct=cts[use].sum(),
                no_ct=(~cts[use].any(1)).sum(),
                no_t=(~live[use, -1, :5].any(1)).sum(),
                live_kits=held[use].sum(),
                acquired_since_freeze=(held[use] & ~freeze[use, 5:]).sum(),
                lost_since_freeze=(cts[use] & ~held[use] & freeze[use, 5:]).sum(),
                acquired_last_second=(held[use] & ~kit[use, 0, 5:]).sum(),
                any_kit=held[use].any(1).sum(),
                mixed=mixed[use].sum(),
                mixed_valid=eligible.sum(),
                nearest_has_kit=nearest[eligible].sum(),
                random_expected=potential[eligible].sum(),
                ct_wins_nearest_kit=(1 - d.win.to_numpy()[r[eligible & nearest]]).sum(),
                ct_wins_nearest_no_kit=(1 - d.win.to_numpy()[r[eligible & ~nearest]]).sum(),
            )
        )
    frame = pd.DataFrame(rows)
    print(frame.T.to_string())
    if (OUT / "fuseclock-local.npz").exists():
        study = kit_study(d, bank)
        print(study.query("model == 'actual'").round(5).to_string(index=False))
        audit = pressure(d, bank)
        print(audit.to_string(index=False))
        frame = pd.concat([frame.assign(scope="coverage"), study, audit], ignore_index=True)
    frame.to_csv(OUT / "fusekit.csv", index=False)


if __name__ == "__main__":
    main()
