"""Living-carrier drops at end of tick in every development demo.

Use cached forkdrops16 bomb_dropped events with no death of the carrier.
Require an unambiguous live T holder one tick earlier and neither a
same-tick pickup nor a carrier at end of tick. Keep simultaneous deaths of other players.
A living carrier can pick up their own drop. No future inventory filters eligibility.
wait, picker, remaining, pickup_xyz and pickup inventory checks are
labels only. pickup_xyz means the picking player's reported body position
on the pickup tick, not the physical drop coordinates. It is zero absent.
The cached wait uses the first later T pickup strictly before another
drop, plant or the end of the same round. No horizon truncation.
Pose columns are gaplivecache16 FIELDS[:14] for lags 64, 32, 1, 0.
A pose before freeze end has prefreeze=True. Missing poses use present=False.
A partial checkpoint can be resumed by running the script again.
r maps to the first sampled row of the same round, not a pose source.
"""

import numpy as np
import pandas as pd
from gaplivecache16 import FIELDS, DemoParser, sources
from history16 import DEST, OUT, development, load_forecasts

LAGS = np.array([64, 32, 1, 0])
FILE = OUT / "tossgrid-local.npz"
RAW = OUT / "tossgrid-raw-local.npz"


def extract(path, key, d, rows):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    log = np.load(OUT / "forkdrops_local" / (key + ".npy"))
    toss = log[log[:, 3] == 0]
    if not len(toss):
        return None
    rnd, age, who, _, wait, picker, tie, remaining = toss.T
    start, end = bounds[rnd - 1].T
    tick = start + age
    assert (age >= 0).all() and np.array_equal(remaining, end - tick)
    assert ((wait == -1) == (picker == -1)).all() and (wait < remaining).all()
    picktick = tick + np.maximum(wait, 0)
    times = tick[:, None] - LAGS
    # In addition to the four poses, audit inventory immediately before and
    # on every logged subsequent pickup. Never include these in x.
    ticks = np.unique(np.r_[start, times.ravel(), picktick - 1, picktick])
    parser = DemoParser(str(path))
    cols = FIELDS[:14]
    z = parser.parse_ticks(["team_num", "inventory", *cols], ticks=ticks[ticks >= 0].tolist())
    z = z[z.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert z.index.is_unique
    z["c4"] = z.inventory.apply(lambda items: isinstance(items, list) and "C4 Explosive" in items)
    ids = []
    for s in start:
        roster = z.loc[s]
        order = [sorted(roster.index[(roster.team_num == team) & (roster.health > 0)]) for team in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        ids.append(order[0] + order[1])
    actors = np.asarray(ids, dtype=np.uint64)
    all_times = np.c_[times, picktick - 1, picktick]
    query = pd.MultiIndex.from_arrays(
        [np.repeat(all_times.ravel(), 10), np.broadcast_to(actors[:, None, :], (*all_times.shape, 10)).ravel()]
    )
    rec = z.reindex(query)
    present = rec.team_num.notna().to_numpy().reshape(-1, 6, 10)
    x = rec[cols].fillna(0).to_numpy("f").reshape(-1, 6, 10, len(cols))
    live = x[:, :, :, 5] > 0
    inv = rec.c4.eq(True).to_numpy(dtype=bool).reshape(-1, 6, 10) & live
    assert not inv[:, 2:4, 5:].any()
    # Drop events are retained only when current clock and inventory agree.
    idx = np.arange(len(toss))
    k0 = {d["round"].iloc[j]: j for j in rows[::-1]}
    r = np.array([k0[k] for k in rnd])
    clock_log = np.load(DEST / "clock_local" / (key + ".npy"))[rnd - 1, 0]
    pre = (~np.isfinite(clock_log) | (clock_log > age)) & ~x[:, 3, :, 13].any(1)
    unique = np.array([((log[:, 0] == k) & (log[:, 1] == t)).sum() == 1 for k, t in zip(rnd, age, strict=True)])
    prior = inv[idx, 2, who] & (inv[:, 2].sum(1) == 1)
    survived = live[idx, 2, who] & live[idx, 3, who]
    other_death = (live[:, 2] & ~live[:, 3]).any(1)
    released = ~inv[:, 3].any(1)
    active = live[:, 3, :5].any(1) & live[:, 3, 5:].any(1)
    valid = pre & unique & prior & survived & released & active & (tie == 0)
    picked = wait > 0
    confirmed = picked & inv[idx, 5, picker] & (inv[:, 5].sum(1) == 1)
    return dict(
        r=r,
        tick=tick,
        clock=age / 64,
        who=who,
        wait=wait,
        picker=picker,
        remaining=remaining,
        x=x[:, :4],
        c4=inv[:, :4],
        present=present[:, :4],
        valid=valid,
        pre=pre,
        unique=unique,
        prior=prior,
        survived=survived,
        other_death=other_death,
        tied=tie > 0,
        prefreeze=times < start[:, None],
        released=released,
        active=active,
        confirmed=confirmed,
        already=picked & inv[:, 4].any(1),
        pickup_xyz=x[idx, 5, picker, :3] * picked[:, None],
    )


def collect(d):
    names = d.series.astype(str) + "/" + d.demo
    done = set()
    records = []
    if RAW.exists():
        with np.load(RAW) as z:
            if "partial" in z.files and "pickup_xyz" in z.files:
                done = set(z["partial"].tolist())
                assert done <= set(names)
                records.append({k: z[k] for k in z.files if k != "partial"})
    for path, name in sources():
        rows = np.flatnonzero(names == name)
        if not len(rows) or name in done:
            continue
        value = extract(path, name.replace("/", "_"), d, rows)
        if value is not None:
            records.append(value)
        done.add(name)
        if len(done) % 3 == 0 or len(done) == len(set(names)):
            combined = {k: np.concatenate([v[k] for v in records]) for k in records[0]}
            np.savez_compressed(RAW, partial=np.array(sorted(done)), **combined)
            print(len(done), len(combined["r"]), combined["valid"].sum(), combined["confirmed"].sum(), flush=True)
    assert done == set(names)
    return {k: np.concatenate([v[k] for v in records]) for k in records[0]}


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    bank = collect(d)
    report(d, n, bank)


def report(d, n, bank):
    r, tick = bank["r"], bank["tick"]
    who, picker, wait = bank["who"], bank["picker"], bank["wait"]
    pose = bank["x"]
    live = pose[..., 5] > 0
    # Derive eligibility again for resumed checkpoints. Deaths of another
    # player at this tick do not disqualify a living carrier.
    ok = (
        bank["pre"]
        & bank["unique"]
        & bank["prior"]
        & bank["survived"]
        & bank["released"]
        & bank["active"]
        & ~bank["tied"]
    )
    picked = wait > 0
    rows = np.arange(len(r))
    assert np.isfinite(pose).all() and np.isfinite(bank["pickup_xyz"]).all()
    assert not bank["pickup_xyz"][~picked].any()
    assert ((who >= 0) & (who < 5) & (picker >= -1) & (picker < 5)).all()
    assert not (ok & picked & ~live[rows, 3, picker]).any()
    np.testing.assert_array_equal(bank["prefreeze"], bank["clock"][:, None] * 64 < LAGS)
    np.testing.assert_array_equal(bank["c4"][ok, 2].argmax(1), who[ok])
    assert not bank["c4"][ok, 3].any()
    assert not (bank["confirmed"] & ~picked).any()
    assert not (ok & bank["tied"]).any()

    original = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    representative = np.full(original.max() + 1, len(d))
    np.minimum.at(representative, original, np.arange(len(d)))
    np.testing.assert_array_equal(representative[original[r]], r)
    # Match the raw log on every development demo, retaining counts for
    # multiple drops in the same round and same-tick pickup exclusions.
    totals = []
    names = d.series.astype(str) + "/" + d.demo
    for name in names.unique():
        log = np.load(OUT / "forkdrops_local" / (name.replace("/", "_") + ".npy"))
        toss = log[log[:, 3] == 0]
        tied = (toss[:, 6] > 0).sum()
        mask = names.iloc[r].to_numpy() == name
        assert len(toss) == mask.sum()
        np.testing.assert_array_equal(bank["tied"][mask], toss[:, 6] > 0)
        mapped = np.c_[
            d["round"].to_numpy()[r[mask]],
            64 * bank["clock"][mask],
            who[mask],
            wait[mask],
            picker[mask],
            bank["remaining"][mask],
        ]
        np.testing.assert_array_equal(mapped, toss[:, [0, 1, 2, 4, 5, 7]])
        totals.append((names.eq(name).to_numpy().argmax(), len(toss), tied))
    totals = np.asarray(totals)
    # Independent confirmation of no carrier death when the earlier
    # five-second outcome windows cover this tick, including non-openers.
    outcome = np.load(OUT / "outcomes-local.npz")["when"]
    before = np.zeros(len(r), bool)
    start = bank["clock"] * 64
    for i in rows:
        earlier = np.flatnonzero(original == original[r[i]])
        lag = start[i] - d.seconds.to_numpy()[earlier] * 64
        positions = (lag > 0) & (lag <= 320)
        if positions.any():
            if ok[i]:
                assert not (outcome[earlier[positions], who[i]] == lag[positions]).any()
                assert (outcome[earlier[positions]] == lag[positions, None]).any() == bank["other_death"][i]
            before[i] = True
    with np.load(OUT / "gaplivecache-local.npz") as cache:
        # A matching round plus absolute tick identifies the same scene.
        look = {(g, t): j for j, (g, t) in enumerate(zip(original[cache["r"]], cache["tick"], strict=True))}
        match = np.array([look.get((original[j], v), -1) for j, v in zip(r, tick, strict=True)])
        use = match >= 0
        old = cache["x"][match[use], -2:, :, :14]
        np.testing.assert_allclose(old, pose[use, -2:], atol=1e-5)
    # Diagnostic only: this measures separation of two reported player
    # poses, not distance traveled by the dropped object.
    separation = np.linalg.norm(bank["pickup_xyz"] - pose[rows, 2, who, :3], axis=1)
    results = []
    for key, selected, which in [("scored", r < n, totals[:, 0] < n), ("extra", r >= n, totals[:, 0] >= n)]:
        use = selected & ok
        valid = use & picked
        live_now = live[:, 3]
        lack = (~bank["present"] & live_now[:, None]).any((1, 2))
        results.append(
            dict(
                split=key,
                demos=which.sum(),
                living_drops=totals[which, 1].sum(),
                same_tick_pickup=totals[which, 2].sum(),
                candidate=selected.sum(),
                preplant=(selected & bank["pre"]).sum(),
                prior_carrier=(selected & bank["prior"]).sum(),
                dropped=(selected & bank["released"]).sum(),
                carrier_alive=(selected & bank["survived"]).sum(),
                active=(selected & bank["active"]).sum(),
                unique=(selected & bank["unique"]).sum(),
                early_candidates=(selected & bank["prefreeze"].any(1)).sum(),
                eligible=use.sum(),
                rounds=len(np.unique(original[r[use]])),
                outside_anchor=(use & ~before).sum(),
                same_as_gap_clock=(use & (match >= 0)).sum(),
                missing_survivor_pose=(use & lack).sum(),
                simultaneous_deaths=(use & bank["other_death"]).sum(),
                early=(use & bank["prefreeze"].any(1)).sum(),
                early_missing_pose=(use & lack & bank["prefreeze"].any(1)).sum(),
                same_holder=(valid & (who == picker)).sum(),
                different_holder=(valid & (who != picker)).sum(),
                one_tick_recovery=(valid & (wait == 1)).sum(),
                pickups=valid.sum(),
                pickup_inventory=(valid & bank["confirmed"]).sum(),
                already_held_before_pickup=(valid & bank["already"]).sum(),
                within_half=(valid & (wait <= 32)).sum(),
                within_two=(valid & (wait <= 128)).sum(),
                within_five=(valid & (wait <= 320)).sum(),
                median_pickup_ticks=np.median(wait[valid]),
                median_pickup_separation=np.median(separation[valid]),
                p90_pickup_separation=np.quantile(separation[valid], 0.90),
                end_in_two=(use & (bank["remaining"] <= 128)).sum(),
            )
        )
    frame = pd.DataFrame(results)
    print(frame.T.to_string())
    frame.to_csv(OUT / "tossgrid.csv", index=False)
    assert len(np.unique(np.c_[r[ok], tick[ok]], axis=0)) == ok.sum()
    ix = np.flatnonzero(ok)
    ix = ix[np.lexsort((tick[ix], r[ix]))]
    keep = (
        "r",
        "tick",
        "clock",
        "who",
        "wait",
        "picker",
        "remaining",
        "x",
        "c4",
        "present",
        "pickup_xyz",
        "confirmed",
        "prefreeze",
        "other_death",
    )
    np.savez_compressed(FILE, lags=LAGS, **{k: bank[k][ix] for k in keep})


if __name__ == "__main__":
    main()
