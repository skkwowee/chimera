"""Team-specific smoke timing and site pressure from offline development snapshots.

Throws use the recorded team at detonation. Smoke penetration and a potential
view are heuristic geometry only. Keep motion labels and plant timing separate
from all coordinates used for prediction.

Prime both halves of the local demo cache separately with arguments 0 and
1 before running without arguments. Motion labels require a 5s successor
snapshot. At +3s, count still-living players gaining >=200 units in 3D
straight-line proximity to the fixed site (2+ T, 1+ CT). Clock, motion,
current team-mass site, and prior pressure use only observed snapshots.
Fresh events are younger than 5s and old events are 5-15s. Count a
screen only when the current smoke intersects a torso segment on a
potential CT-to-T view if all smoke were removed. This does not imply
that one grenade alone caused the obstruction or a player perceived it.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gapradar16 import sites
from history16 import OUT, development, load_forecasts, windows
from pairpaths16 import graph
from presscover16 import intervals
from smokerays16 import DemoParser, crosses, sources
from value16 import future

os.environ["RAYON_NUM_THREADS"] = "1"


def owners(d, part):
    names = sorted(set(d.series.astype(str) + "/" + d.demo))[part::2]
    target = OUT / f"stagesmoke-{part}-local.npz"
    wanted = {key.replace("/", "_") for key in names}
    bank = {}
    if target.exists():
        with np.load(target) as z:
            assert set(z.files) <= wanted
            bank = dict(z)
        if set(bank) == wanted:
            return bank
    for path, name in sources():
        if name not in names:
            continue
        key = name.replace("/", "_")
        if key in bank:
            continue
        with np.load(OUT / "smokecenters_local" / (key + ".npz")) as z:
            start = z["start"]
        ev = DemoParser(str(path)).parse_event("smokegrenade_detonate", player=["team_num"])
        cols = ["tick", "entityid", "x", "y", "z"]
        assert len(ev) == len(start)
        if len(ev):
            arr = ev[cols].to_numpy(float)
            base = np.lexsort(start.T[::-1])
            sort = np.lexsort(arr.T[::-1])
            np.testing.assert_allclose(arr[sort], start[base], atol=0.01)
            team = ev.user_team_num.fillna(0).to_numpy(int)
            aligned = np.zeros(len(team), int)
            aligned[base] = team[sort]
        else:
            aligned = np.zeros(0, int)
        bank[key] = np.column_stack([start[:, :2].astype(int), aligned])
        if len(bank) % 5 == 0:
            np.savez_compressed(target, **bank)
            print(part, len(bank), flush=True)
    assert set(bank) == wanted
    np.savez_compressed(target, **bank)
    return bank


def get_bank(d):
    return owners(d, 0) | owners(d, 1)


def regions(d):
    root = Path.home() / ".awpy"
    meta = json.loads((root / "maps/map-data.json").read_text())
    result = {}
    for m in d["map"].unique():
        tree, _ = graph(root / "navs" / f"de_{m}.json")
        result[m] = [tree.__class__(tree.data[k]) for k in sites(m, tree.data, meta["de_" + m])]
    return result


def exposures(d, h, bank):
    """Frozen smoke center -> T, CT and chosen site. Use no expiry before it happens."""
    x = h[:, -1]
    areas = regions(d)
    sec = d.seconds.to_numpy()
    entries = []
    matches = np.zeros((len(d), 5, 5), bool)
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}"
        with np.load(OUT / "smokecenters_local" / (key + ".npz")) as z:
            start, end, bounds = z["start"], z["end"], z["rounds"]
        np.testing.assert_array_equal(start[:, :2], bank[key][:, :2])
        m = d["map"].iloc[ix[0]]
        site_dist = np.stack([tree.query(start[:, 2:])[0] for tree in areas[m]], axis=1)
        for k, sub in d.iloc[ix].groupby("round").indices.items():
            a, b = bounds[k - 1]
            seq = sorted(
                [(t, "start", ent, num) for num, (t, ent, *_) in enumerate(start) if a <= t <= b]
                + [(t, "end", ent, -1) for t, ent, *_ in end if a <= t <= b],
                reverse=True,
            )
            rows = ix[sub]
            state = {}
            for r in rows[np.argsort(sec[rows])]:
                now = a + sec[r] * 64
                while seq and seq[-1][0] <= now:
                    t, kind, entity, num = seq.pop()
                    if kind == "start":
                        state[entity] = num
                    else:
                        state.pop(entity, None)
                for num in state.values():
                    age = now - start[num, 0]
                    if age >= 23 * 64:
                        continue
                    mask = crosses(x[r], [start[num, 2:]])[5:, :5]
                    matches[r] |= mask
                    entries.append((r, age / 64, bank[key][num, 2], site_dist[num], mask))
    np.testing.assert_array_equal(matches, np.load(OUT / "pastview-local.npz")["smoke"][:, -1, 5:, :5])
    return [np.array(a) for a in zip(*entries, strict=True)]


def inputs(d, h, events):
    with np.load(OUT / "pressgrid-local.npz") as z:
        live = z["live"]
        route = z["dist"][..., 0]
        c = z["carrier"]
        np.testing.assert_array_equal(z["ages"], [128, 64, 0])
    x = h[:, -1]
    pre = (~x[:, :, 13].any(1)) & live[:, :5].any(1) & live[:, 5:].any(1)
    row = np.arange(len(x))
    power = np.exp(-route[:, :, -1] / 1200) * live[:, None, :]
    T = power[:, :, :5].sum(2)
    CT = power[:, :, 5:].sum(2)
    # Select by present T mass, never the eventual planted site.
    choice = T.argmax(1)
    other = 1 - choice
    carrier = np.where(c.any(1), (power * c[:, None, :]).sum(2).argmax(1), -1)
    goal = route[row, choice, -1]
    older = route[row, choice, 0]
    progress = (older - goal).clip(-500, 500) / 500
    clock = d.seconds.to_numpy()
    late = np.exp(-np.maximum(115 - clock, 0) / 30)
    pressure = (T - CT)[row, choice] - (T - CT)[row, other]
    speed = np.linalg.norm(x[..., :3] - h[:, -3, :, :3], axis=2).clip(max=260)
    view = np.load(OUT / "pastview-local.npz")
    wall = np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1, 5:, :5].any(3)
    angle = view["view"][:, -1, 5:, :5]
    cone = wall & angle & (view["flash"][:, -1, 5:, None] <= 0)
    hits = view["possible"][:, -5:, 5:, :5]
    seen = hits[:, -1]
    prior = hits[:, :-1].any(1)
    assert not (seen & ~cone).any()
    shots = np.load(OUT / "fireclock-local.npz")["counts"].any(1)

    def total(v):
        return (live * v).reshape(len(x), 2, 5).sum(2)

    base = np.c_[
        clock,
        late,
        total(live),
        total(live) * late[:, None],
        total(x[..., 5]),
        total(x[..., 7]),
        total(speed),
        total(progress),
        total(progress > 0.35),
        total(shots),
        total(goal < 600),
        total(goal < 1100),
        total(goal < 1600),
        c.any(1),
        carrier == choice,
        T[row, choice],
        CT[row, choice],
        T[row, other],
        CT[row, other],
        pressure,
        late * pressure,
        (c * goal).sum(1),
        (c * progress).sum(1),
        (c * (goal < 450)).sum(1),
        np.where(live[:, :5], goal[:, :5], 1.0e4).min(1),
        wall.sum((1, 2)),
        cone.sum((1, 2)),
        seen.sum((1, 2)),
        prior.sum((1, 2)),
    ]
    a, age, team, dist, mask = events
    assert (age >= 0).all()
    chosen = (dist.argmin(1) == choice[a]) & (dist.min(1) <= 850)
    alternate = (dist.argmin(1) == other[a]) & (dist.min(1) <= 850)
    fresh = age < 5
    old = (age >= 5) & (age < 15)
    Tsm = team == 2
    CTsm = team == 3
    assert not (chosen & alternate).any()

    def count(z):
        return np.bincount(a[z], minlength=len(d))

    def by_owner(z):
        return np.c_[count(z & Tsm), count(z & CTsm)]

    def fresh_features(which):
        return np.c_[count(which & fresh), count(which & old), count(which & (age >= 15))]

    allsm = fresh_features(age >= 0)
    owner = np.c_[by_owner(fresh), by_owner(old), by_owner(age >= 15)]
    stage = fresh_features(chosen)
    alt = fresh_features(alternate)

    def locate(which):
        return np.c_[by_owner(which & fresh), by_owner(which & old), by_owner(which & (age >= 15))]

    def ageflip(which):
        # Keep every site, clock, owner and age count. Interaction only.
        return np.c_[by_owner(which & old), by_owner(which & (age >= 15))]

    visible = (mask & cone[a]).any((1, 2))
    ray = (mask & wall[a]).any((1, 2))
    unrelated = (mask & ~wall[a]).any((1, 2)) & ~ray
    assert not (mask & seen[a]).any()

    def screen(which):
        return np.c_[by_owner(chosen & fresh & which), by_owner(chosen & old & which)]

    side = np.c_[allsm, owner]
    context = np.c_[base, side]
    neutral = np.c_[context, stage, alt]
    assign = np.c_[neutral, locate(chosen)]

    # Isolate one signed T-minus-CT ownership interaction without
    # duplicating any aggregate column. Compare the other site also.
    def signed(which):
        z = by_owner(which & fresh)
        return z[:, 0] - z[:, 1]

    forms = dict(
        fresh_signed=np.c_[neutral, signed(chosen)],
        other_signed=np.c_[neutral, signed(alternate)],
        state=base,
        global_smoke=np.c_[base, allsm],
        owner=context,
        site=neutral,
        stale=np.c_[neutral, ageflip(chosen)],
        assigned=assign,
        alternate=np.c_[neutral, locate(alternate)],
        screen=np.c_[assign, screen(visible)],
        hard=np.c_[assign, screen(ray)],
        through_wall=np.c_[assign, screen(unrelated)],
    )
    r = np.flatnonzero(pre)
    attack = count(chosen & fresh & Tsm)
    defend = count(chosen & fresh & CTsm)
    flags = dict(
        all=pre,
        fresh_t=attack > 0,
        fresh_ct=defend > 0,
        old_t=count(chosen & old & Tsm) > 0,
        other_t=count(alternate & fresh & Tsm) > 0,
        many_t=attack >= 2,
        single_t=attack == 1,
        t_only=(attack > 0) & (defend == 0),
        ct_only=(attack == 0) & (defend > 0),
        mixed=(attack > 0) & (defend > 0),
        sight_t=count(chosen & fresh & Tsm & visible) > 0,
        ray_t=count(chosen & fresh & Tsm & ray) > 0,
        no_ray_t=(attack > 0) & (count(chosen & fresh & Tsm & ray) == 0),
        active=(attack + defend) > 0,
        quiet=(attack + defend) == 0,
    )
    return r, {k: v[r] for k, v in forms.items()}, {k: v[r] for k, v in flags.items()}, choice, live


def labels(d, h, r, choice, live):
    """Separate missing 5s links from lack of a surviving runner at +3s."""
    nxt = future(windows(d, h)[0])[5][r]
    valid = nxt >= 0
    np.testing.assert_array_equal(h[nxt[valid], 6, :, :6], h[r[valid], -1, :, :6])
    assert (d.seconds.to_numpy()[nxt[valid]] == d.seconds.to_numpy()[r[valid]] + 5).all()
    # pressgrid masks players dead at +5 s even if alive at +3 s.
    # Recompute +3 s straight-line site distance for all +3 s survivors independently.
    active = h[nxt, 12, :, 5] > 0
    areas = regions(d)
    dist = np.zeros((len(r), 10))
    for m, ix in d.iloc[r].groupby("map").indices.items():
        for s in (0, 1):
            u = ix[valid[ix] & (choice[r[ix]] == s)]
            dist[u] = areas[m][s].query(h[nxt[u], 12, :, :3])[0]
    origin = np.load(OUT / "pressgrid-local.npz")["dist"][r, choice[r], -1, :, 1]
    delta = origin - dist
    advancing = (delta >= 200) & active & live[r] & valid[:, None]
    plant = np.load(OUT / "plantregion-local.npz")["delay"][r]
    assert (plant > 0).all()
    y = dict(
        plant=plant <= 20,
        win=d.win.to_numpy()[r].astype(bool),
        attack=advancing[:, :5].sum(1) >= 2,
        defense=advancing[:, 5:].any(1),
    )
    return y, valid


def forecast(d, r, forms, targets, valid):
    """Fold-specific ridge probabilities, equal windows, no validation data.

    Pool sufficient statistics across designs. All scaling, centering and
    coefficients depend solely on that fold's permitted training rows.
    """
    from exactbridge16 import partners

    n = len(load_forecasts()[0])
    groups = [(np.ones(len(r), bool), ["plant", "win"]), (valid, ["attack", "defense"])]
    result = {k: {} for k in targets}
    for use, keys in groups:
        y = np.column_stack([targets[k][use] for k in keys]).astype(float)
        splits = list(partners(d, r[use], n, "both", True))
        assert (np.sum([test for _, test in splits], 0) == 1).all()
        columns = {}
        cols = []
        indices = {}
        for name, b in forms.items():
            ids = []
            for v in b[use].T:
                key = v.astype(float).tobytes()
                if key not in columns:
                    columns[key] = len(cols)
                    cols.append(v)
                ids.append(columns[key])
            indices[name] = np.asarray(ids)
        x = np.column_stack(cols).astype(float)
        assert np.isfinite(x).all()
        out = {name: np.full_like(y, np.nan) for name in forms}
        for train, test in splits:
            a = x[train]
            avg = a.mean(0)
            scale = a.std(0).clip(min=0.05)
            z = (a - avg) / scale
            u = (x[test] - avg) / scale
            mat = z.T @ z
            cross = z.T @ y[train]
            mean = y[train].mean(0)
            for name, ids in indices.items():
                beta = np.linalg.solve(mat[np.ix_(ids, ids)] + 300 * np.eye(len(ids)), cross[ids])
                out[name][test] = (mean + u[:, ids] @ beta).clip(0.001, 0.999)
        for name, v in out.items():
            assert np.isfinite(v).all()
            for k, p in zip(keys, v.T, strict=True):
                result[k][name] = p
    return result


def report(d, r, flags, targets, pred, valid):
    n = len(load_forecasts()[0])
    refs = dict(
        fresh_signed="site",
        other_signed="site",
        state="state",
        global_smoke="state",
        owner="global_smoke",
        site="owner",
        assigned="site",
        stale="site",
        alternate="site",
        screen="assigned",
        hard="assigned",
        through_wall="assigned",
    )
    for label, z in pred.items():
        keep = valid if label in ("attack", "defense") else r >= 0
        y = targets[label][keep]
        for scope, mask in dict(all=r >= 0, core=r < n, extra=r >= n, active=flags["active"]).items():
            sub = mask[keep]
            if not sub.any():
                continue
            df = d.iloc[r[keep][sub]]
            gain = intervals(df)
            loss = {k: (p[sub] - y[sub]) ** 2 for k, p in z.items()}
            for key, l in loss.items():
                ref = refs[key]
                single = gain(l - loss["fresh_signed"])
                diff = gain(l - loss["assigned"])
                global_gain = gain(loss["state"] - l)
                yield dict(
                    task=label,
                    scope=scope,
                    model=key,
                    ref=ref,
                    n=sub.sum(),
                    rate=y[sub].mean(),
                    mean=z[key][sub].mean(),
                    brier=l.mean(),
                    **gain(loss[ref] - l),
                    signed_gain=single["gain"],
                    signed_low=single["low"],
                    signed_high=single["high"],
                    state_gain=global_gain["gain"],
                    state_low=global_gain["low"],
                    state_high=global_gain["high"],
                    assigned_gain=diff["gain"],
                    assigned_low=diff["low"],
                    assigned_high=diff["high"],
                )


def describe(d, r, flags, targets, valid):
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    for key, mask in flags.items():
        ix = np.flatnonzero(mask)
        if not len(ix):
            continue
        order = ix[np.lexsort((clock[ix], rd[ix]))]
        first = order[np.unique(rd[order], return_index=True)[1]]
        for scope, z in (("windows", ix), ("first", first)):
            ok = z[valid[z]]
            yield dict(
                task="audit",
                scope=scope,
                model=key,
                n=len(z),
                rounds=len(first),
                linked=len(ok),
                plant=targets["plant"][z].sum(),
                win=targets["win"][z].sum(),
                attack=targets["attack"][ok].sum(),
                defense=targets["defense"][ok].sum(),
                clock=clock[z].mean(),
            )


def warnings(d, r, pred, targets):
    """First 20s plant alert per round at each frozen threshold."""
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][r]
    y = targets["plant"]
    for cut in (0.4, 0.6):
        for name, p in pred["plant"].items():
            idx = np.flatnonzero(p >= cut)
            order = idx[np.lexsort((clock[idx], rd[idx]))]
            first = order[np.unique(rd[order], return_index=True)[1]]
            assert np.unique(rd[first]).size == len(first)
            yield dict(
                task="alert",
                scope=str(cut),
                model=name,
                n=len(first),
                rounds=np.unique(rd).size,
                rate=y[first].mean(),
                mean=p[first].mean(),
                plant=y[first].sum(),
                lead5=(y[first] & (delay[first] >= 5)).sum(),
                win=targets["win"][first].sum(),
            )


def main():
    d, h, _, _ = development()
    if len(sys.argv) > 1:
        owners(d, int(sys.argv[1]))
        return
    bank = get_bank(d)
    e = exposures(d, h, bank)
    print("owners", np.unique(e[2], return_counts=True), flush=True)
    r, forms, m, c, live = inputs(d, h, e)
    y, valid = labels(d, h, r, c, live)
    rows = list(describe(d, r, m, y, valid))
    print(pd.DataFrame(rows).query("scope=='first'").to_string(index=False), flush=True)
    pred = forecast(d, r, forms, y, valid)
    table = pd.DataFrame([*rows, *report(d, r, m, y, pred, valid), *warnings(d, r, pred, y)])
    table.round(8).to_csv(OUT / "stagesmoke.csv", index=False)
    print(
        table.query("scope=='all' and model in ['owner','assigned','screen']")[
            ["task", "model", "n", "brier", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
