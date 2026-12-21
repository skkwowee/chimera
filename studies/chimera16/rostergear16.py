"""Weapon acquisition after casualties at the observed +15s or plant checkpoint.
Development only. At a preplant death forecast the side of the first local
pickup of the same gun family in 1..192 ticks (radius 250), given survivors
on both sides. Equal earliest ticks count as neither, even within one team.
No conditioning on future survival. No post-round pickups. Stale positions
and held guns use the last regular pause strictly before death, 1..320 ticks
old. A 10% threshold is per casualty, not a first alert per round.
Separately estimate T round odds at observed plant or +15 checkpoints.
Survivor windows overlap and exclude rounds already over without a plant.
Old holds survivors' starting gear fixed, cash updates only gear value,
items only gun families and kits. Current updates both. All models exclude
both teams, event and map. Intervals resample series or event with frozen
predictions and no multiplicity adjustment. This is a retrospective study.
Inventories give end states. Pickup events provide timing
for same-type gains. No reliable item ID links an object to a prior owner.
"""

import numpy as np
import pandas as pd
from anchorgrid16 import group, labels
from history16 import DEST, OUT, development, load_forecasts
from inventory16 import ITEMS, DemoParser, sources
from passagegrid16 import read

GUNS = ["awp", "ak47", "m4a1_silencer", "m4a1", "defuser"]


def inventory(z):
    return np.array([[v in w for v in ITEMS[6:10]] if isinstance(w, list) else [False] * 4 for w in z.inventory])


def extract(path, key, frame):
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    log = np.load(DEST / "clock_local" / (key + ".npy"))[:, 0]
    parser = DemoParser(str(path))
    events = dict(parser.parse_events(["item_pickup", "player_death"], player=["X", "Y", "Z"]))
    pickup = events["item_pickup"]
    pickup = pickup[pickup.item.isin(GUNS)].drop_duplicates(["tick", "user_steamid", "item"])
    deaths = events["player_death"]
    sample = np.unique(
        np.r_[bounds[:, 0], bounds[np.isfinite(log), 0] + log[np.isfinite(log)], deaths.tick.to_numpy() - 1]
    ).astype(int)
    raw = parser.parse_ticks(
        ["team_num", "health", "inventory", "has_defuser", "X", "Y", "Z"], ticks=sample[sample >= 0].tolist()
    )
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    bank = []
    drops = []
    pickups = []
    for k, sub in frame.groupby("round"):
        s, e = bounds[k - 1]
        row = sub.index.min()
        order = raw.loc[s]
        ids = [i for team in (2, 3) for i in sorted(order.index[(order.team_num == team) & (order.health > 0)])]
        assert len(ids) == 10
        if np.isfinite(log[k - 1]):
            z = raw.reindex(pd.MultiIndex.from_product([[int(s + log[k - 1])], ids]))
            guns = inventory(z)
            hp = z.health.fillna(0).to_numpy()
            kit = z.has_defuser.to_numpy(dtype=float, na_value=0)
            bank.append(np.c_[np.full(10, row), np.arange(10), hp, kit, guns])
        for item in deaths[(deaths.tick > s) & (deaths.tick <= e)].itertuples():
            user = int(item.user_steamid)
            if user not in ids:
                continue
            z = raw.reindex(pd.MultiIndex.from_tuples([(item.tick - 1, user)]))
            guns = inventory(z)[0]
            kit = z.has_defuser.to_numpy(dtype=float, na_value=0)[0]
            loc = z[["X", "Y", "Z"]].to_numpy()[0]
            drops.append([row, item.tick - s, ids.index(user), *loc, *guns, kit, z.health.iloc[0]])
        for item in pickup[(pickup.tick > s) & (pickup.tick <= e)].itertuples():
            user = int(item.user_steamid)
            if user not in ids:
                continue
            pickups.append(
                [row, item.tick - s, ids.index(user), item.user_X, item.user_Y, item.user_Z, GUNS.index(item.item)]
            )
    return dict(
        plant=np.concatenate(bank),
        deaths=np.array(drops, float).reshape(-1, 12),
        items=np.array(pickups, float).reshape(-1, 7),
    )


def archive(d):
    folder = OUT / "rostergear_local"
    folder.mkdir(exist_ok=True)
    names = d.series.astype(str) + "/" + d.demo
    groups = d.groupby(names).indices
    cache = []
    for path, name in sources():
        if name not in groups:
            continue
        key = name.replace("/", "_")
        file = folder / (key + ".npz")
        if not file.exists():
            z = extract(path, key, d.iloc[groups[name]])
            np.savez_compressed(file, **z)
            print(len(cache) + 1, key, len(z["items"]), flush=True)
        with np.load(file) as z:
            cache.append(dict(z))
    assert len(cache) == len(groups)
    return {k: np.concatenate([v[k] for v in cache]) for k in cache[0]}


def checkpoints(d, h, t, z, ar):
    # Collapse three overlapping looks at each plant to its longest interval.
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    first = np.full(rd.max() + 1, len(d))
    np.minimum.at(first, rd, np.arange(len(d)))
    choose = z["valid"] & (~z["plant"] | (t["delay"] > 10))
    r = z["r"][choose]
    key = first[rd[r]]
    plant = z["plant"][choose]
    later = pd.MultiIndex.from_arrays([rd, sec]).get_indexer(pd.MultiIndex.from_arrays([rd[r], sec[r] + 15]))
    assert (later[~plant] >= 0).all()
    bank = np.zeros((len(d), 10, 8))
    a = ar["plant"]
    bank[a[:, 0].astype(int), a[:, 1].astype(int)] = a
    post = bank[key[plant]]
    alive = z["alive"][choose]
    np.testing.assert_array_equal(post[:, :, 2] > 0, alive[plant])
    np.testing.assert_array_equal(post[:, :, 3].astype(bool) & alive[plant], z["kit"][choose][plant])
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 6:10] > 0
    kit = np.load(OUT / "kits-local.npy", mmap_mode="r")[:, -1].astype(bool)
    guns = inv[later]
    guns[plant] = post[:, :, 4:].astype(bool)

    def classify(w, k):
        return np.stack([w[:, :, 0], w[:, :, 1], w[:, :, 2:].any(2), k], axis=2) & alive[:, :, None]

    start = sec[r] * 64
    stop = start + 64 * np.where(plant, t["delay"][choose], 15)
    assert np.equal(stop, stop.astype(int)).all()
    return dict(
        r=r,
        key=key,
        plant=plant,
        later=later,
        alive=alive,
        start=start,
        stop=stop,
        old=classify(inv[r], kit[r]),
        new=classify(guns, z["kit"][choose]),
        gear=z["gear"][choose] * alive,
        prior=h[r, -1, :, 7] * alive / 5000,
        hp=z["hp"][choose] * alive,
        near=z["near"][choose],
        losses=group(z["before"][choose] & ~alive),
        y=t["win"][choose].astype(float),
    )


def turnover(b, rows):
    live = b["alive"]
    old = b["old"][:, :, :3].any(2)
    new = b["new"][:, :, :3].any(2)
    ally = b["losses"].repeat(5, axis=1) > 0
    enemy = b["losses"][:, ::-1].repeat(5, axis=1) > 0
    benefit = (b["gear"] - b["prior"]) >= 0.19999
    for stage, sel in dict(plant=b["plant"], live=~b["plant"]).items():
        for a in [True, False]:
            for e in [True, False]:
                m = sel[:, None] & live & (ally == a) & (enemy == e)
                ct = m & (np.arange(10) >= 5)
                rows.append(
                    dict(
                        test="survivors",
                        stage=stage,
                        ally_down=a,
                        rival_down=e,
                        n=m.sum(),
                        no_gun=(m & ~old).sum(),
                        gain_gun=(m & ~old & new).sum(),
                        gain_1000_gun=(m & ~old & new & benefit).sum(),
                        lost_gun=(m & old & ~new).sum(),
                        no_kit=(ct & ~b["old"][:, :, 3]).sum(),
                        gain_kit=(ct & ~b["old"][:, :, 3] & b["new"][:, :, 3]).sum(),
                        lost_kit=(ct & b["old"][:, :, 3] & ~b["new"][:, :, 3]).sum(),
                    )
                )


def pickups(d, b, ar, rows):
    # Use matching item family. Demo pickup logs may alias both M4s.
    events = {}
    for key, t, j, x, y, z, c in ar["items"]:
        events.setdefault((key, j, [0, 1, 2, 2, 3][int(c)]), []).append((t, x, y, z))
    deaths = {}
    for row in ar["deaths"]:
        if row[-1] > 0:
            deaths.setdefault(row[0], []).append(row)
    found = {}
    missing = []
    shown = set()
    for i, j, c in zip(*np.where(b["new"] & ~b["old"])):
        key = b["key"][i]
        pick = [item for item in events.get((key, j, c), []) if b["start"][i] < item[0] <= b["stop"][i]]
        if not pick:
            missing.append(c)
            continue
        tick, *loc = max(pick)
        token = (key, tick, j, c)
        if token in found:
            continue
        prev = []
        reverse = []
        for row in deaths.get(key, []):
            same = [row[6], row[7], max(row[8:10]), row[10]][c]
            if not same or row[2] == j:
                continue
            gap = np.linalg.norm(row[3:6] - loc)
            if not gap <= 250:
                continue
            dt = tick - row[1]
            if 0 < dt <= 192:
                prev.append((row[2], dt, gap))
            if -192 <= dt < 0:
                reverse.append(row)
        found[token] = dict(
            item=c,
            ally=len(prev) == 1 and prev[0][0] // 5 == j // 5,
            enemy=len(prev) == 1 and prev[0][0] // 5 != j // 5,
            more=len(prev) > 1,
            reverse=bool(reverse),
            first=not b["old"][i, j, :3].any(),
        )
        if found[token]["ally"] and (c == 3 or found[token]["first"]) and c not in shown:
            shown.add(c)
            print("example", d.iloc[key][["series", "demo", "round"]].tolist(), j, c, tick, prev[0], "winT", b["y"][i])
    log = pd.DataFrame(found.values())
    for c, kind in enumerate(["awp", "ak47", "m4", "kit"]):
        v = log[log["item"] == c]
        rows.append(
            dict(
                test="unique_pickups",
                stage=kind,
                n=len(v),
                missing_window=missing.count(c),
                gain_windows=np.count_nonzero(b["new"][:, :, c] & ~b["old"][:, :, c]),
                prior_ally=v.ally.sum(),
                prior_enemy=v.enemy.sum(),
                multiple=v.more.sum(),
                future_near=v.reverse.sum(),
                prior_ally_first=(v.ally & v["first"]).sum(),
            )
        )


def recover(d, h, t, ar, rows):
    # At an observed preplant death use only the decedent's last pose,
    # identities already dead and survivor inventories/poses 1-320 ticks old.
    # Target is a nearby same-family pickup, not verified object transfer.
    from breachdrop16 import predict
    from exactbridge16 import partners
    from order16 import weights
    from pressmatch16 import compare

    sec = d.seconds.to_numpy() * 64
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    lead = {key: v for key, v in pd.Series(t["r"]).groupby(rd[t["r"]])}
    ticks = {k: v.to_numpy() for k, v in lead.items()}
    plant = dict(zip(rd[t["r"]], sec[t["r"]] + 64 * t["delay"]))
    events = {}
    for key, tm, j, x, y, z, c in ar["items"]:
        events.setdefault((key, [0, 1, 2, 2, 3][int(c)]), []).append((tm, j, x, y, z))
    out = []
    for key, sub in pd.DataFrame(ar["deaths"]).groupby(0):
        g = rd[int(key)]
        if g not in ticks:
            continue
        anchors = ticks[g]
        anchors = anchors[np.argsort(sec[anchors])]
        deaths = sub.to_numpy()
        for death in deaths:
            now, j = death[1:3]
            if now >= plant[g] or death[-1] <= 0 or not np.isfinite(death[3:6]).all():
                continue
            prior = anchors[sec[anchors] < now]
            if not len(prior) or now - sec[prior[-1]] > 320:
                continue
            r = prior[-1]
            alive = h[r, -1, :, 5] > 0
            alive[deaths[deaths[:, 1] <= now, 2].astype(int)] = False
            if not alive[:5].any() or not alive[5:].any():
                continue
            types = [death[6], death[7], max(death[8:10])]
            if sum(types) != 1:
                continue
            c = np.argmax(types)
            nearest = []
            same = False
            for tm, p, x, y, z in events.get((key, c), []):
                if now <= tm <= now + 192 and p != j and np.linalg.norm(death[3:6] - [x, y, z]) <= 250:
                    if tm == now:
                        same = True
                    else:
                        nearest.append((tm, p))
            if same:
                continue
            nearest.sort()
            tied = len(nearest) > 1 and nearest[0][0] == nearest[1][0]
            label = -1 if tied or not nearest else int(nearest[0][1] // 5 != j // 5)
            out.append(
                (
                    r,
                    now,
                    j,
                    death[3:6],
                    c,
                    alive,
                    label,
                    nearest[0][0] - now if label >= 0 else -1,
                    nearest[0][1] if label >= 0 else -1,
                )
            )
    r, now, j, pos, c, alive, y, lag, picker = map(np.asarray, zip(*out))
    s = j[:, None] // 5 == np.arange(10) // 5
    prior = h[r, -1]
    has = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1, :, 6:10].any(2)

    def agg(x):
        return np.c_[(alive * s * x).sum(1), (alive * ~s * x).sum(1)]

    base = np.c_[
        j < 5,
        c == 0,
        c == 1,
        now / 64,
        (now - sec[r]) / 320,
        agg(1),
        agg(has),
        agg(prior[:, :, 7] / 5000),
        agg(prior[:, :, 5] / 100),
    ]
    dist = np.linalg.norm(pos[:, None] - prior[:, :, :3], axis=2)
    score = np.exp(-dist / 400)
    location = np.c_[base, agg(score), agg(score**2)]
    # Cycle the gun indicators among living players per side. One survivor
    # implies no possible swap and identical features for that side.
    wrong = has.copy()
    for k in range(len(r)):
        for side in (s[k], ~s[k]):
            slots = np.flatnonzero(alive[k] & side)
            wrong[k, slots] = has[k, np.roll(slots, 1)]
    designs = dict(
        roster=base,
        distance=location,
        assigned=np.c_[location, agg(score * has), agg(score**2 * has)],
        rotated=np.c_[location, agg(score * wrong), agg(score**2 * wrong)],
    )
    target = np.c_[y == 0, y == 1].astype(float)
    n = len(load_forecasts()[0])
    groups = list(partners(d, r, n, "both", True))
    p = {key: predict(x, target, groups) for key, x in designs.items()}
    for a, name in enumerate(["fallen_ally", "fallen_enemy"]):
        for ref, method in [("roster", "distance"), ("distance", "assigned"), ("rotated", "assigned")]:
            f = d.iloc[r].reset_index(drop=True)
            row = compare(f, target[:, a], p[ref][:, a], p[method][:, a], weights(f))
            print(name, ref, method, len(y), target[:, a].sum(), row["gain"], row["series_low"], row["series_high"])
            rows.append(
                dict(test="death_pickup", stage=name, control=ref, model=method, hits=target[:, a].sum(), **row)
            )
        for scope, m in dict(core=r < n, extra=r >= n).items():
            f = d.iloc[r[m]].reset_index(drop=True)
            row = compare(f, target[m, a], p["rotated"][m, a], p["assigned"][m, a], weights(f))
            rows.append(
                dict(
                    test="death_pickup_" + scope,
                    stage=name,
                    control="rotated",
                    model="assigned",
                    hits=target[m, a].sum(),
                    **row,
                )
            )
        examples = np.flatnonzero((y == a) & (lag >= 32) & (p["assigned"][:, a] >= 0.1))
        if len(examples):
            ix = examples[p["assigned"][examples, a].argmax()]
            print(
                "illustration",
                name,
                d.iloc[r[ix]][["series", "demo", "round"]].tolist(),
                now[ix],
                j[ix],
                c[ix],
                picker[ix],
                lag[ix],
                p["assigned"][ix, a],
                p["rotated"][ix, a],
            )
        for method in ("distance", "assigned", "rotated"):
            sel = p[method][:, a] >= 0.1
            rows.append(
                dict(
                    test="alert_10pct",
                    stage=name,
                    model=method,
                    n=sel.sum(),
                    hits=target[sel, a].sum(),
                    forecast=p[method][sel, a].sum(),
                    lead_half=((lag >= 32) & sel & (y == a)).sum(),
                    unique_rounds=len(np.unique(rd[r[sel]])),
                )
            )


def value(d, b, t, rows):
    from breachdrop16 import predict
    from exactbridge16 import partners
    from order16 import weights
    from pressmatch16 import compare

    n = len(load_forecasts()[0])
    r = b["r"]
    plant = b["plant"]
    y = b["y"]
    groups = list(partners(d, r, n, "both", True))
    count = group(b["alive"])
    hp = group(b["hp"])
    left = (115 - b["stop"] / 64) * (~plant)
    later = b["later"][~plant]
    k = np.searchsorted(t["r"], later)
    np.testing.assert_array_equal(t["r"][k], later)
    pressure = np.zeros((len(r), 6))
    pressure[~plant] = t["base"][k, -6:]
    base = np.c_[
        count,
        hp,
        hp / count,
        b["losses"],
        plant,
        group(b["near"]),
        left,
        left**2,
        (left <= 15) & ~plant,
        count * plant[:, None],
        pressure,
    ]

    def assets(gear, items):
        guns = items[:, :, :3].any(2)
        kit = items[:, :, 3]
        return np.c_[
            group(gear),
            group(gear) / count,
            group(guns),
            group(guns * b["hp"]),
            group(items[:, :, 0]),
            kit.sum(1),
            kit.any(1) * plant,
            group(gear * b["near"]),
        ]

    current = assets(b["gear"], b["new"])
    stale = assets(b["prior"], b["old"])
    matched = assets(b["gear"], b["old"])
    updated = assets(b["prior"], b["new"])
    designs = dict(
        roster=base,
        old=np.c_[base, stale],
        current=np.c_[base, current],
        cash=np.c_[base, matched],
        items=np.c_[base, updated],
    )
    scores = {k: predict(x, y[:, None], groups)[:, 0] for k, x in designs.items()}
    changed = (b["new"] != b["old"]).any((1, 2))
    newgun = (~b["old"][:, :, :3].any(2) & b["new"][:, :, :3].any(2)).any(1)
    newkit = (b["new"][:, :, 3] & ~b["old"][:, :, 3]).any(1)
    for phase, mask in dict(
        all=r >= 0,
        plant=plant,
        live=~plant,
        core=r < n,
        extra=r >= n,
        changed=changed,
        newgun=newgun,
        newkit=newkit,
        plantkit=plant & newkit,
    ).items():
        f = d.iloc[r[mask]]
        if f.series.nunique() < 3:
            continue
        for ref, name in [
            ("roster", "old"),
            ("old", "current"),
            ("cash", "current"),
            ("old", "items"),
            ("old", "cash"),
        ]:
            row = compare(f, y[mask], scores[ref][mask], scores[name][mask], weights(f))
            rows.append(dict(test="T_win", stage=phase, control=ref, model=name, **row))
            if ref == "old" and name == "current":
                print(phase, len(f), row["base"], row["brier"], row["gain"], row["series_low"], row["series_high"])


def main():
    d, h = development()[:2]
    ar = archive(d)
    z = labels()
    t = read()
    np.testing.assert_array_equal(z["r"], t["r"])
    b = checkpoints(d, h, t, z, ar)
    rows = []
    turnover(b, rows)
    pickups(d, b, ar, rows)
    print(pd.DataFrame(rows).to_string(index=False))
    recover(d, h, t, ar, rows)
    value(d, b, t, rows)
    pd.DataFrame(rows).to_csv(OUT / "rostergear.csv", index=False, float_format="%.11g")


if __name__ == "__main__":
    main()
