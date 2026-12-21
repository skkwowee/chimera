"""At the regular pause, price remaining weapon, armor, utility and kit asymmetries.

Use only local development demos and snapshots through the cutoff.
The four --part jobs (0 through 3) build a local-only inventory cache.
Full adds primary weapon, AK/M4/AWP and helmet counts and ties utility
supply to guns, movement, site access and contact. Owner rotates the
utility only among live teammates. Peer moves roles and utility together.
Stale uses 8-second-old utility, restricted to survivors. None of these
controls changes gross counts. A one-step ridge update to a trained
state model, with previously tested tempo, cues and grenade counts,
adjusts Oakmix pool by 0.35 of the fitted log-odds difference. Small
and half use 0.15 and 0.50. Stage fits the same shifts given each
resolution. Joint preserves the four-way resolution probabilities and
fits the requested win margin to feasible bounds. Models and strengths
were explored on overlapping development groups. No confirmation claim.
Then run --split on each panel and --score, or omit both to fit and score.
"""

import argparse
import time

import numpy as np
import pandas as pd
from history16 import OUT, development
from inventory16 import ITEMS, DemoParser, sources
from islegrid16 import FILE, SPLITS
from larchearly16 import LINK, WIN, joint
from marshearly16 import adjust, offsets
from order16 import weights
from passagegrid16 import read
from tidetail16 import intervals

CATS = [
    ("AK-47",),
    ("M4A1-S", "M4A4"),
    ("AWP",),
    ("Galil AR", "FAMAS", "AUG", "SG 553"),
    ("SSG 08", "SCAR-20", "G3SG1"),
    ("MAC-10", "MP9", "MP5-SD", "MP7", "P90", "UMP-45", "PP-Bizon"),
    ("Nova", "MAG-7", "XM1014", "Sawed-Off", "Negev", "M249"),
    ("Desert Eagle", "R8 Revolver"),
    ("Tec-9", "Five-SeveN", "Dual Berettas", "CZ75-Auto", "P250"),
]


def path(split):
    return OUT / f"pineearly-{split}-local.npz"


def get(path, rows, name, h, inv):
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    start = bounds[rows["round"].to_numpy() - 1, 0]
    now = start + 64 * rows.seconds.to_numpy(int)
    fields = ["team_num", "health", "inventory", "active_weapon_name", "has_defuser", "has_helmet"]
    df = DemoParser(str(path)).parse_ticks(fields, ticks=np.unique(np.r_[start, now]).tolist())
    f = df[df.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    ids = {}
    for t in np.unique(start):
        v = f.loc[t]
        team = [sorted(v.index[(v.team_num == s) & (v.health > 0)]) for s in (2, 3)]
        assert list(map(len, team)) == [5, 5]
        ids[t] = team[0] + team[1]
    actors = np.array([ids[t] for t in start], np.uint64)
    index = pd.MultiIndex.from_arrays([np.repeat(now, 10), actors.ravel()])
    a = f.reindex(index)
    hp = a.health.fillna(0).to_numpy()
    np.testing.assert_array_equal(hp.reshape(-1, 10), h)
    val = [bag if isinstance(bag, list) else [] for bag in a.inventory]
    before = np.array([[bag.count(k) for k in ITEMS] for bag in val]) * (hp > 0)[:, None]
    np.testing.assert_array_equal(before.reshape(inv.shape), inv)
    bag = np.array([[bool(set(g) & set(v)) for g in CATS] for v in val])
    active = [a.active_weapon_name.isin(g).to_numpy() for g in CATS]
    out = np.c_[a.has_defuser.eq(True).to_numpy(), a.has_helmet.eq(True).to_numpy(), bag, np.column_stack(active)]
    return (out * (hp > 0)[:, None]).reshape(len(rows), 10, -1).astype("i1")


def extract(part):
    d, h = development()[:2]
    r = read()["r"]
    frame = d.iloc[r].reset_index(drop=True)
    key = frame.series.astype(str) + "/" + frame.demo
    groups = frame.groupby(key).indices
    valid = {name: p for p, name in sources() if name in groups}
    assert len(valid) == len(groups) == 83
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")
    out = []
    rows = []
    for k, (name, ix) in enumerate(groups.items()):
        if k % 4 != part:
            continue
        file = path(f"raw-{k}")
        if not file.exists():
            rec = get(valid[name], frame.iloc[ix], name, h[r[ix], -1, :, 5], inv[r[ix], -1])
            np.savez(file, rows=r[ix], x=rec)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["rows"], r[ix])
            out.append(f["x"])
        rows.append(r[ix])
        if len(out) % 5 == 0:
            print(part, k, len(out), flush=True)
    np.savez(path(f"part-{part}"), r=np.concatenate(rows), x=np.concatenate(out))
    print("done", part, len(out), flush=True)


def read_pine():
    chunks = []
    rows = []
    for k in range(4):
        with np.load(path(f"part-{k}")) as f:
            chunks.append(f["x"])
            rows.append(f["r"])
    r = np.concatenate(rows)
    idx = np.argsort(r)
    r = r[idx]
    assert (np.diff(r) > 0).all()
    return r, np.concatenate(chunks)[idx]


def setup():
    from commitjoint16 import data
    from islegrid16 import I, J
    from marshearly16 import inputs

    z = inputs()
    t = read()
    g, _ = data()
    r, x = read_pine()
    n = len(r)
    for a in (g, z, t):
        np.testing.assert_array_equal(a["r"], r)
    live = g["live"]
    assert not x[~live].any() and not x[:, :5, 0].any()
    assert x[:, :, 2:9].sum(2).max() == x[:, :, 11:].sum(2).max() == 1
    assert not ((x[:, :, 11:] > 0) & (x[:, :, 2:11] == 0)).any()
    x = x.astype("f")
    gear = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[r, 1]
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, -1].astype("f")
    np.testing.assert_array_equal(inv[:, :, 6], x[:, :, 4])
    np.testing.assert_array_equal(inv[:, :, 7], x[:, :, 2])
    np.testing.assert_array_equal(inv[:, :, 8:10].sum(2), x[:, :, 3])
    stock = inv[:, :, 1:6].sum(2)
    smoke = inv[:, :, 1]
    flash = inv[:, :, 2]

    def sums(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    def diff(a):
        b = sums(a)
        return b[:, 0] - b[:, 1]

    def pack(*args):
        return np.column_stack([sums(v) for v in args])

    def signed(*args):
        return np.column_stack([diff(v) for v in args])

    alive = sums(live)
    supply = sums(stock)
    f = z["markers"]
    base = np.c_[t["base"], f["tempo"], f["cues"], supply, supply[:, 0] - supply[:, 1]]
    lead = alive[:, 0] - alive[:, 1]
    sec = g["clock"] / 100
    near = np.exp(-g["route"][:, 0] / 900) * live
    away = np.exp(-g["route"][:, 1] / 900) * live
    active = (g["signals"][:, 1, :, :3].sum(2) > 0) * live
    motion = g["step"][:, 0, -1].clip(0)
    hp = g["health"]
    with np.load(OUT / "edgeboard-local.npz") as f0:
        np.testing.assert_array_equal(f0["r"], r)
        s = f0["state"]
        valid = f0["valid"]
        prox = s[:, :, 0]
        ray = s[:, :, 9]
        line = s[:, :, 2] * (0.25 * prox + ray + 0.4 * f0["forward"][:, :, 0]) * s[:, :, 16]
        activity = (prox + 0.35 * ray + line) * valid
    at = activity.reshape(n, 10, 5).max(2)
    risk = line.reshape(n, 2, 5, 5)[:, ::-1].max(2).reshape(n, 10)
    armor = x[:, :, 1]
    kit = x[:, :, 0]
    rifle = x[:, :, 2:4].sum(2)
    awp = x[:, :, 4]
    gun = x[:, :, 2:9].sum(2)
    short = x[:, :, 7:9].sum(2)
    rookie = x[:, :, 5:7].sum(2)
    pistol = live - gun
    upgraded = x[:, :, 9:11].sum(2) * pistol
    stockp = pistol - upgraded
    assert (stockp >= 0).all()
    long = rifle + awp
    old = gear[:, :, 5] * live
    reach = sums(near)
    adv = reach[:, 0] - reach[:, 1]

    def kits(mask):
        now = sums(mask)[:, 1]
        empty = now == 0
        one = now == 1
        nearest = (mask * near).max(1)
        return np.c_[
            now,
            empty,
            one,
            nearest,
            sums(mask * hp)[:, 1],
            sums(mask * active)[:, 1],
            empty * sec,
            empty * adv,
            empty * lead,
            nearest * reach[:, 0],
        ]

    def econ():
        full = gear[:, :, 2].reshape(n, 2, 5) / 5000
        cash = gear[:, :, 3].reshape(n, 2, 5) / 5000
        return np.c_[
            cash.sum(2),
            cash.min(2),
            cash.max(2),
            full.mean(2),
            full.std(2),
            (full < 0.35).sum(2),
            (cash < 0.2).sum(2),
            (full.mean(2) < 0.55) * (cash.mean(2) < 0.2),
            full.mean(2) * cash.mean(2),
        ]

    budget = econ()
    first = pack((gear[:, :, 12:16].sum(2) > 0), gear[:, :, 4], gear[:, :, 5], gear[:, :, 7:12].sum(2))
    gross = pack(gun, long, armor)
    detail = pack(rifle, awp, rookie, short, upgraded, stockp)
    basic = signed(awp, rifle, short, rookie, upgraded, stockp, armor)
    # Exposure of the two opponents facing each other versus same-side
    # peers. Hold team counts and spatial positions fixed throughout.
    idx = np.arange(n)[:, None]
    peer = np.where(live, g["peer"], np.arange(10))
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(np.arange(10), peer.shape))
    late = g["clock"] >= 60
    duel = activity / np.maximum(activity.reshape(n, 10, 5).sum(2)[:, I], 0.35)

    def role(p, inventory=inv):
        def take(v):
            return v[idx, p]

        sn = take(awp)
        rifle = take(long)
        low = take(short + pistol)
        body = take(armor)
        armed = take(x[:, :, 11:14].sum(2))
        util = take(inventory[:, :, 1:6].sum(2))
        spare = take(inventory[:, :, 1] + inventory[:, :, 2])
        target = body[:, J]

        def weighted(u):
            return diff((u * duel).reshape(n, 10, 5).sum(2))

        match = np.c_[
            weighted(low[:, I] * target),
            weighted(rifle[:, I] * low[:, J]),
            weighted(armed[:, I] * low[:, J]),
            weighted(sn[:, I] * (1 - prox)),
            weighted(low[:, I] * prox),
            weighted(spare[:, I] * sn[:, J]),
            weighted(rifle[:, I] * target),
            weighted(low[:, I] * line),
        ]
        contact = signed(
            sn * near,
            sn * motion,
            sn * at,
            sn * risk,
            sn * hp,
            rifle * active,
            rifle * hp,
            rifle * near,
            rifle * risk,
            low * at,
            low * motion,
            low * risk,
            low * near,
            armed * at,
            armed * near,
            armed * motion,
        )
        resources = signed(
            util * sn,
            util * rifle,
            util * low,
            util * near,
            util * active,
            util * risk,
            spare * motion,
            spare * near,
            util * away,
            util * hp,
            spare * risk,
        )
        return dict(match=match, contact=contact, resources=resources)

    me = np.broadcast_to(np.arange(10), peer.shape)
    good = role(me)
    bad = role(peer)
    reassign = role(me, inv[idx, peer])
    lag = role(me, np.load(OUT / "inventory-local.npy", mmap_mode="r")[r, 0].astype("f") * live[:, :, None])
    force = sums(gun) / alive
    strength = sums(long) / alive
    low = sums(pistol)
    cost = sums(g["gear"]) / alive
    expected = np.c_[force, strength, low, alive, supply / alive, cost]
    cashgap = cost[:, 0] - cost[:, 1]
    spread = force[:, 0] - force[:, 1]
    loaded = strength[:, 0] - strength[:, 1]
    dual = np.c_[cashgap, spread, loaded, diff(armor) / 5]
    crossed = np.c_[
        dual * lead[:, None], dual * sec[:, None], dual * adv[:, None], dual * late[:, None], dual * abs(lead[:, None])
    ]

    def opp(a, b):
        return a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    reply = np.c_[
        opp(supply, strength),
        opp(supply, low),
        opp(sums(smoke), sums(awp)),
        opp(sums(flash), strength),
        opp(sums(armor), low),
        opp(sums(armor), sums(short)),
        opp(sums(armor), sums(rifle)),
        opp(strength, low),
        opp(sums(awp), sums(short)),
        opp(strength, reach),
    ]
    early = gear[:, :, 12:16].sum(2)
    upgrade = pack(long * (early == 0), early * (long == 0), early * stock, kit)
    groups = dict(
        base=base,
        gross=gross,
        resources=good["resources"],
        detail=detail,
        kit=kits(kit),
        match=good["match"],
        contact=good["contact"],
        anchor=kits(old),
        budget=budget,
        first=first,
        basic=basic,
        expected=expected,
        reply=reply,
        cross=crossed,
        upgrade=upgrade,
    )
    raw = np.column_stack(list(groups.values())).astype("f")
    assert np.isfinite(raw).all()
    col = {}
    j = 0
    for k, v in groups.items():
        col[k] = np.arange(j, j + v.shape[1])
        j += v.shape[1]
    allroles = list(good)
    scope = {k: np.r_[col["base"], q] for k, q in col.items() if k != "base"}
    sides = ["gross", "detail", "kit"]
    for key, keys in dict(
        arms=sides,
        roles=allroles,
        duels=["contact", "match"],
        team=sides + ["budget", "reply", "cross"],
        price=["reply", "expected", "cross"],
        body=["kit", "basic"],
        heavy=sides + allroles,
        full=["gross", "resources"],
        force=["expected", "reply"],
        roster=["gross", "detail"],
        frozen=["first", "budget", "anchor"],
    ).items():
        scope[key] = np.concatenate([col["base"]] + [col[k] for k in keys])
    for k, v in dict(
        guns=col["gross"][:2],
        long=col["gross"][2:4],
        helmet=col["gross"][4:],
        awp=col["detail"][2:4],
        pistol=col["detail"][8:],
        kit_count=col["kit"][:3],
        cash=col["budget"][:6],
    ).items():
        scope[k] = np.r_[col["base"], v]
    scope["supply_role"] = np.r_[col["base"], col["resources"][:3]]
    scope["supply_move"] = np.r_[col["base"], col["resources"][3:]]
    scope["gear_role"] = np.r_[col["base"], col["gross"], col["resources"][:3]]
    scope["gear_move"] = np.r_[col["base"], col["gross"], col["resources"][3:]]
    np.testing.assert_array_equal(scope["full"], np.arange(len(scope["full"])))
    controls = {
        "owner": (col["resources"], reassign["resources"]),
        "peer": (col["resources"], bad["resources"]),
        "stale": (col["resources"], lag["resources"]),
        "center": (col["resources"], np.zeros_like(lag["resources"])),
    }
    return z, raw, col["base"], scope, controls


def fit(parts, split):
    z, raw, shared, scope, swaps = parts
    start = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    names = z["frame"].series.to_numpy()
    target = z["target"]
    masks = [z["r"] >= 0, target == 0, target == 1, target >= 2]
    bank = {k: np.full((use.sum(), len(masks)), np.nan) for k in [*scope, *swaps]}
    for n, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(names[a]) & set(names[b])
        train = raw[a]
        loc = train.mean(0)
        sd = train.std(0).clip(0.08)
        x = ((raw - loc) / sd).clip(-5, 5).astype("f")
        control = {k: (i, ((v[b] - loc[i]) / sd[i]).clip(-5, 5)) for k, (i, v) in swaps.items()}
        for j, m in enumerate(masks):
            shift = offsets(x, z["y"], a & m, b, shared, scope, control)
            for k, v in shift.items():
                bank[k][b[use], j] = v
        if n % 20 == 0:
            print(split, n, round(time.perf_counter() - start, 2), flush=True)
    assert all(np.isfinite(v).all() for v in bank.values())
    np.savez(path(split), r=z["r"][use], **bank)
    print(split, round(time.perf_counter() - start, 2), flush=True)


def predict(split, policy, r, bank):
    with np.load(OUT / f"oakmix-{split}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prior = f["pool"]
    baseline = prior @ WIN
    flow = prior @ LINK
    pred = {"pool": baseline}
    for k, x in bank.items():
        pred[k] = adjust(baseline, 0.35 * x[:, 0])
    value = prior[:, [1, 3, 5]] / prior.reshape(len(r), 3, 2).sum(2).clip(1e-12)
    mass = prior.reshape(len(r), 3, 2).sum(2)
    for k in ["gross", "resources", "full", "peer", "stale", "kit", "helmet", "arms", "heavy"]:
        pred["stage_" + k] = (mass * adjust(value, 0.35 * bank[k][:, 1:])).sum(1)
    for k in ["gross", "resources", "full", "helmet", "peer", "stale", "owner"]:
        pred["half_" + k] = adjust(baseline, 0.5 * bank[k][:, 0])
        pred["small_" + k] = adjust(baseline, 0.15 * bank[k][:, 0])
    for k in ["resources", "supply_role", "supply_move"]:
        pred["add_" + k] = adjust(baseline, 0.35 * (bank["gross"][:, 0] + bank[k][:, 0]))
    raw = pred["full"]
    pred["avg"] = (pred["gross"] + raw) * 0.5
    # Compare delivered coherent win probabilities after preserving
    # the pooled resolution distribution and live win log-odds gap.
    output = {}
    for k in [
        "pool",
        "gross",
        "full",
        "avg",
        "peer",
        "stale",
        "add_resources",
        "resources",
        "helmet",
        "owner",
        "half_full",
        "half_peer",
        "half_owner",
        "half_stale",
    ]:
        coherent = prior if k == "pool" else joint(flow, value[:, :2], pred[k])
        output[k] = coherent
        pred["joint_" + k] = coherent @ WIN
    np.savez(OUT / f"pineearly-{split}-{policy}-local.npz", r=r, **output)
    return pred


def report():
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            bank = dict(f)
        r = bank.pop("r")
        frame = d.iloc[r].reset_index(drop=True)
        y = frame.win.to_numpy(int)
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        for policy in ("clock", "review"):
            pred = predict(split, policy, r, bank)
            main = [
                "pool",
                "gross",
                "resources",
                "full",
                "stale",
                "peer",
                "avg",
                "helmet",
                "add_resources",
                "supply_role",
                "supply_move",
                "owner",
                "joint_half_full",
                "joint_full",
                "joint_avg",
                "joint_add_resources",
            ]
            for scope, sel in [("all", r >= 0), ("first", first), ("early", frame.seconds.to_numpy() <= 30)]:
                sub = frame.iloc[sel]
                w = weights(sub) if policy == "review" else np.ones(len(sub)) / len(sub)
                names = list(pred) if scope == "all" else main
                losses = {k: np.square(pred[k][sel] - y[sel]) for k in names}
                pairs = [("pool", k) for k in names if k not in ("pool", "joint_pool")]
                pairs.extend(
                    [
                        ("gross", "full"),
                        ("stale", "full"),
                        ("peer", "full"),
                        ("owner", "full"),
                        ("resources", "full"),
                        ("supply_role", "resources"),
                        ("supply_move", "resources"),
                        ("helmet", "gross"),
                    ]
                )
                if scope == "all":
                    pairs.extend(
                        [
                            ("anchor", "kit"),
                            ("stage_full", "full"),
                            ("stage_peer", "stage_full"),
                            ("half_peer", "half_full"),
                            ("small_peer", "small_full"),
                            ("gross", "gear_role"),
                            ("gross", "gear_move"),
                            ("joint_peer", "joint_full"),
                            ("joint_stale", "joint_full"),
                            ("joint_owner", "joint_full"),
                            ("joint_half_owner", "joint_half_full"),
                        ]
                    )
                base = np.column_stack([losses[a] for a, b in pairs])
                new = np.column_stack([losses[b] for a, b in pairs])
                stats = intervals(sub, w, base - new)
                stats.update(base=w @ base, score=w @ new, gain=w @ (base - new))
                if scope == "all":
                    e = intervals(sub.assign(series=sub.event), w, base - new)
                    stats.update(event_low=e["series_low"], event_high=e["series_high"])
                for i, (a, b) in enumerate(pairs):
                    rows.append(
                        dict(
                            split=split,
                            policy=policy,
                            scope=scope,
                            ref=a,
                            model=b,
                            n=len(sub),
                            **{k: data[i] for k, data in stats.items()},
                            before=w @ pred[a][sel],
                            after=w @ pred[b][sel],
                            observed=w @ y[sel],
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "pineearly.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and split=='strict' and model=='full'").to_string(index=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=int, choices=range(4))
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    args = parser.parse_args()
    if args.part is not None:
        extract(args.part)
        return
    if args.split or not args.score:
        z = setup()
        if args.split:
            fit(z, args.split)
            return
        for split in SPLITS:
            fit(z, split)
    report()


if __name__ == "__main__":
    main()
