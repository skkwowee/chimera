"""What does each team's utility supply and recent expenditure imply?

Use the last eight seconds of inventory, last two seconds of equipment
and present approach pressure on all 24,968 development preplant clocks.
An inventory decrease on a surviving player may be a throw or a drop.
A held grenade or bomb is a preparation cue and not proof of intent.
All geometric and inventory features are omniscient replay summaries.

Test how current teammate movement relates to utility expenditure,
gun readiness near a potential contact and proximity to the target site.
Keep earlier tempo and cue summaries in every fitted nuisance regression.
Refit within every training split. Only predictions on excluded series
are used for comparisons. The probability changes are one Newton step
using training-only curvature, overlaid at half strength on Marsh combo.
No held forecast enters the training loss or defines a subset.

The exploratory bridge uses team-level shifts to the four resolution
masses and surviving supply composition to update total win probability.
Blend pools the team and interaction shifts and uses coarser team utility
counts. Both aim to hold the prior plant/continuation win log-odds gap,
clipping the win target only at the required bounds. The 'both' variant
starts with North hold_old. These choices follow development comparisons.
For direct winner updates the nuisance design includes economy and gear.

Run each --split and then --score, or omit arguments for a full run.
"""

import argparse
import time

import numpy as np
import pandas as pd
from commitjoint16 import data
from history16 import OUT, development
from islegrid16 import FILE, SPLITS
from larchearly16 import COL, LINK, WIN
from larchearly16 import joint as reconcile
from marshearly16 import adjust, direction, inputs, offsets
from order16 import weights
from passagegrid16 import read
from tidetail16 import intervals


def path(split):
    return OUT / f"oakearly-{split}-local.npz"


def setup(z):
    g, _ = data()
    r = g["r"]
    np.testing.assert_array_equal(z["r"], r)
    n = len(r)
    live = g["live"]
    c = g["carrier"]
    history = np.load(OUT / "inventory-local.npy", mmap_mode="r")[r].astype(np.int8)
    item = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[r].astype(bool)
    np.testing.assert_array_equal(c, history[:, -1, :, 0])
    inv = history[:, -1].astype("f")
    used = (-np.diff(history[..., 1:6], axis=1)).clip(0).astype("f") * live[:, None, :, None]
    with np.load(OUT / "edgeboard-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        s = f["state"]
        threat = (s[:, :, 2] * (s[:, :, 0] + s[:, :, 9]) * s[:, :, 16] * f["valid"]).reshape(n, 2, 5, 5)
        exposure = threat[:, ::-1].max(2).reshape(n, 10)
    idx = np.arange(n)[:, None]
    peer = np.where(live, g["peer"], np.arange(10))
    np.testing.assert_array_equal(np.sort(peer, axis=1), np.broadcast_to(np.arange(10), peer.shape))
    now = item[:, -1]
    alert = g["signals"][:, 1, :, :3].sum(2) > 0
    loaded = (now[..., 0] >= 4) & (now[..., 1] > 0) & (now[..., 2] == 0) & live
    busy = (now[..., 0] == 2) & live
    equip = (now[..., 0] == 3) & c
    knife = (now[..., 0] == 1) & live

    def total(x):
        return (x * live).reshape(n, 2, 5).sum(2)

    def members(x):
        return np.repeat(total(x), 5, axis=1) - x

    def pack(*values):
        return np.column_stack([total(x) for x in values])

    def holder(x):
        return (x * c).sum(1)

    supply = inv[..., 1:6].sum(2)
    stock = pack(
        inv[..., 1],
        inv[..., 2],
        inv[..., 3],
        inv[..., 4:6].sum(2),
        supply == 0,
        supply >= 3,
        inv[..., 6],
        inv[..., 7:10].sum(2),
    )
    oldstock = history[:, 0].astype("f")
    oldcount = oldstock[..., 1:6].sum(2)
    stocked = pack(
        oldstock[..., 1], oldstock[..., 2], oldstock[..., 3], oldstock[..., 4:6].sum(2), oldcount == 0, oldcount >= 3
    )
    # Compare total surplus versus composition, including a signed
    # attacker minus defender contrast and matched earlier inventory.
    net = stock[:, 0:12:2] - stock[:, 1:12:2]
    total_supply = total(supply)
    totals = np.c_[total_supply, total_supply[:, 0] - total_supply[:, 1]]
    drawn = pack(
        loaded,
        knife,
        busy,
        now[..., 2] == 1,
        loaded & (now[..., 1] <= 3),
        (item[..., 0] == 2).any(1),
        loaded & ((item[..., 0] == 2).any(1)),
    )
    bomb = np.c_[
        holder(equip),
        holder(zone[:, -1]),
        holder(knife),
        holder(busy),
        holder(history[:, -5, :, 0] == 0),
        holder((zone[:, -5:]).sum(1) / 5),
        holder(equip * (item[:, -3, :, 0] == 3)),
        holder(c * loaded),
        holder(exposure),
    ]

    def pulse(v):
        amount = v.sum(1)
        spent = amount.sum(2)
        count = total(spent > 0)
        return np.c_[
            pack(amount[..., 0], amount[..., 1], amount[..., 2:].sum(2), spent >= 2),
            count,
            count >= 2,
            count[:, 0] * count[:, 1],
        ]

    wave = pulse(used[:, -4:])
    earlier = pulse(used[:, -8:-4])
    prior = pulse(used[:, :-4])
    current = used[:, -4:].sum((1, 3)) > 0
    old = used[:, -8:-4].sum((1, 3)) > 0

    def pair(spent, assignment, site):
        near = np.exp(-g["route"][:, site] / 900) * live
        move = g["step"][:, site, -1].clip(min=0) * live
        adv = near * move
        gun = loaded[idx, assignment]
        util = busy[idx, assignment]
        ready = knife[idx, assignment]
        wave = spent[idx, assignment]
        help_gun = members(near * gun)
        support = members(adv * gun)
        second = members(wave)
        back = members(util)
        return np.c_[
            pack(
                wave * near,
                wave * adv,
                wave * alert,
                util * near,
                util * exposure,
                gun * exposure,
                gun * alert,
                ready * adv,
                ready * exposure,
                wave * support,
                util * support,
                adv * gun * second,
                near * gun * back,
                near * util * help_gun,
                adv * gun * back,
                adv * gun * alert,
                near * (1 - gun) * exposure,
            ),
            holder(move * second),
            holder(help_gun),
            holder(support),
            holder(second),
            holder(near * back),
            holder(equip * help_gun),
            holder(adv * help_gun),
            holder(near * gun),
        ]

    ids = np.broadcast_to(np.arange(10), peer.shape)
    own = pair(current, ids, 0)
    other = pair(current, peer, 0)
    lag = pair(old, ids, 0)
    opposite = pair(current, ids, 1)
    m = z["markers"]
    prior_x = np.c_[z["base"], m["current"], m["tempo"], m["cues"]]
    value = read()["base"]
    # Win regressions use the existing equipment and economy design.
    # Keep the two nuisance designs separate when estimating shifts.
    winner_x = np.c_[value, m["tempo"], m["cues"]]
    width = max(prior_x.shape[1], winner_x.shape[1])
    prior_x = np.pad(prior_x, ((0, 0), (0, width - prior_x.shape[1])))
    winner_x = np.pad(winner_x, ((0, 0), (0, width - winner_x.shape[1]))).astype("f")
    blocks = dict(
        base=prior_x,
        stock=stock,
        drawn=drawn,
        bomb=bomb,
        prior=prior,
        wave=wave,
        pair=own,
        lagged=stocked,
        net=net,
        totals=totals,
    )
    x = np.column_stack(list(blocks.values())).astype("f")
    assert np.isfinite(x).all()
    groups = {}
    at = 0
    for k, v in blocks.items():
        groups[k] = np.arange(at, at + v.shape[1])
        at += v.shape[1]
    scope = {}
    for k, parts in dict(
        stock=["stock"],
        drawn=["drawn"],
        bomb=["bomb"],
        prior=["prior"],
        wave=["wave"],
        pair=["pair"],
        recent=["wave", "prior"],
        hand=["drawn", "bomb"],
        utility=["drawn", "wave", "prior", "pair"],
        team=["stock", "drawn", "bomb", "prior", "wave"],
        full=list(blocks)[1:7],
        lagged=["lagged"],
        net=["net"],
        totals=["totals"],
    ).items():
        scope[k] = np.concatenate([groups["base"], *[groups[h] for h in parts]])
    scope["supply"] = np.r_[groups["base"], groups["stock"][:12]]
    scope["grenades"] = np.r_[groups["base"], groups["stock"][:8]]
    scope["scarce"] = np.r_[groups["base"], groups["stock"][8:12]]
    scope["screen"] = np.r_[groups["base"], groups["stock"][:4]]
    scope["explosive"] = np.r_[groups["base"], groups["stock"][4:8]]
    scope["weapon"] = np.r_[groups["base"], groups["stock"][12:]]
    scope["c4"] = np.r_[groups["base"], groups["bomb"][:2]]
    scope["change"] = np.r_[groups["base"], groups["wave"], groups["drawn"], groups["bomb"]]
    scope["spent"] = np.r_[groups["base"], groups["wave"], groups["drawn"], groups["prior"]]
    # Peer and site swaps retain all team marginals, including stock,
    # timing and active C4. Lag substitutes only the expenditure wave.
    controls = {
        "peer": (groups["pair"], other),
        "alternate": (groups["pair"], opposite),
        "lag": (np.r_[groups["wave"], groups["pair"]], np.c_[earlier, lag]),
    }
    return x, groups["base"], scope, controls, winner_x


def fit(z, parts, split):
    begin = time.perf_counter()
    with np.load(FILE) as f:
        np.testing.assert_array_equal(z["r"], f["r"])
        tr, te = f[split + "_train"], f[split + "_test"]
    use = te.any(0)
    np.testing.assert_array_equal(te.sum(0), use)
    group = z["frame"].series.to_numpy()
    resolved = z["target"] > 0
    plant = z["target"] == 1
    end = z["target"] >= 2
    tasks = [
        (z["left"] > 15, resolved),
        (resolved, plant),
        (end, z["y"]),
        (z["r"] >= 0, z["y"]),
        (~resolved, z["y"]),
        (plant, z["y"]),
    ]
    raw, shared, scope, swaps, winner_x = parts
    print(split, raw.shape, flush=True)
    bank = {k: np.full((use.sum(), len(tasks)), np.nan) for k in [*scope, *swaps]}
    for j, (a, b) in enumerate(zip(tr, te, strict=True)):
        assert not set(group[a]) & set(group[b])
        u = raw[a]
        mean = u.mean(0)
        sd = u.std(0).clip(0.08)
        x = ((raw - mean) / sd).clip(-5, 5).astype("f")
        control = {k: (i, ((v[b] - mean[i]) / sd[i]).clip(-5, 5)) for k, (i, v) in swaps.items()}
        for l, (mask, y) in enumerate(tasks):
            if l == 3:
                u = winner_x[a]
                x[:, : len(shared)] = ((winner_x - u.mean(0)) / u.std(0).clip(0.08)).clip(-5, 5)
            delta = offsets(x, y, a & mask, b, shared, scope, control)
            for k, v in delta.items():
                bank[k][b[use], l] = v
        if j % 20 == 0:
            print(split, j, round(time.perf_counter() - begin, 2), flush=True)
    assert all(np.isfinite(v).all() for v in bank.values())
    np.savez(path(split), r=z["r"][use], **bank)
    print(split, round(time.perf_counter() - begin, 2), flush=True)


def laws(split, policy, r, delta):
    with np.load(OUT / f"marshearly-{split}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        prior = f["combo"]
    joint = {"marsh": prior}
    direct = {"marsh": prior @ WIN}
    base = prior @ LINK
    live = prior.reshape(len(r), 3, 2)[:, :2, 1] / base[:, :2].clip(1e-12)
    for k, x in delta.items():
        p = direction(base, x * 0.5)
        d = adjust(live, x[:, 4:6] * 0.5)
        joint[k] = np.c_[
            p[:, 0] * (1 - d[:, 0]), p[:, 0] * d[:, 0], p[:, 1] * (1 - d[:, 1]), p[:, 1] * d[:, 1], p[:, 2:]
        ]
        joint["flow_" + k] = prior * (p / base.clip(1e-12))[:, COL]
        direct[k] = adjust(direct["marsh"], 0.5 * x[:, 3])
    with np.load(OUT / f"northearly-{split}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        joint["north"] = f["hold_old"]
    joint["bridge"] = reconcile(joint["team"] @ LINK, live, direct["supply"])
    joint["coarse"] = reconcile(joint["team"] @ LINK, live, direct["totals"])
    for name, ref in [("blend", "marsh"), ("both", "north")]:
        old = joint[ref]
        q = old @ LINK
        p = direction(q, 0.25 * (delta["team"] + delta["full"]))
        u = old[:, [1, 3]] / q[:, :2].clip(min=1e-12)
        joint[name] = reconcile(p, u, adjust(old @ WIN, 0.5 * delta["totals"][:, 3]))
    return joint, direct


def report():
    t = read()
    d = development()[0]
    rows = []
    for split in SPLITS:
        with np.load(path(split)) as f:
            bank = dict(f)
        r = bank.pop("r")
        ix = np.searchsorted(t["r"], r)
        np.testing.assert_array_equal(t["r"][ix], r)
        frame = d.iloc[r].reset_index(drop=True)
        y = frame.win.to_numpy(int)
        mark = t["y15"][ix]
        event = mark - (mark >= 2)
        truth = np.eye(6)[np.where(event < 2, 2 * event + y, 2 + event)]
        np.testing.assert_array_equal(truth @ WIN, y)
        first = ~frame.duplicated(["series", "demo", "round"]).to_numpy()
        for policy in ("clock", "review"):
            v, direct = laws(split, policy, r, bank)
            primary = ["marsh", "team", "full", "bridge", "blend", "north", "both"]
            np.savez(OUT / f"oakearly-{split}-{policy}-local.npz", r=r, **{k: v[k] for k in primary})
            for law in v.values():
                np.testing.assert_allclose(law.sum(1), 1, atol=1e-7)
                assert law.min() >= -1e-8
            score = {k: q for k, q in v.items() if not k.startswith("flow_")}
            q = {k: p @ LINK for k, p in score.items()}
            winner = {k: p @ WIN for k, p in v.items()}
            winner.update({"direct_" + k: q for k, q in direct.items() if k != "marsh"})
            tests = {
                "resolution": (q, truth @ LINK),
                "win": (winner, y),
                "joint": (score, truth),
                "plant": ({k: p[:, 1] for k, p in q.items()}, event == 1),
                "end": ({k: p[:, 2:].sum(1) for k, p in q.items()}, event >= 2),
            }

            for scope, sel in [("all", r >= 0), ("first", first), ("prefix30", frame.seconds.to_numpy() <= 30)]:
                sub = frame.iloc[sel]
                mode = "clock" if policy == "clock" and scope == "all" else "round"
                w = np.ones(len(sub)) / len(sub) if mode == "clock" else weights(sub)
                for task, (banked, target) in tests.items():
                    if scope != "all" and task not in ["resolution", "win"]:
                        continue
                    names = list(banked) if scope == "all" else primary
                    pairs = [("marsh", k) for k in names if k != "marsh"]
                    pairs.extend([("north", "both"), ("team", "full"), ("bridge", "blend")])
                    if scope == "all":
                        pairs.extend(
                            [
                                ("peer", "full"),
                                ("alternate", "full"),
                                ("lag", "full"),
                                ("c4", "bomb"),
                                ("bomb", "team"),
                                ("stock", "team"),
                                ("lagged", "supply"),
                            ]
                        )
                        if task == "win":
                            pairs.extend([("direct_lagged", "direct_supply"), ("direct_totals", "direct_supply")])
                    losses = {k: np.square(banked[k][sel] - target[sel]).reshape(len(w), -1).sum(1) for k in names}
                    base = np.column_stack([losses[a] for a, b in pairs])
                    score = np.column_stack([losses[b] for a, b in pairs])
                    stats = intervals(sub, w, base - score)
                    stats.update(base=w @ base, score=w @ score, gain=w @ (base - score))
                    if scope == "all" and task in ["resolution", "win"]:
                        e = intervals(sub.assign(series=sub.event), w, base - score)
                        stats.update(event_low=e["series_low"], event_high=e["series_high"])
                    for i, (a, b) in enumerate(pairs):
                        cal = {}
                        if target.ndim == 1:
                            cal = dict(before=w @ banked[a][sel], after=w @ banked[b][sel], observed=w @ target[sel])
                        rows.append(
                            dict(
                                split=split,
                                policy=policy,
                                scope=scope,
                                weighting=mode,
                                task=task,
                                ref=a,
                                model=b,
                                n=len(w),
                                **{k: vals[i] for k, vals in stats.items()},
                                **cal,
                            )
                        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "oakearly.csv", index=False, float_format="%.10f")
    print(out.query("scope=='all' and split=='strict' and model=='blend' and ref=='marsh'").to_string(index=False))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    args = p.parse_args()
    if args.split or not args.score:
        z = inputs()
        parts = setup(z)
        if args.split:
            fit(z, parts, args.split)
            return
        for split in SPLITS:
            fit(z, parts, split)
    report()


if __name__ == "__main__":
    main()
