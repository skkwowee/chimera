"""Roselite. What happens after a trade?

Development only. Start at the tick of every strict opposing firearm
return kill within 96 ticks after the victim gun-killed a teammate of
the trader. Credit only the most recent such death per return kill.
Use this observed prefix, no future event, to select anchors. Score
all active situations with a trader and at least one enemy still alive.

All inputs end at the trade. Freeze pose, flash and smoke cues while
projecting movement at the last observed velocity. Static geometry blocks
eye paths. Compare reversed motion, current pose, shuffled weapon clocks
a surrogate trader from the same team and removing recent shot and step
emissions. These emissions do not identify what a player heard. These replay estimates do
not establish perception or intent. Later deaths, hits and wins are
labels only. Round end stops observation. A new strict trade is an
opposing firearm kill of the trader within another 96 ticks.

The next casualty is the trader, another teammate, an opponent or none
within +128. Ties are resolved in ascending victim-slot order. Net uses
all casualties of those now living through +320. Compare direct round
forecasts with conditional training prices averaged over predicted first
casualty or five-second net. Strict separates teams, event and map.
Intervals resample series pairs at fixed scores. Two complete analyses
share a single in-memory reading of trade clocks and raw poses.
"""

import filecmp
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from estuarygun16 import COLS, DemoParser, sources
from focalcover16 import cast
from history16 import OUT, development
from pectolitevalue16 import ar, bu, c, j, jo, logistic, w
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured

FILE = Path(os.environ["BRAUNITE_CACHE"]) / "ch16-ref-roselitevalue.csv"
REPORT = OUT / "roselitevalue.csv"
POSE = [
    "X",
    "Y",
    "Z",
    "yaw",
    "pitch",
    "health",
    "armor_value",
    "current_equip_value",
    "active_weapon_ammo",
    "shots_fired",
    "is_scoped",
    "duck_amount",
    "accuracy_penalty",
    "is_in_reload",
    "flash_duration",
]


def trades():
    d, _, _, _ = development()
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    r, t, u, v, g, k, _ = events.T
    active = (k == 1) & (g == 1) & (u >= 0) & (v >= 0) & (u // 5 != v // 5)
    recent = {}
    records = []
    for rr, tt, i, jj in zip(r[active], t[active], u[active], v[active], strict=True):
        previous = recent.get((rr, jj))
        if previous is not None:
            tick, victim = previous
            if 0 < tt - tick <= 96 and victim != i:
                records.append((rr, tt, i, jj, tick, victim))
        recent[rr, i] = (tt, jj)
    z = np.array(records)
    print("detected", len(z), len(np.unique(z[:, 0])))
    return d, events, z


def scan(d, z):
    rows = d.iloc[z[:, 0]].reset_index(drop=True)
    ids = rows.series.astype(str) + "/" + rows.demo
    groups = ids.groupby(ids).indices
    files = {key: path for path, key in sources() if key in groups}
    assert set(groups) == set(files)
    n = len(z)
    start = np.zeros(n, int)
    pose = np.empty((n, 3, 10, len(POSE)), "f")
    stats = np.empty((n, 10, len(COLS)), "f")
    items = np.empty((n, 10), "U48")
    fields = list(dict.fromkeys(["team_num", "active_weapon_name", *POSE, *COLS]))
    born = time.monotonic()
    for count, (key, ix) in enumerate(groups.items(), 1):
        bounds = np.load(OUT / "smokecenters_local" / (key.replace("/", "_") + ".npz"))["rounds"]
        s = bounds[rows.iloc[ix]["round"].to_numpy(int) - 1, 0]
        start[ix] = s
        t = z[ix, 1, None] + np.array([-16, -8, 0])
        parser = DemoParser(str(files[key]))
        table = parser.parse_ticks(fields, ticks=np.unique(np.r_[s, t.ravel()]).tolist())
        table = table[table.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        for first in np.unique(s):
            roster = table.loc[first]
            order = [
                a for team in (2, 3) for a in sorted(roster.index[(roster.team_num == team) & (roster.health > 0)])
            ]
            assert len(order) == 10
            keep = s == first
            use = ix[keep]
            part = table.reindex(pd.MultiIndex.from_product([t[keep].ravel(), order]))
            now = part[POSE].fillna(0).to_numpy(dtype="f").reshape(len(use), 3, 10, -1)
            pose[use] = now
            stats[use] = part[COLS].to_numpy(dtype="f", na_value=np.nan).reshape(len(use), 3, 10, -1)[:, -1]
            items[use] = part.active_weapon_name.fillna("").str.lower().to_numpy().reshape(len(use), 3, 10)[:, -1]
        if count % 10 == 1 or count == len(groups):
            print("parsed", count, len(groups), round(time.monotonic() - born, 2))
    return pose, stats, items, start


def sample(world, z, pose, stats, items, start):
    r, t, b, f, prior, v = z.T
    ri = np.arange(len(r))
    live = pose[:, -1, :, 5] > 0
    same = b[:, None] // 5 == np.arange(10) // 5
    eligible = live[ri, b] & ~live[ri, f] & ~live[ri, v] & (live & ~same).any(1)
    take = np.flatnonzero(eligible)
    print("eligible", len(take), live[ri, b].sum(), live[ri, f].sum(), live[ri, v].sum())
    assert len(take) > 500
    frame = world.iloc[r[take]].reset_index(drop=True)
    frame["seconds"] = (t[take] - start[take]) / 64
    out = dict(r=r, t=t, b=b, f=f, v=v, old=t - prior, same=same, live=live, x=pose, stats=stats, items=items)
    return frame, {k: y[take] for k, y in out.items()}


def labels(frame, z, events):
    r, t, b = z["r"], z["t"], z["b"]
    n = len(r)
    i = np.arange(n)
    a, ev = c.window(events, r, t - 97, 417)
    _, clock, src, dst, gun, kind, hp = ev.T
    dt = clock - t[a]
    ok = (src >= 0) & (dst >= 0) & (src // 5 != dst // 5) & (gun == 1)
    death = (kind == 1) & (dst >= 0)
    damage = (kind == 0) & (hp > 0) & ok
    ally = z["same"][a, src]

    def recent(mask):
        old = (dt <= 0) & (src >= 0) & mask
        last = np.full((n, 10), -999)
        np.maximum.at(last, (a[old], src[old]), dt[old])
        return np.exp(last / 32)

    shot = recent((kind == 2) & (gun == 1))
    foot = recent(kind == 3)
    harm = recent(damage & (dst == b[a]))

    def future(mask, actor=src):
        new = (dt > 0) & (dt <= 320) & (actor >= 0) & mask
        x = np.full((n, 10), 999)
        np.minimum.at(x, (a[new], actor[new]), dt[new])
        return x

    died = future(death, dst)
    assert np.all((died == 999) | z["live"])
    killer = future(death & ok & (dst == b[a]))
    hits = future(damage & (dst == b[a]))
    fire = future(damage & (src == b[a]))
    traded = killer.min(1)
    gone = died[i, b]
    next_death = died.min(1)
    who = died.argmin(1)
    code = np.where(next_death > 128, 0, np.where(who == b, 1, np.where(z["same"][i, who], 2, 3)))
    net = np.sum((died <= 320) * np.where(z["same"], -1, 1), axis=1)
    win = frame.win.to_numpy() == (b < 5)
    reply = future(death & ok & ally & (dst == killer.argmin(1)[a]) & (dt > traded[a]) & (dt <= traded[a] + 96))
    cascade = (traded <= 96) & (reply.min(1) <= 192)
    y = dict(
        trade=traded <= 96,
        hit=hits.min(1) <= 64,
        fire=fire.min(1) <= 64,
        dead128=gone <= 128,
        dead320=gone <= 320,
        first=code == 1,
        down=net < 0,
        up=net > 0,
        win=win,
        cascade=cascade,
    )
    info = dict(
        shot=shot,
        foot=foot,
        harm=harm,
        code=code,
        net=np.sign(net) + 1,
        killer=killer,
        hits=hits,
        death=died,
        traded=traded,
        next=next_death,
    )
    print("observed", {k: int(v.sum()) for k, v in y.items()}, np.bincount(code))
    return y, info


def lanes(frame, z):
    pose = z["x"]
    now = pose[:, -1]
    live = z["live"]
    opponent = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    active = opponent & live[:, None, :] & live[:, :, None]
    velocity = (now[:, :, :3] - pose[:, -2, :, :3]) / 8
    cloud = clouds(frame)
    flash = (now[:, :, 14] > 8 / 64) & (now[:, :, 14] != pose[:, -2, :, 14])
    out = np.zeros((len(frame), 10, 10, 7), "f")
    for name, index in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        r, b = np.nonzero(live[index])
        a, i, jj = np.nonzero(active[index])
        eye = w.h.eye(now[index[r], b])
        for l, steps in enumerate((0, 16, 32, 64, -16, -32, -64)):
            pos = now[index].copy()
            if steps:
                delta = steps * velocity[index[r], b]
                valid = clear(scene, eye, eye + delta)
                pos[r, b, :3] += delta * valid[:, None]
            u = pos[a, i]
            v = pos[a, jj]
            torso = v[:, :3].copy()
            torso[:, 2] += 45 - 14 * v[:, 11]
            smoke = obscured(cloud, index[a], w.h.eye(u), torso)
            out[index[a], i, jj, l] = cast(scene, u, v).mean(1) * ~smoke * ~flash[index[a], i]
        del mesh, scene, tri
    return out


def features(frame, z, info, lines):
    n = len(frame)
    idx = np.arange(n)
    x = z["x"][:, -1]
    b = z["b"]
    live, own = z["live"], z["same"]
    friend = own & live
    enemy = ~own & live
    items = z["items"].copy()
    items[np.isin(items, ["ump-45", "mp5-sd", "mp5sd", "pp-bizon"])] = "mp9"
    kit = bu.loadout(z, z["stats"], items)
    ready = kit[:, :, 5]
    hp = (x[:, :, 5] / 100).clip(0, 1)
    control = c.rotate(live)
    swap = control[idx, b]

    def team(side):
        return np.column_stack(
            [side.sum(1), (hp * side).sum(1), ((x[:, :, 7] > 2898) * side).sum(1), (x[:, :, 6] * side).sum(1) / 100]
        )

    base = np.c_[team(friend), team(enemy), b < 5, frame.seconds.to_numpy() / 100]
    distance = c.norm(x[:, :, None, :3] - x[:, None, :, :3])
    near = np.exp(-distance / 700)
    align = np.exp(-j.e.angles(x[:, :, None], x[:, None, :], w.h.face(x)[:, :, None]) / 12)
    pace = c.norm(x[:, :, :3] - z["x"][:, -2, :, :3]) / 30

    def build(trader, key):
        target = np.arange(10) == trader[:, None]
        others = friend & ~target
        clock = ready[idx[:, None], control] if key == "wrong" else ready
        sight = lines[:, :, :, 0]
        if key == "current":
            forward = sight
        else:
            forward = lines[:, :, :, 4:7].mean(3) if key == "reverse" else lines[:, :, :, 1:4].mean(3)
        danger = near * align * (0.25 + 0.75 * clock[:, :, None])
        pressure = (0.45 * sight + 0.55 * forward) * danger

        def take(pair):
            return pair[idx, :, trader]

        def show(pair):
            return pair[idx, trader, :]

        row = np.stack(
            [
                take(near),
                take(align),
                show(align),
                pace,
                clock,
                info["shot"] * (key != "silent"),
                info["foot"] * (key not in ("silent", "nosteps")),
                hp,
                take(danger),
                show(danger),
                take(sight),
                show(sight),
                take(pressure),
                show(pressure),
                take(forward),
                show(forward),
                info["harm"],
                (pressure * others[:, None, :]).max(2),
                (pressure * others[:, :, None]).max(1),
            ],
            2,
        )
        trader_state = np.c_[
            hp[idx, trader],
            x[idx, trader, 6] / 100,
            clock[idx, trader],
            pace[idx, trader],
            z["old"] / 96,
            friend.sum(1),
            enemy.sum(1),
            (near[idx, trader] * others).max(1),
        ]
        active = row * enemy[:, :, None]
        pool = np.c_[base, trader_state, active.max(1), active.sum(1) / 3]
        actor = np.concatenate([row, np.broadcast_to(trader_state[:, None, :], (n, 10, trader_state.shape[1]))], 2)
        return pool, actor

    pooled = dict(stock=base)
    local = {}
    for key in ("ready", "current", "wrong", "reverse", "swap", "silent", "nosteps"):
        pooled[key], local[key] = build(swap if key == "swap" else b, key)
    return base, pooled, local, enemy


FAMILIES = ("ready", "current", "wrong", "reverse", "swap", "silent", "nosteps")


def norm(q):
    return q / q.sum(1, keepdims=True).clip(1e-10)


def fit(data, y, info, cv):
    stock, pooled, local, enemy = data
    rows = np.arange(len(stock))
    code, net = info["code"], info["net"]
    target = np.column_stack(list(y.values()))
    raw = np.c_[target, np.eye(4)[code], np.eye(3)[net]]
    x, k = bu.shared(pooled, np.empty((len(rows), 0)))
    pred = ar.fit(x, k, raw, cv, rows)
    out = {tag: {name: v[:, i] for name, v in pred.items()} for i, tag in enumerate(y)}
    first = {name: norm(v[:, -7:-3]) for name, v in pred.items()}
    balance = {name: norm(v[:, -3:]) for name, v in pred.items()}
    branches = {name: [] for name in k}
    for state in range(4):
        fold = cv[0] & (code == state), cv[1]
        forecast = ar.fit(x, k, np.eye(3)[net], fold, rows)
        for name, q in forecast.items():
            branches[name].append(norm(q))
    price = jo.table(cv, stock, code, y["win"], np.eye(4)[:, 1:])
    later = jo.table(cv, stock, net, y["win"], np.eye(3)[:, [0, 2]])
    joint = np.c_[np.repeat(np.eye(4)[:, 1:], 3, 0), np.tile(np.eye(3)[:, [0, 2]], (4, 1))]
    value = jo.table(cv, stock, code * 3 + net, y["win"], joint)
    out["win"]["baseline"] = jo.table(cv, stock, np.zeros(len(rows), int), y["win"], np.empty((1, 0)))[:, 0]
    staged = {}
    for name, q in first.items():
        both = q[:, :, None] * np.stack(branches[name], 1)
        staged[name] = both.sum(1)
        out["win"]["cause_" + name] = (q * price).sum(1)
        out["win"]["margin_" + name] = (balance[name] * later).sum(1)
        out["win"]["joint_" + name] = (both.reshape(len(stock), -1) * value).sum(1)
    for name, q in staged.items():
        balance["stage_" + name] = q
        out["down"]["stage_" + name] = q[:, 0]
    out["cause"] = first
    out["net"] = balance
    r, b = np.nonzero(enemy)
    truth = info["killer"][r, b] <= 96
    named = {}
    for name in FAMILIES:
        q = logistic(local[name][r, b], cv, r, truth, np.ones(len(rows), bool))
        prob = np.zeros_like(enemy, float)
        prob[r, b] = q
        total = prob.sum(1).clip(max=1)
        named[name] = norm(prob) * total[:, None]
        out["trade"]["person_" + name] = total
    out["named"] = named
    return out


def observations(rows, z, frame, y, info):
    all_ = np.ones(len(frame), bool)
    first = np.zeros(len(frame), bool)
    first[np.unique(z["r"], return_index=True)[1]] = True
    outcomes = np.column_stack(list(y.values()))
    masks = dict(
        overall=all_,
        returned=y["trade"],
        kept=~y["dead128"],
        killed=y["dead128"],
        fast=z["old"] <= 32,
        late=z["old"] > 64,
        equal=(z["live"] & z["same"]).sum(1) == (z["live"] & ~z["same"]).sum(1),
    )
    masks.update({"event" + str(i): info["code"] == i for i in range(4)})
    for mode, keep in (("all", all_), ("first", first)):
        for tag, ok in masks.items():
            ix = ok & keep
            if ix.sum() < 5:
                continue
            val = outcomes[ix]
            band = c.intervals(frame.loc[ix], np.ones(ix.sum()), val)
            for col, key in enumerate(y):
                rows.append(
                    dict(
                        split="observed",
                        scope=mode,
                        task=key,
                        model=tag,
                        n=ix.sum(),
                        positive=val[:, col].sum(),
                        observed=val[:, col].mean(),
                        series_low=band["series_low"][col],
                        series_high=band["series_high"][col],
                    )
                )


def diagnostics(rows, frame, z, s, y, info, out, enemy):
    n = len(frame)
    i = np.arange(n)
    b = z["b"]
    now = z["x"][:, -1]
    dist = c.norm(now[:, :, :3] - now[i, b, None, :3])
    nearest = np.where(enemy, dist, np.inf).argmin(1)
    winner = info["killer"].argmin(1)
    ix = np.flatnonzero(y["trade"] & (enemy.sum(1) >= 2))
    ix = ix[np.unique(z["r"][ix], return_index=True)[1]]
    choices = {k: q.argmax(1) for k, q in out["named"].items()}
    choices["nearest"] = nearest
    match = np.column_stack([v[ix] == winner[ix] for v in choices.values()]).astype(float)
    gain = match[:, [0]] - match
    ci = c.intervals(frame.iloc[ix], np.ones(len(ix)), gain)
    for col, tag in enumerate(choices):
        rows.append(
            dict(
                split=s,
                scope="qualifying",
                task="rank",
                model="ready",
                ref=tag,
                n=len(ix),
                score=match[:, 0].mean(),
                base=match[:, col].mean(),
                gain=gain[:, col].mean(),
                lead=np.median(info["traded"][ix]) / 64,
                series_low=ci["series_low"][col],
                series_high=ci["series_high"][col],
            )
        )
    if s != "strict":
        return
    for task, key, lead in (
        ("trade", "person_ready", info["traded"]),
        ("trade", "ready", info["traded"]),
        ("dead128", "ready", info["death"][i, b]),
    ):
        for cut in (0.2, 0.3, 0.4, 0.5, 0.6):
            q = out[task][key]
            take = np.flatnonzero(q >= cut)
            take = take[np.unique(z["r"][take], return_index=True)[1]]
            if len(take) < 8:
                continue
            good = y[task][take]
            ci = c.intervals(frame.iloc[take], np.ones(len(take)), good[:, None])
            rows.append(
                dict(
                    split="alert",
                    scope="first",
                    model=key,
                    task=task,
                    n=len(take),
                    cut=cut,
                    forecast=q[take].mean(),
                    observed=good.mean(),
                    positive=good.sum(),
                    miss=(~good).sum(),
                    lead=np.median(lead[take[good]]) / 64 if good.any() else None,
                    series_low=ci["series_low"][0],
                    series_high=ci["series_high"][0],
                )
            )
    for tag, mask in dict(
        right=y["trade"] & (choices["ready"] == winner) & (nearest != winner),
        missed=y["trade"] & (choices["ready"] != winner),
        safe=~y["dead128"],
        chain=y["cascade"],
    ).items():
        take = np.flatnonzero(mask)
        if not len(take):
            continue
        ii = take[out["trade"]["person_ready"][take].argmax()]
        f = frame.iloc[ii]
        print(
            tag,
            f.pair,
            f["map"],
            f["round"],
            z["t"][ii],
            "v f b",
            z["v"][ii],
            z["f"][ii],
            b[ii],
            "near selected killer",
            nearest[ii],
            choices["ready"][ii],
            winner[ii] if y["trade"][ii] else None,
            "p",
            round(out["trade"]["person_ready"][ii], 3),
            "return",
            info["traded"][ii],
            "net",
            info["net"][ii] - 1,
            "win",
            y["win"][ii],
        )


def evaluate(d, events, records, pose, stats, items, start, dest):
    born = time.monotonic()
    frame, z = sample(d, records, pose, stats, items, start)
    y, info = labels(frame, z, events)
    lines = lanes(frame, z)
    data = features(frame, z, info, lines)
    print("coverage", len(frame), frame.series.nunique(), frame["map"].nunique(), len(np.unique(z["r"])))
    truth = dict(y, cause=np.eye(4)[info["code"]], net=np.eye(3)[info["net"]], named=info["killer"] <= 96)
    rows = []
    observations(rows, z, frame, y, info)
    for s, cv in ar.groups(d, dict(r=z["r"], frame=frame)):
        out = fit(data, y, info, cv)
        for key, q in out.items():
            primary = dict(
                win=["joint_ready", "margin_ready", "baseline"],
                trade=["person_ready", "ready"],
                net=["stage_ready", "ready"],
            ).get(key, ["ready"])
            c.assess(rows, z, frame, s, key, truth[key], q, primary)
        diagnostics(rows, frame, z, s, y, info, out, data[-1])
        print(
            s,
            round(time.monotonic() - born, 1),
            {tag: round(float(np.mean((y["win"] - q) ** 2)), 6) for tag, q in out["win"].items()},
        )
    tab = pd.DataFrame(rows)
    assert not tab.duplicated(["split", "scope", "task", "model", "ref", "cut"]).any()
    tab.to_csv(dest, index=False, float_format="%.9f")
    print(len(tab), round(time.monotonic() - born, 2))


def study(*pack):
    for dest in (FILE, REPORT):
        evaluate(*pack, dest)
    assert filecmp.cmp(FILE, REPORT, shallow=False)
    print("verified")


def main():
    pack = trades()
    study(*pack, *scan(pack[0], pack[2]))


if __name__ == "__main__":
    main()
