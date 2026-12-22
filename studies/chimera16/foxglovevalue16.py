"""Foxglove. Can defenders retrieve a kit in time after a gun kill?

Primary before scoring. Directed vs Elderberry Detour on all ongoing
postplant gun kills after elimination of the last T, scored as T-win
Brier. Directed replaces only the two legs to a possible kit and back to
the planter location. Keep priors and tempo assumptions identical. Blend
averages route and straight forecasts. Mixed uses straight lines under
225 units. These physical forecasts have no outcome fit. Wipe rows
repeat across split panels, so score them only once.

Potential kits are represented by the final live position of a defender
who owned a kit at plant and died by the kill clock. This misses earlier
and later changes, and can include unavailable or already collected kits.
The center of a nav area and the planter are position proxies. Compare
the proxy with actual future demo item_pickup defuser reports through
round end and check whether a collector later completes the defuse.
A simultaneous nonstep player_sound is metadata, not proof of audibility.
Where no sound stream exists no coincident message is counted.
No future reports enter the predictors. Audit rare successful pickups
and failures before drawing conclusions from the price shift.

Secondary tests. Fit a forecast of any future kit pickup on all ongoing
postplant kills and the narrower clocks with a possible kit and an
unequipped defender. Test straight vs directed and prior motion vs
opposite motion, with a reflected release control. The risk models use
only legal outer training labels. Prior and fitted estimates are offline
development results. Intervals use paired series resampling and omit
training and selection uncertainty. Repriced restricts to wiped clocks with absolute Detour vs Physics
probability change above .05. Repeated clocks can label a single
pickup several times. First takes one postplant kill per round.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from dahliavalue16 import (
    CACHE,
    ITEM,
    OUT,
    DemoParser,
    design,
    development,
    evaluate,
    first,
    fit,
    folds,
    intercept,
    read,
    sources,
)
from elderberryvalue16 import history
from pairpaths16 import graph
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit

LOG = OUT / "foxglovevalue-events-local.npz"


def events(d):
    groups = d.groupby(["series", "demo"]).indices
    jobs = {k: p for p, k in sources() if any(str(s) + "/" + a == k for s, a in groups)}
    assert len(jobs) == len(groups) == 83
    records = []
    # Local anonymous actor codes. Only event evidence for later scoring.
    for m, ((s, a), ids) in enumerate(groups.items()):
        key = str(s) + "/" + a
        path = OUT / f"foxglovevalue-events-{m}-local.npz"
        if path.exists():
            with np.load(path) as f:
                records.extend(f["rows"].tolist())
            continue
        log = dict(
            DemoParser(str(jobs[key])).parse_events(
                ["item_pickup", "bomb_defused", "player_sound"], player=["X", "Y", "Z", "team_num"]
            )
        )
        item = log["item_pickup"]
        pickup = item[(item.item == "defuser") & (item.user_team_num == 3)].drop_duplicates(["tick", "user_steamid"])
        sounds = log.get(
            "player_sound",
            pd.DataFrame(dict(step=np.empty(0, bool), user_team_num=[], tick=[], user_steamid=[], radius=[])),
        )
        sounds = sounds[(~sounds.step) & (sounds.user_team_num == 3)]
        heard = {
            (int(t), str(p)): int(radius)
            for t, p, radius in sounds[["tick", "user_steamid", "radius"]].dropna().itertuples(index=False, name=None)
        }
        start, end = np.load(OUT / "smokecenters_local" / f"{s}_{a}.npz")["rounds"].T
        roster = {}
        lookup = {d["round"].iat[k]: k for k in ids[::-1]}
        rows = []
        for kind, tab in [(1, pickup), (2, log.get("bomb_defused", pd.DataFrame()))]:
            for e in tab.itertuples():
                j = np.searchsorted(start, e.tick, side="right") - 1
                if j < 0 or j + 1 not in lookup or e.tick > end[j] or pd.isna(e.user_steamid):
                    continue
                player = str(e.user_steamid)
                actor = roster.setdefault(player, len(roster))
                rows.append(
                    [lookup[j + 1], e.tick, actor, kind, heard.get((e.tick, player), -1), e.user_X, e.user_Y, e.user_Z]
                )
        records.extend(rows)
        np.savez(path, rows=np.asarray(rows, float).reshape(-1, 8))
        if m % 10 == 0:
            print("parsed", m, flush=True)
    ev = np.asarray(records, float)
    np.savez(LOG, events=ev)


def observed(z, idx, bomb, free, box):
    with np.load(LOG) as f:
        ev = f["events"]
    labels = np.zeros((len(idx), 5), bool)
    lag = np.full(len(idx), np.nan)
    gap = lag.copy()
    event = np.full(len(idx), -1)
    for j, i in enumerate(idx):
        now = z["tick"][i]
        ids = np.flatnonzero((ev[:, 0] == z["r"][i]) & (ev[:, 1] > now))
        assert np.all(ev[ids, 1] <= now + z["remaining"][i])
        picks = ids[ev[ids, 3] == 1]
        end = ids[ev[ids, 3] == 2]
        labels[j, 0] = bool(len(picks))
        labels[j, 1] = bool(len(end))
        if not len(picks):
            continue
        chosen = picks[ev[picks, 1].argmin()]
        event[j] = chosen
        lag[j] = (ev[chosen, 1] - now) / 64
        labels[j, 2] = any(ev[k, 2] == ev[g, 2] and ev[k, 1] < ev[g, 1] for k in picks for g in end)
        labels[j, 3] = ev[chosen, 4] >= 0
        if free[j].any():
            gap[j] = np.linalg.norm(ev[chosen, 5:] - box[j, free[j]], axis=1).min()
            labels[j, 4] = gap[j] <= 150
    return labels, lag, gap, event


def paths(z, idx, bomb, box, free, live):
    pos = z["x"][idx, 1, 5:, :3]
    via = box[:, 5:]
    first_leg = np.linalg.norm(pos[:, :, None] - via[:, None], axis=3)
    final_leg = np.broadcast_to(np.linalg.norm(via - bomb[:, None], axis=2)[:, None], first_leg.shape)
    directed = first_leg + final_leg
    mixed = directed.copy()
    frame = z["frame"].iloc[idx].reset_index(drop=True)
    for arena, rows in frame.groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy" / "navs" / f"de_{arena}.json")
        j, i, k = np.where(live[rows, :, None] & free[rows, None, 5:])
        r = rows[j]
        d0, a = tree.query(pos[r, i])
        d1, b = tree.query(via[r, k])
        d2, c = tree.query(bomb[r])
        ii, inv = np.unique(b, return_inverse=True)
        dst = dijkstra(adj.T, indices=ii)[inv, a]
        home = dijkstra(adj, indices=ii)[inv, c]
        x = first_leg[r, i, k]
        y = final_leg[r, i, k]
        u = np.where((d0 < 180) & (d1 < 180) & np.isfinite(dst), np.maximum(dst, x), x)
        v = np.where((d1 < 180) & (d2 < 180) & np.isfinite(home), np.maximum(home, y), y)
        directed[r, i, k] = u + v
        mixed[r, i, k] = np.where(x < 225, x, u) + np.where(y < 225, y, v)
    return first_leg, final_leg, directed, mixed


def geometry(z, d):
    idx, bomb, age, elapsed, box, free = history(z, d)
    with np.load(OUT / "elderberryvalue-grid-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][idx])
        route = f["site"][:, 5:]
    x = z["x"][idx, 1, 5:].astype(float)
    old = z["x"][idx, 0, 5:].astype(float)
    alive = x[:, :, 5] > 0
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        kit = f["fields"][idx, 5:, 3] & alive
    using = (x[:, :, 12] > 0) & alive
    first_leg, final_leg, nav, mixed = paths(z, idx, bomb, box, free, alive)
    possible = (alive & ~kit & ~using)[:, :, None] & free[:, None, 5:]
    eligible = possible.any((1, 2))
    now = np.linalg.norm(x[:, :, :3] - bomb[:, None], axis=2)
    past = np.linalg.norm(old[:, :, :3] - bomb[:, None], axis=2)
    move = (past - now).clip(-63, 63) / 63
    reach = np.maximum(0, (route - 55) / 225 - 0.22 * move)
    duration = np.where(kit, 5.0, 10.0)
    finish = np.where(using, np.maximum(0.05, duration - elapsed[:, 5:]), reach + duration)
    arrival = np.where(alive, finish, 100.0)
    left = 40 - age
    row = np.arange(len(left))

    def price(time):
        who = time.argmin(1)
        slack = left - time.min(1)
        return expit((0.35 - slack) / (0.45 + 0.06 * reach[row, who]))

    def detour(cost):
        via = np.where(possible, cost, 50000.0).min(2)
        return price(np.minimum(arrival, 5 + np.maximum(0, (via - 55) / 225)))

    physics = price(arrival)
    straight = detour(first_leg + final_leg)
    directed = detour(nav)
    scores = {
        "physics": physics,
        "detour": straight,
        "directed": directed,
        "blend": (straight + directed) / 2,
        "mixed": detour(mixed),
    }
    with np.load(OUT / "elderberryvalue-strict-local.npz") as f:
        wiped = ~(z["x"][idx, 1, :5, 5] > 0).any(1)
        np.testing.assert_allclose(straight[wiped], f["detour"][idx[wiped]], atol=1e-7)
        np.testing.assert_allclose(physics[wiped], f["physics"][idx[wiped]], atol=1e-7)
        scores["access"] = f["access"][idx]
    remaining = left - arrival.min(1)
    base = np.c_[
        age,
        remaining.clip(-10, 10),
        alive.sum(1),
        kit.sum(1),
        using.any(1),
        (z["x"][idx, 1, :5, 5] > 0).sum(1),
        free.sum(1),
        eligible,
        (np.exp(-route / 500) * alive).sum(1),
    ]

    def extras(goal, approach, cost):
        step = np.linalg.norm(old[:, :, None, :3] - goal[:, None], axis=3)
        velocity = ((step - approach) / 63).clip(-1, 1)
        delta = goal[:, None, :, :2] - x[:, :, None, :2]
        yaw = np.deg2rad(x[:, :, None, 3])
        face = (np.cos(yaw) * delta[..., 0] + np.sin(yaw) * delta[..., 1]) / np.linalg.norm(delta, axis=3).clip(1)
        gap = np.exp(-approach / 450) * possible
        margin = (arrival[:, :, None] - 5 - np.maximum(0, (cost - 55) / 225)).clip(-5, 5)
        advantage = np.where(possible, margin, -5).max((1, 2))
        core = np.c_[
            base,
            gap.sum((1, 2)),
            gap.max((1, 2)),
            (gap**4).max((1, 2)),
            advantage,
            advantage * expit(-remaining / 2),
            (np.exp(-cost / 800) * possible).max((1, 2)),
        ]
        motion = np.c_[(gap * velocity).sum((1, 2)), (gap * face).sum((1, 2)), (gap * velocity).max((1, 2))]
        return core, motion

    static, _ = extras(box[:, 5:], first_leg, first_leg + final_leg)
    path, motion = extras(box[:, 5:], first_leg, nav)
    mirror = 2 * bomb[:, None] - box[:, 5:]
    mirror_gap = np.linalg.norm(x[:, :, None, :3] - mirror[:, None], axis=3)
    fake, _ = extras(mirror, mirror_gap, mirror_gap + final_leg)
    candidates = dict(base=base, straight=static, reflected=fake, route=path, motion=np.c_[path, motion])
    return idx, bomb, box, free, scores, wiped, eligible, candidates, motion


def panel(z, d, s, idx, cand, motion, y):
    r = z["r"][idx]
    bank = {k: np.full(len(idx), np.nan) for k in [*cand, "reverse"]}
    with np.load(CACHE) as f:
        ids = f["codes"]
        overlap = f["overlap"]
    trains, tests = folds(d, np.arange(len(d)), "strict" if s == "clean" else s)
    for tr, te in zip(trains, tests, strict=True):
        if s == "clean":
            tr = tr & (overlap[np.unique(ids[te])].max(0)[ids] == 0)
        u, v = tr[r], te[r]
        if not v.any():
            continue
        if np.unique(y[u]).size < 2:
            for pred in bank.values():
                pred[v] = (y[u].sum() + 1) / (u.sum() + 2)
            continue
        for key, raw in cand.items():
            x = intercept(design(raw, u))
            beta = fit(x[u], y[u].astype(float), 80)
            bank[key][v] = expit(x[v] @ beta)
            if key == "motion":
                flip = raw.copy()
                flip[v, -motion.shape[1] :] *= -1
                bank["reverse"][v] = expit(intercept(design(flip, u))[v] @ beta)
    assert all(np.isfinite(x).all() for x in bank.values())
    return bank


def main():
    d = development()[0]
    if not LOG.exists():
        events(d)
    z = read()
    z["open"] = z["remaining"] > 0
    with np.load(OUT / "dahliavalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z["plant"] = f["plant"]
    idx, bomb, box, free, scores, wiped, eligible, candidates, motion = geometry(z, d)
    labels, lag, gap, event = observed(z, idx, bomb, free, box)
    rows = []
    full = z["frame"].iloc[idx].reset_index(drop=True)
    one = first(z["r"][idx], z["tick"][idx], -idx)
    ix = np.flatnonzero(wiped)
    scopes = dict(
        post=np.arange(len(idx)),
        first=one,
        eligible=np.flatnonzero(eligible),
        wiped=ix,
        repriced=np.flatnonzero(wiped & (np.abs(scores["physics"] - scores["detour"]) > 0.05)),
    )
    evaluate(
        rows,
        "strict",
        "kill",
        "wiped",
        full.iloc[ix].reset_index(drop=True),
        full.win.to_numpy(float)[ix],
        {k: p[ix] for k, p in scores.items()},
        [
            ("detour", "directed"),
            ("physics", "directed"),
            ("access", "directed"),
            ("detour", "mixed"),
            ("detour", "blend"),
        ],
        np.ones(len(ix)),
    )
    for s in ("strict", "clean", "teams", "maps"):
        bank = panel(z, d, s, idx, candidates, motion, labels[:, 0])
        for scope, k in scopes.items():
            evaluate(
                rows,
                s,
                "kill",
                scope,
                full.iloc[k].reset_index(drop=True),
                labels[k, 0].astype(float),
                {k2: p[k] for k2, p in bank.items()},
                [
                    ("base", "motion"),
                    ("base", "straight"),
                    ("straight", "route"),
                    ("route", "motion"),
                    ("reflected", "straight"),
                    ("reverse", "motion"),
                ],
                np.ones(len(k)),
                task="pickup",
            )
    for row in rows:
        k = scopes[row["scope"]]
        row.update(
            picks=labels[k, 0].sum(),
            unique_reports=len(np.unique(event[k][event[k] >= 0])),
            defuses=labels[k, 1].sum(),
            same_defuser=labels[k, 2].sum(),
            sound=labels[k, 3].sum(),
            near=labels[k, 4].sum(),
            median_lag=np.nanmedian(lag[k]) if np.isfinite(lag[k]).any() else np.nan,
            median_gap=np.nanmedian(gap[k]) if np.isfinite(gap[k]).any() else np.nan,
        )
    for j in np.flatnonzero(wiped & labels[:, 2])[:6]:
        print(
            "case",
            z["kills"][idx[j]],
            full["map"].iat[j],
            full["round"].iat[j],
            lag[j],
            gap[j],
            scores["detour"][j],
            scores["directed"][j],
            labels[j, 3],
        )
    for j in ix[np.argsort(-abs(scores["detour"][ix] - scores["directed"][ix]))[:4]]:
        print("contrast", z["kills"][idx[j]], scores["detour"][j], scores["directed"][j], labels[j], full.win.iat[j])
    pd.DataFrame(rows).to_csv(OUT / "foxglovevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
