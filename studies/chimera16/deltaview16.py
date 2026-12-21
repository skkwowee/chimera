"""Development-only replays. Which updates after possible steps improve a
personal warning? Run with --pull to prepare the local per-demo cache
from bayview16. Without --pull, reuse the inletview16 cohort and cache.
All living slots eligible. Start at regular preplant pauses for players
with no firearm discharge, HP loss or sampled potential opponent in view
in the preceding second. Require anonymous in-range step activity without
a friendly counterpart in a 125 ms bin in the last half second. Forecast
32 ticks later if still alive with time left and still without HP loss or
gunfire. Sample own and allied state through that clock at 8 Hz. Two
demos without step messages never qualify. Team telemetry is assumed.
No hidden opponents, later frames or future actions enter forecasts.

Outcomes cover next 96 ticks through round end. First and exposed mean
gun damage inflicted first or taken first. Contact means either. Ties
or early endings without contact are neither. Signed net subtracts
exposed from first. Clean excludes observer death. Kill and death use
any weapon. Win is observer side winning this round. Late labels require
at least half a second of lead. Direction fits only on strict exchanges.
Exclude test teams, event and map on every refit. Ridge penalties 180 for
unconditional outcomes, 20 for compact direction fits. Positive score gain
is reduced squared loss. Series bootstrap intervals are exploratory,
holding predictions fixed and without multiple-testing corrections.

Frozen = inletview16 recent_visible (includes pose, ally cues and newly
opened frontal angles). Clip adds final positive clip without reloading,
ammo, reload and transitions since pause. Stance uses scope and crouch.
Readiness combines these. Inventory adds a positive flash_duration report
to readiness. Brief uses clip-positive/no reload and flash report bits.
Report uses just the latter. Detail adds new or changed positive reports
and duration estimates since latest such event. This is not proof of
blindness, perception, gun deployability or response to any specific cue.
Old and peer controls use the half second before pause or the next living
teammate, with self fallback. Motion adds 8 Hz aim change and braking.
Actual combines motion and inventory. Reaction adds their interactions.

Nav adds pitch error to plausible standing head heights on nearby static
navigation centers via unobstructed static rays (ignores smoke), and
has controls holding current position/yaw but changing pitch to earlier,
peer, reversed and horizontal. Nav points need not represent any player.
Transition and group rows report raw rates. Equipped means clip status
turned positive by forecast, stay positive at endpoints, drop turned
negative. Switched means ammo changed with a positive final clip. Long
means estimated residual flash duration >=0.5s from a changed report.
Braking requires an interval >=140 units/s then <60 on final eighth s.

Product and joint rows use contact probability times conditional direction
at every held clock, with direction fit on training contacts. Separate
uses detail for contact, clip for direction. Three sums squared error over
no contact, outgoing first and incoming first. Signed uses their difference.
Forecasts with direct prefix fit two unconditional directions and normalize
if their sum exceeds one. Alerts are first threshold crossing per player
round. Direction alerts split detail calls by conditional probability of
outgoing first (>=.60 high, <=.40 low). Gain on alerts and transitions is
observed mean signed net and on groups the outcome minus frozen forecast."""

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit, wrap
from defuseaudit16 import round_limits
from fireclock16 import DemoParser, sources
from forkangle16 import Angles
from gapfresh16 import rotate
from history16 import OUT, development
from inletview16 import prepare
from pairpaths16 import graph
from rotateroute16 import bootstrap
from sight16 import clear

FIELDS = [
    "X",
    "Y",
    "Z",
    "yaw",
    "pitch",
    "health",
    "active_weapon_ammo",
    "is_in_reload",
    "is_scoped",
    "duck_amount",
    "flash_duration",
]
TICKS = np.arange(-32, 33, 8)
ROOT = OUT / "deltaview_local"


def read_job(job):
    path, key, rows, ix = job
    dest = ROOT / (key + ".npz")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["r"], ix)
            return int(z["holes"]), len(ix)
    bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
    start, stop = bounds[rows[:, 0] - 1].T
    clock = start + rows[:, 1] * 64
    tick = clock[:, None] + TICKS
    assert (tick >= start[:, None]).all() and (tick <= stop[:, None]).all()
    unique = np.unique(np.r_[start, tick.ravel(), tick.ravel() - 1])
    demo = DemoParser(str(path))
    raw = demo.parse_ticks(["team_num", *FIELDS], ticks=unique.tolist())
    raw = raw[raw.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    missing = ~np.isin(tick, raw.index.get_level_values(0))
    tick[missing] -= 1
    pose = np.zeros((len(rows), len(TICKS), 10, len(FIELDS)), np.float32)
    for s in np.unique(start):
        f = raw.loc[s]
        ids = [k for team in (2, 3) for k in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
        assert len(ids) == 10
        take = start == s
        entry = raw.reindex(pd.MultiIndex.from_product([tick[take].ravel(), ids]))
        pose[take] = entry[FIELDS].fillna(0).to_numpy(dtype=np.float32).reshape(-1, len(TICKS), 10, len(FIELDS))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, x=pose, r=ix, holes=missing.sum())
    tmp.replace(dest)
    return int(missing.sum()), len(ix)


def pull():
    d = development()[0]
    ROOT.mkdir(exist_ok=True)
    with np.load(OUT / "bayview-local.npz") as z:
        r = np.unique(z["r"][z["quiet"] & z["now"]])
    valid = r[round_limits(d)[r] > 32]
    key = d.series.astype(str) + "/" + d.demo
    groups = d.iloc[valid].groupby(key.iloc[valid]).indices
    jobs = []
    for path, name in sources():
        if name not in groups:
            continue
        ix = valid[groups[name]]
        jobs.append((path, name.replace("/", "_"), d.iloc[ix][["round", "seconds"]].to_numpy(int), ix))
    assert len(jobs) == len(groups)
    print(len(valid), len(jobs), flush=True)
    with ProcessPoolExecutor(max_workers=3) as pool:
        holes = 0
        for n, (a, b) in enumerate(pool.map(read_job, jobs)):
            holes += a
            if n % 5 == 0:
                print(n, holes, b, flush=True)
    print("complete", len(jobs), holes, flush=True)


if __name__ == "__main__" and "--pull" in sys.argv:
    pull()


def assemble(d, t):
    r, i = t["r"], t["i"]
    keys = (d.series.astype(str) + "/" + d.demo).to_numpy()[r]
    mine = np.zeros((len(r), 9, len(FIELDS)), np.float32)
    peer = np.zeros_like(mine)
    other = np.zeros(len(r), bool)
    holes = 0
    for key in np.unique(keys):
        ix = np.flatnonzero(keys == key)
        with np.load(ROOT / (key.replace("/", "_") + ".npz")) as z:
            loc = np.searchsorted(z["r"], r[ix])
            np.testing.assert_array_equal(z["r"][loc], r[ix])
            data = z["x"]
            slots = rotate(data[:, -1, :, 5] > 0)[loc, i[ix]]
            mine[ix] = data[loc, :, i[ix]]
            peer[ix] = data[loc, :, slots]
            other[ix] = slots != i[ix]
            holes += int(z["holes"])
    assert (mine[:, :, 5] > 0).all() and (peer[:, :, 5] > 0).all()
    np.testing.assert_allclose(mine[:, -1, :3], t["xyz"], atol=0.01)
    np.testing.assert_allclose(mine[:, -1, 3], t["yaw"], atol=0.01)
    np.testing.assert_array_equal(mine[:, 4, 5], mine[:, -1, 5])
    t.update(other=other)
    origin = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, i]
    assert not ((mine[:, 4, 6] > 0) & (origin[:, 0] < 4)).any()
    np.testing.assert_array_equal(mine[:, 4, 6] > 0, origin[:, 1] > 0)
    print("Prior-tick replacements", holes, flush=True)
    return mine, peer


def placement(d, t, a, b):
    """Estimate vertical angular error relative to nearby static map head heights."""
    r = t["r"]
    x = a[:, -1]
    blocks = np.empty((len(r), 6, 5))
    front = np.empty(len(r), bool)
    for name, ix in d.groupby("map").indices.items():
        k = np.flatnonzero(np.isin(r, ix))
        if not len(k):
            continue
        tree, _ = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        scene = Angles(name, tree)
        p = x[k, :3]
        eye = p.copy()
        eye[:, 2] += 64 - 18 * x[k, 9]
        # Sample static nav centers around the observer, independent of view.
        dist, index = tree.query(p, k=min(256, len(tree.data)))
        target = tree.data[index] + [0, 0, 64]
        delta = target - eye[:, None]
        flat = np.linalg.norm(delta[:, :, :2], axis=2)
        yaw = np.rad2deg(np.arctan2(delta[:, :, 1], delta[:, :, 0]))
        pitch = -np.rad2deg(np.arctan2(delta[:, :, 2], flat))
        lateral = abs(wrap(yaw - x[k, None, 3]))
        ok = (flat >= 200) & (dist <= 1400) & (lateral < 25)
        u, v = np.where(ok)
        ok[u, v] = clear(scene.scene, eye[u], target[u, v])
        front[k] = ok.any(1)
        near = np.where(ok, np.exp(-lateral / 6), 0)
        for j, h in enumerate([x[k, 4], a[k, 4, 4], b[k, -1, 4], -x[k, 4], np.zeros(len(k)), a[k, 6, 4]]):
            err = abs(pitch - h[:, None])
            score = np.exp(-err / 2) * near
            blocks[k, j] = np.c_[
                ok.any(1),
                near.max(1),
                score.max(1),
                score.sum(1) / near.sum(1).clip(min=0.01),
                ((err <= 1.5) & ok & (lateral <= 8)).any(1),
            ]
        del scene
    t.update(nav=front, height=blocks[:, 0, -1] > 0)
    return blocks


def tracking(u):
    delta = np.diff(u[:, :, :2], axis=1)
    speed = np.linalg.norm(delta, axis=2) * 8
    heading = np.deg2rad(u[:, -1, 3])
    along = delta[:, -1, 0] * np.cos(heading) + delta[:, -1, 1] * np.sin(heading)
    lateral = -delta[:, -1, 0] * np.sin(heading) + delta[:, -1, 1] * np.cos(heading)
    yaw = abs(wrap(np.diff(u[:, :, 3], axis=1)))
    pitch = abs(np.diff(u[:, :, 4], axis=1))
    steady = (yaw[:, -1] < 2) & (pitch[:, -1] < 1.5)
    stopped = speed[:, -1] < 60
    decel = speed[:, -2] - speed[:, -1]
    brake = (speed[:, :-1].max(1) >= 140) & stopped
    swap = (delta[:, -1] * delta[:, -2]).sum(1) < 0
    return np.c_[
        speed[:, -1] / 250,
        decel / 250,
        brake,
        stopped,
        swap,
        along / 31,
        abs(lateral) / 31,
        yaw[:, -1] / 30,
        pitch[:, -1] / 10,
        steady,
        steady & stopped,
        brake & steady,
        abs(u[:, -1, 4]) / 25,
        abs(u[:, -1, 4]) <= 5,
        (speed[:, -1] >= 140) & steady,
    ]


def inventory(u):
    z = u[:, -1]
    loaded = (u[:, :, 6] > 0) & (u[:, :, 7] == 0)
    active = loaded[:, -1]
    return np.c_[
        active,
        z[:, 6].clip(0, 30) / 30,
        z[:, 7] > 0,
        z[:, 8] > 0,
        z[:, 9],
        z[:, 10] > 0,
        active & ~loaded[:, 0],
        ~active & loaded[:, 0],
        active & (u[:, 0, 6] != z[:, 6]),
    ]


def flash(u):
    report = u[:, :, 10]
    positive = (report[:, 1:] > 0) & (report[:, 1:] != report[:, :-1])
    seen = positive.any(1)
    gap = np.argmax(positive[:, ::-1], axis=1) / 8 + 1 / 16
    left = np.where(seen, (report[:, -1] - gap).clip(min=0), 0)
    return np.c_[seen, left.clip(max=3) / 3, left >= 0.5, left >= 1.5, positive[:, 2:].any(1)]


def episode(d, t, y, p, rows):
    r = t["r"]
    i = t["i"]
    sample = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + i
    order = np.argsort(d.seconds.to_numpy()[r], kind="stable")
    flags = dict(
        stay=t["loaded"] & ~t["acquired"],
        equipped=t["acquired"],
        not_loaded=~t["loaded"],
        drop=t["drop"],
        switched=t["switched"],
        reported=t["onset"],
        long=t["long"],
        old=t["oldflash"],
        no_flash=~t["onset"],
        late_ready=t["late_open"] & t["loaded"],
        late_unready=t["late_open"] & ~t["loaded"],
        braking=t["braked"] & t["loaded"],
    )
    for key, mask in flags.items():
        if mask.sum() < 15:
            continue
        truth = y["net"][mask]
        rows.append(
            dict(
                score="transition",
                scope=key,
                n=mask.sum(),
                task="net",
                rate=y["contact"][mask].mean(),
                first=y["first"][mask].sum(),
                incoming=y["exposed"][mask].sum(),
                death=y["death"][mask].sum(),
                fired=y["fire"][mask].sum(),
                kill=y["kill"][mask].sum(),
                estimate=p["inventory"]["contact"][mask].mean(),
                **bootstrap(d, r[mask])(truth),
            )
        )
    for model in ("frozen", "inventory", "detail", "actual", "nav"):
        for q in (0.15, 0.25):
            ix = order[p[model]["contact"][order] >= q]
            first = ix[np.unique(sample[ix], return_index=True)[1]]
            hits = y["contact"][first].sum()
            rows.append(
                dict(
                    score="alert",
                    model=model,
                    scope=q,
                    n=len(first),
                    task="contact",
                    rate=hits / len(first),
                    miss=len(first) - hits,
                    delayed=t["late"][first].sum(),
                    first=y["first"][first].sum(),
                    incoming=y["exposed"][first].sum(),
                    estimate=p[model]["contact"][first].mean(),
                    **bootstrap(d, r[first])(y["net"][first]),
                )
            )


def joint(d, t, y, p, est, rows):
    components = {
        "separate": ("detail", "clip"),
        "frozen": ("frozen", "frozen"),
        "readiness": ("inventory", "clip"),
        "no_clip": ("detail", "frozen"),
        "uniform": ("detail", "flat"),
        "detail": ("detail", "detail"),
        "old_clip": ("detail", "old_clip"),
        "peer_clip": ("detail", "peer_clip"),
        "old_flash": ("oldreport", "clip"),
        "peer_flash": ("badreport", "clip"),
    }
    target = np.c_[~y["contact"], y["first"], y["exposed"]]
    forecast = {}
    for model, (h, q) in components.items():
        hazard = p[h]["contact"]
        side = (est[q] + 0.5).clip(0, 1) if q != "flat" else 0.5
        forecast[model] = np.c_[1 - hazard, hazard * side, hazard * (1 - side)]
    for key in ["frozen", "detail", "inventory"]:
        a, b = p[key]["first"], p[key]["exposed"]
        mass = np.maximum(1, a + b)
        forecast["direct_" + key] = np.c_[1 - (a + b) / mass, a / mass, b / mass]
    assert all(np.allclose(a.sum(1), 1) and a.min() >= -1e-7 for a in forecast.values())
    r = t["r"]
    for label, m in dict(
        all=r >= 0,
        isolated=t["isolated"],
        opened=t["late_open"],
        ready=t["loaded"],
        acquired=t["acquired"],
        stable=t["loaded"] & ~t["acquired"],
        no_report=~t["onset"],
    ).items():
        compare = bootstrap(d, r[m])
        for ref, alt in forecast.items():
            if ref == "separate":
                continue
            if label != "all" and ref not in ("frozen", "no_clip", "detail", "direct_detail"):
                continue
            for key in ("three", "signed"):

                def loss(z, key=key, m=m):
                    diff = z[m] - target[m]
                    return (diff[:, 1] - diff[:, 2]) ** 2 if key == "signed" else (diff**2).sum(1)

                real = loss(forecast["separate"])
                old = loss(alt)
                rows.append(
                    dict(
                        score="joint",
                        scope=label,
                        task=key,
                        model="separate",
                        ref=ref,
                        n=m.sum(),
                        loss=real.mean(),
                        baseline=old.mean(),
                        **compare(old - real),
                    )
                )
    clock = d.seconds.to_numpy()[r]
    sample = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r] * 10 + t["i"]
    for threshold in [0.15, 0.25]:
        u = np.argsort(clock, kind="stable")
        ix = u[p["detail"]["contact"][u] >= threshold]
        keep = ix[np.unique(sample[ix], return_index=True)[1]]
        side = est["clip"][keep] + 0.5
        for name, mask in dict(high=side >= 0.6, low=side <= 0.4, mid=(side > 0.4) & (side < 0.6)).items():
            take = keep[mask]
            if len(take) < 20:
                continue
            rows.append(
                dict(
                    score="alert_direction",
                    scope=threshold,
                    model=name,
                    n=len(take),
                    task="net",
                    rate=y["contact"][take].mean(),
                    first=y["first"][take].sum(),
                    incoming=y["exposed"][take].sum(),
                    kill=y["kill"][take].sum(),
                    death=y["death"][take].sum(),
                    estimate=(forecast["separate"][take, 1] - forecast["separate"][take, 2]).mean(),
                    **bootstrap(d, r[take])(y["net"][take]),
                )
            )


def split(d, t, x, models, y, p, rows):
    from coveview16 import identities

    r = t["r"]
    focus = (
        "frozen",
        "inventory",
        "clip",
        "stance",
        "report",
        "detail",
        "extended",
        "actual",
        "nav",
        "readiness",
        "brief",
        "old_clip",
        "peer_clip",
    )
    est = identities(d, r, x, {k: models[k] for k in focus}, y["first"].astype(float) - 0.5, y["contact"])
    joint(d, t, y, p, est, rows)
    net = {key: p[key]["contact"] * (2 * val).clip(-1, 1) for key, val in est.items()}
    net["direct"] = p["inventory"]["net"]
    net["exposure"] = p["inventory"]["contact"] * (2 * est["frozen"]).clip(-1, 1)
    net["direction"] = p["frozen"]["contact"] * (2 * est["inventory"]).clip(-1, 1)
    for label, m in dict(all=r >= 0, front=t["front"], isolated=t["isolated"], loaded=t["loaded"]).items():
        ci = bootstrap(d, r[m])
        for a, b in [
            ("inventory", "frozen"),
            ("inventory", "direct"),
            ("inventory", "exposure"),
            ("inventory", "direction"),
            ("inventory", "clip"),
            ("inventory", "stance"),
            ("inventory", "report"),
            ("detail", "inventory"),
            ("detail", "frozen"),
            ("extended", "detail"),
            ("actual", "inventory"),
            ("nav", "actual"),
            ("readiness", "frozen"),
            ("brief", "inventory"),
        ]:
            if label != "all" and b not in ("frozen", "direct"):
                continue
            z = y["net"][m]
            left = (net[a][m] - z) ** 2
            right = (net[b][m] - z) ** 2
            rows.append(
                dict(
                    score="product",
                    scope=label,
                    task="net",
                    model=a,
                    ref=b,
                    n=m.sum(),
                    rate=z.mean(),
                    estimate=net[a][m].mean(),
                    loss=left.mean(),
                    baseline=right.mean(),
                    **ci(right - left),
                )
            )


def features(d, t, x, models, small):
    a, b = assemble(d, t)
    nav = placement(d, t, a, b)
    onset = flash(a[:, 4:])
    older_flash = flash(a[:, :5])
    peer_flash = flash(b[:, 4:])
    t.update(onset=onset[:, 0] > 0, long=onset[:, 2] > 0, oldflash=older_flash[:, 0] > 0)
    own = tracking(a[:, 4:])
    previous = tracking(a[:, :5])
    ally = tracking(b[:, 4:])
    gear = inventory(a[:, 4:])
    older = inventory(a[:, :5])
    swapped = inventory(b[:, 4:])
    t.update(
        loaded=gear[:, 0] > 0,
        scoped=gear[:, 3] > 0,
        duck=gear[:, 4] > 0.5,
        flashed=gear[:, 5] > 0,
        braked=own[:, 2] > 0,
        stopped=own[:, 3] > 0,
        settled=own[:, 9] > 0,
        low_pitch=own[:, 13] > 0,
        acquired=gear[:, 6] > 0,
        drop=gear[:, 7] > 0,
        switched=gear[:, 8] > 0,
    )

    def paired(hand, motion):
        v = hand[:, 0] * motion[:, 9]
        return np.c_[
            v,
            v * motion[:, 3],
            v * t["late_open"],
            v * t["sideways"],
            hand[:, 0] * t["front"],
            hand[:, 3] * t["late_open"],
        ]

    blocks = dict(
        base=x[:, models["recent_visible"]],
        lite=x[:, small["recent"]],
        gear=gear,
        detail=onset,
        oldreport=older_flash,
        badreport=peer_flash,
        prior=older,
        peer=swapped,
        own=own,
        past=previous,
        other=ally,
        joint=paired(gear, own),
        oldjoint=paired(older, previous),
        peerjoint=paired(swapped, ally),
        nav=nav[:, 0],
        lag=nav[:, 1],
        wrong=nav[:, 2],
        mirror=nav[:, 3],
        flat=nav[:, 4],
        half=nav[:, 5],
    )
    cuts = {}
    off = 0
    for k, v in blocks.items():
        cuts[k] = np.arange(off, off + v.shape[1])
        off += v.shape[1]

    def ids(*args):
        return np.concatenate([cuts[k] for k in args])

    variants = {}

    def add(key, *args):
        variants[key] = args

    add("frozen")
    add("inventory", "gear")
    add("lagged_gear", "prior")
    add("wrong_gear", "peer")
    add("motion", "own")
    add("actual", "gear", "own")
    add("before", "gear", "past")
    add("ally", "gear", "other")
    add("reaction", "gear", "own", "joint")
    add("lagged", "gear", "own", "oldjoint")
    add("swapped", "gear", "own", "peerjoint")
    for key in ("nav", "lag", "wrong", "mirror", "flat", "half"):
        add(key, "gear", "own", key)
    m = {k: ids("base", *keys) for k, keys in variants.items()}
    tiny = {k: ids("lite", *keys) for k, keys in variants.items()}
    for plans in (m, tiny):
        plans["old_clip"] = np.r_[plans["frozen"], cuts["prior"][[0, 1, 2, 6, 7, 8]]]
        plans["peer_clip"] = np.r_[plans["frozen"], cuts["peer"][[0, 1, 2, 6, 7, 8]]]
        plans["clip"] = np.r_[plans["frozen"], cuts["gear"][[0, 1, 2, 6, 7, 8]]]
        plans["stance"] = np.r_[plans["frozen"], cuts["gear"][[3, 4]]]
        plans["report"] = np.r_[plans["frozen"], cuts["gear"][5]]
        plans["readiness"] = np.r_[plans["inventory"][:-9], cuts["gear"][[0, 1, 2, 3, 4, 6, 7, 8]]]
        plans["brief"] = np.r_[plans["frozen"], cuts["gear"][[0, 5]]]
        plans["detail"] = np.r_[plans["inventory"], cuts["detail"]]
        plans["extended"] = np.r_[plans["nav"], cuts["detail"]]
        plans["oldreport"] = np.r_[plans["inventory"], cuts["oldreport"]]
        plans["badreport"] = np.r_[plans["inventory"], cuts["badreport"]]
    return np.column_stack(list(blocks.values())), m, tiny


TESTS = [
    ("clip", "old_clip"),
    ("clip", "peer_clip"),
    ("inventory", "clip"),
    ("inventory", "stance"),
    ("inventory", "report"),
    ("inventory", "readiness"),
    ("inventory", "brief"),
    ("clip", "frozen"),
    ("stance", "frozen"),
    ("report", "frozen"),
    ("brief", "frozen"),
    ("readiness", "frozen"),
    ("detail", "inventory"),
    ("detail", "frozen"),
    ("detail", "oldreport"),
    ("detail", "badreport"),
    ("extended", "detail"),
    ("inventory", "frozen"),
    ("inventory", "lagged_gear"),
    ("inventory", "wrong_gear"),
    ("motion", "frozen"),
    ("actual", "inventory"),
    ("actual", "motion"),
    ("actual", "before"),
    ("actual", "ally"),
    ("actual", "frozen"),
    ("reaction", "actual"),
    ("reaction", "swapped"),
    ("reaction", "lagged"),
    ("nav", "actual"),
    ("nav", "lag"),
    ("nav", "wrong"),
    ("nav", "mirror"),
    ("nav", "flat"),
    ("nav", "half"),
]


def run(d, t, x, models, tiny, y, rows):
    r = t["r"]
    i = t["i"]
    fire = np.load(OUT / "nextfire-local.npy")[r, i]
    assert ((fire == 0) | (fire > 32)).all()
    y["fire"] = (fire > 32) & (fire <= 128)
    y["win"] = d.win.to_numpy()[r] == (i < 5)
    y["net"] = y["first"].astype(float) - y["exposed"]
    y["net_kill"] = y["kill"].astype(float) - y["death"]

    def fit_all(eligible):
        if eligible:
            ix = y["contact"]
            z = {"direction": y["first"][ix]}
            design = tiny
        else:
            ix = r >= 0
            z = y
            design = models
        labels = np.column_stack([v if not k.startswith("net") else (1 + v) / 2 for k, v in z.items()])
        pred = fit(d, r[ix], x[ix] / (1 if eligible else 3), labels, design)
        pred = {
            model: {k: (a if not k.startswith("net") else 2 * a - 1) for k, a in zip(z, v.T, strict=True)}
            for model, v in pred.items()
        }
        for scope, mask in dict(
            all=r >= 0,
            front=t["front"],
            late=t["late_open"],
            loaded=t["loaded"],
            moving=t["moving"],
            fresh=t["fresh"],
            seen=t["nav"],
            isolated=t["isolated"],
        ).items():
            m = mask[ix]
            if m.sum() < 50:
                continue
            ci = bootstrap(d, r[ix][m])
            for key, v in z.items():
                if scope != "all" and key not in ("contact", "direction", "net"):
                    continue
                q = v[m]
                for a, b in TESTS:
                    if scope != "all" and (a, b) not in [
                        ("inventory", "frozen"),
                        ("actual", "inventory"),
                        ("actual", "frozen"),
                        ("nav", "actual"),
                        ("nav", "mirror"),
                    ]:
                        continue
                    if key not in ("direction", "contact", "net", "fire", "net_kill") and b not in (
                        "inventory",
                        "frozen",
                        "actual",
                    ):
                        continue
                    p = pred[a][key][m]
                    old = pred[b][key][m]
                    loss = (p - q) ** 2
                    ref = (old - q) ** 2
                    rows.append(
                        dict(
                            score="mse",
                            task=key,
                            scope=scope,
                            model=a,
                            ref=b,
                            n=len(q),
                            rate=q.mean(),
                            estimate=p.mean(),
                            loss=loss.mean(),
                            baseline=ref.mean(),
                            **ci(ref - loss),
                        )
                    )
        return pred

    direct = fit_all(False)
    fit_all(True)
    return direct


def rates(d, t, y, p, rows):
    r = t["r"]
    for label, k in dict(any=r >= 0, front=t["front"], late=t["late_open"], held=t["held"], no_line=~t["wide"]).items():
        for key in [
            "loaded",
            "acquired",
            "scoped",
            "braked",
            "stopped",
            "settled",
            "height",
            "low_pitch",
            "duck",
            "flashed",
        ]:
            m = k & t[key]
            alt = k & ~t[key]
            if min(m.sum(), alt.sum()) < 30:
                continue
            ci = bootstrap(d, r[m])
            for task in ["contact", "net", "net_kill", "fire"]:
                if label not in ("any", "late") and task not in ("contact", "net"):
                    continue
                observed = y[task][m]
                base = p["frozen"][task][m]
                rows.append(
                    dict(
                        score="group",
                        scope=label,
                        model=key,
                        task=task,
                        n=m.sum(),
                        other_n=alt.sum(),
                        rate=observed.mean(),
                        other=y[task][alt].mean(),
                        baseline=base.mean(),
                        estimate=p["actual"][task][m].mean(),
                        **ci(observed - base),
                    )
                )


def main():
    d, t, ref, models, tiny, y = prepare()
    x, plans, small = features(d, t, ref, models, tiny)
    assert np.isfinite(x).all()
    rows = []
    p = run(d, t, x, plans, small, y, rows)
    rates(d, t, y, p, rows)
    split(d, t, x, small, y, p, rows)
    episode(d, t, y, p, rows)
    pd.DataFrame(rows).to_csv(OUT / "deltaview.csv", index=False, float_format="%.9g")


if __name__ == "__main__" and "--pull" not in sys.argv:
    main()
