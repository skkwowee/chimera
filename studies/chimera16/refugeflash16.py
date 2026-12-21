"""At an observed preplant injury, do smoke or flash flags predict a second hit?

Development only. Retain both actors alive through the first tick and every
later death or short round as observed. The gun that caused the wound is
unknown in popfire, so use the contemporaneous allseverity weapon flags
when available. Outcomes stop at round end. The shooter must hurt this
victim again within 32 ticks before ANY victim-side player hurts that
shooter for the unanswered label. Response timing starts at +1 tick. Simultaneous later hits count
against that label. Exit requires survival at +64 ticks and movement of at
least 80 units away from the shooter's -1 pose along the initial bearing.
Move uses at least 64 horizontal units in any direction. Toward and
away split movement by a 40-unit signed projection. Side means a
64-unit move with under 40 units of projection in either direction.
These require the round still live at tick 64. Survive_end instead uses
the absence of any death through tick 64 or round end, whichever comes
first. Displacement is not proof of intent or safety.

The smoke proxy uses active detonation ellipsoids and ignores clipping,
holes and true density. The flash proxy requires a changed positive report
in the preceding second with enough duration to exceed the full interval
since a different sample. It can miss lingering or renewed flashes.
Neither measures actual perception. A lag control recomputes the pair's
smoke and positive flash flags 31 ticks earlier with only the previous
half-second available to mark a changed flash report. The off-line control shifts
both endpoints laterally by 230 units and uses flags from nearby teammates.
No results are causal or independently confirmed.

Fits exclude both teams, event and map. Series or event intervals resample
groups at fixed predictions. Matched comparisons are descriptive, use
different series and can reuse controls. Outcomes conditioned on injuries
can overrepresent unusually successful attacks through smoke.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from breachdrop16 import predict
from exactbridge16 import partners
from history16 import OUT, development, load_forecasts
from order16 import weights
from pressmatch16 import compare
from sight16 import TriangleMesh, clear, rtcore_scene


def exposures(frame, z):
    # Reconstruct active centers up to each sample, not through round end.
    tick = z["tick"]
    bank = [[] for _ in tick]
    for (series, demo), idx in frame.groupby(["series", "demo"]).indices.items():
        with np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz") as data:
            bounds, start, end = data["rounds"], data["start"], data["end"]
        for k, ix in frame.iloc[idx].groupby("round").indices.items():
            a, b = bounds[k - 1]
            events = sorted(
                (t, op, key, xyz) for records, op in [(start, 1), (end, 0)] for t, key, *xyz in records if a <= t <= b
            )
            active = {}
            items = []
            for t, op, key, xyz in events:
                if op:
                    active[key] = (t, xyz)
                elif key in active:
                    init, center = active.pop(key)
                    items.append([init, t, *center])
            for init, center in active.values():
                items.append([init, b + 1, *center])
            for r in idx[ix]:
                bank[r] = [
                    w for w in items if w[0] < tick[r] and w[1] > tick[r] - 32 and tick[r] - w[0] <= 23 * 64 + 32
                ]
    boxes = np.full((len(bank), max(map(len, bank)), 5), np.nan)
    for r, b in enumerate(bank):
        if b:
            boxes[r, : len(b)] = b
    boxes[:, :, 4] += 60
    return boxes


def ray(a, b, boxes, when, shift=0):
    u = a[:, :3].astype(float)
    u[:, 2] += 64 - 18 * a[:, 11]
    v = b[:, :3].astype(float)
    v[:, 2] += 45 - 14 * b[:, 11]
    side = np.c_[-(v - u)[:, 1], (v - u)[:, 0], np.zeros(len(u))]
    side *= shift / np.linalg.norm(side, axis=1, keepdims=True).clip(min=1)
    scale = np.array([144, 144, 100])
    line = (v - u) / scale
    rel = (boxes[:, :, 2:] - (u + side)[:, None]) / scale
    t = ((rel * line[:, None]).sum(2) / (line**2).sum(1)[:, None].clip(min=1e-7)).clip(0, 1)
    age = when[:, None] - boxes[:, :, 0]
    cross = (
        (age >= 0)
        & (age < 23 * 64)
        & (boxes[:, :, 1] > when[:, None])
        & (((rel - line[:, None] * t[:, :, None]) ** 2).sum(2) <= 1)
    )
    latest = np.where(cross, age, 9999).min(1)
    return cross.any(1), latest


def aims(a, b):
    angles = np.deg2rad(a[:, 3:5])
    yaw, pitch = angles.T
    f = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    delta = b[:, :3] - a[:, :3]
    delta[:, 2] += 45 - 14 * b[:, 11] - (64 - 18 * a[:, 11])
    return (f * delta).sum(1) / np.linalg.norm(delta, axis=1).clip(min=1)


def sight(frame, z, w):
    n = len(frame)
    x = z["x"][:, w[-1]]
    i, j = z["i"], z["j"]
    ey = x[:, :, :3].copy()
    ey[:, :, 2] += 64 - 18 * x[:, :, 11]
    mid = x[:, :, :3].copy()
    mid[:, :, 2] += 45 - 14 * x[:, :, 11]
    r = np.arange(n)
    obs = np.zeros((n, 10), bool)
    target = np.where(np.arange(10)[None] // 5 == i[:, None] // 5, j[:, None], i[:, None])
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        a, b = np.where(x[ix, :, 5] > 0)
        rr = ix[a]
        c = target[rr, b]
        obs[rr, b] = clear(scene, ey[rr, b], mid[rr, c]) | clear(scene, ey[rr, b], ey[rr, c])
        del mesh, scene, tri
    aim = aims(x.reshape(-1, x.shape[-1]), x[r[:, None], target].reshape(-1, x.shape[-1])).reshape(n, 10)
    return obs, aim


def outcomes(z):
    raw = np.load(OUT / "popfire-local.npz")["events"]
    deaths = raw[raw[:, 5] == 1]
    fire = raw[(raw[:, 5] == 2) & (raw[:, 4] == 1) & (raw[:, 2] >= 0)]
    raw = raw[
        (raw[:, 5] == 0)
        & (raw[:, 4] == 1)
        & (raw[:, 6] > 0)
        & (raw[:, 2] >= 0)
        & (raw[:, 3] >= 0)
        & (raw[:, 2] // 5 != raw[:, 3] // 5)
    ]
    links = []
    for r, t, i, j in zip(z["r"], z["tick"], z["i"], z["j"]):
        a, b = np.searchsorted(raw[:, 0], [r, r + 1])
        _, tick, src, dst, *_ = raw[a:b].T
        dt = tick - t
        assert np.any((dt == 0) & (src == i) & (dst == j))
        m, n = np.searchsorted(deaths[:, 0], [r, r + 1])
        dead = ((deaths[m:n, 3] == j) & (deaths[m:n, 1] > t) & (deaths[m:n, 1] <= t + 64)).any()
        f, g = np.searchsorted(fire[:, 0], [r, r + 1])
        ft = fire[f:g, 1] - t
        fj = fire[f:g, 2] == j
        recent = (ft >= -32) & (ft <= 0)

        def delay(mask, dt=dt):
            return dt[(dt > 0) & mask].min(initial=999)

        links.append(
            [
                delay((src == i) & (dst == j)),
                delay((src == j) & (dst == i)),
                delay((dst == i) & (src != j)),
                ((dt >= -32) & (dt <= 0) & (dst == i)).any(),
                ((dt >= -32) & (dt <= 0) & (src == j)).any(),
                (fj & recent).any(),
                (fj & (ft > 0) & (ft <= 32)).any(),
                ((fire[f:g, 2] == i) & recent).sum(),
                dead,
            ]
        )
    return np.array(links).T


def build(d, raw):
    w = {int(t): k for k, t in enumerate(raw["off"])}
    r = np.arange(len(raw["r"]))
    a, b = raw["i"], raw["j"]
    keep = (
        (raw["x"][r, w[0], a, 5] > 0)
        & (raw["x"][r, w[0], b, 5] > 0)
        & (raw["x"][r, w[-1], a, 5] > 0)
        & (raw["x"][r, w[-1], b, 5] > 0)
    )
    z = {k: v[keep] for k, v in raw.items() if k != "off"}
    frame = d.iloc[z["r"]].reset_index(drop=True)
    r = np.arange(len(frame))
    a, b = z["i"], z["j"]
    x = z["x"]
    boxes = exposures(frame, z)
    wall, aim = sight(frame, z, w)
    repeat, self_reply, ally_reply, prior, back, shot, discharge, volume, dead = outcomes(z)
    now = x[:, w[0]]
    last = x[:, w[-1]]
    k = np.arange(10)
    own = k[None] // 5 == b[:, None] // 5
    live = now[:, :, 5] > 0
    mates = live & own & (k[None] != b[:, None])
    opposite = live & ~own & (k[None] != a[:, None])

    def alternative(actor, teammates):
        dist = np.linalg.norm(last[:, :, :3] - last[r, actor, None, :3], axis=2)
        return np.where(teammates, dist, np.inf).argmin(1)

    def flash(t, actor):
        return x[r, w[t], actor, 14]

    def changed(actor):
        f = flash(-1, actor)
        return (
            ((f != flash(-8, actor)) & (f > 7 / 64))
            | ((f != flash(-16, actor)) & (f > 15 / 64))
            | ((f != flash(-32, actor)) & (f > 31 / 64))
            | ((f != flash(-64, actor)) & (f > 63 / 64))
        )

    first, second = last[r, a], last[r, b]
    prev = x[:, w[-32]]
    time = z["tick"]
    through, age = ray(first, second, boxes, time - 1)
    lag, old_age = ray(prev[r, a], prev[r, b], boxes, time - 32)
    fakeage = np.minimum(ray(first, second, boxes, time - 1, 230)[1], ray(first, second, boxes, time - 1, -230)[1])
    other = fakeage < 9999
    ready = (last[:, :, 8] > 0) & (last[:, :, 9] == 0)
    helper = wall & ready & (aim > 0.966) & mates
    helper_alt = wall & ready & (aim > 0.966) & opposite

    def to_roles(actor, mask):
        src = alternative(actor, mask)
        return (flash(-1, src) > 0) & mask.any(1)

    # Recent report approximation plus pre-hit duration as observed.
    sa, sb = changed(a), changed(b)
    fa, fb = flash(-1, a) > 0, flash(-1, b) > 0
    actual = np.c_[through, fa, fb]
    controls = np.c_[
        other,
        to_roles(a, opposite),
        to_roles(b, mates),
        changed(alternative(a, opposite)) & opposite.any(1),
        changed(alternative(b, mates)) & mates.any(1),
        other & (fakeage < 64),
        other & (fakeage >= 17 * 64),
    ]

    def past_report(actor):
        return (flash(-32, actor) != flash(-64, actor)) & (flash(-32, actor) > 0.5)

    lagged = np.c_[
        lag,
        flash(-32, a) > 0,
        flash(-32, b) > 0,
        past_report(a),
        past_report(b),
        lag & (old_age < 64),
        lag & (old_age >= 17 * 64),
    ]
    # Weapon classes from the contemporaneous single-hit event cache.
    with np.load(OUT / "alltrain-local.npz") as allhit:
        index = pd.MultiIndex.from_arrays([allhit[q] for q in ("r", "tick", "i", "j")])
    match = index.get_indexer(pd.MultiIndex.from_arrays([z["r"], time - z["start"], a, b]))
    guns = np.load(OUT / "allseverity-local.npy")[match, 2:]
    guns[match < 0] = 0
    distance = np.linalg.norm(second[:, :3] - first[:, :3], axis=1)
    vec = second[:, :2] - first[:, :2]
    unit = vec / np.linalg.norm(vec, axis=1, keepdims=True).clip(min=1)

    def velocity(actor):
        motion = last[r, actor, :2] - prev[r, actor, :2]
        return np.c_[np.linalg.norm(motion, axis=1), (motion * unit).sum(1)]

    def traits(actor):
        h = last[r, actor]
        cosine = aim[r, actor]
        return np.c_[
            now[r, actor, 5],
            h[:, 6],
            h[:, 7],
            h[:, 8],
            h[:, 8] <= 1,
            h[:, 9:12],
            velocity(actor),
            wall[r, actor],
            cosine,
            cosine > 0.98,
            np.exp(-(1 - cosine) * 1000),
            np.exp(-(1 - cosine) * 150),
        ]

    base = np.c_[
        a < 5,
        (time - z["start"]) / 64,
        z["dmg"],
        guns,
        match < 0,
        prior,
        back,
        shot,
        volume,
        np.log1p(distance),
        distance < 400,
        traits(a),
        traits(b),
        mates.sum(1),
        opposite.sum(1),
        helper.sum(1),
        helper_alt.sum(1),
        (mates * wall).sum(1),
        (opposite * wall).sum(1),
        now[r, b, 5] < 35,
        now[r, b, 5] < 15,
    ]
    v = x[r, w[64], b]
    survived = v[:, 5] > 0
    out = ((v[:, :2] - second[:, :2]) * unit).sum(1)
    isolated = (repeat <= 32) & (repeat < np.minimum(self_reply, ally_reply))
    displaced = (np.linalg.norm(v[:, :2] - second[:, :2], axis=1) >= 64) & survived
    pre_move = np.linalg.norm(second[:, :2] - x[r, w[-64], b, :2], axis=1) >= 64
    paid = frame.win.to_numpy() == (b < 5)
    outcomes_by_name = dict(
        repeat32=repeat <= 32,
        isolated=isolated,
        return32=self_reply <= 32,
        cover32=ally_reply <= 32,
        alive64=survived,
        exit64=(out >= 80) & survived,
        move64=displaced,
        away=displaced & (out >= 40),
        toward=displaced & (out <= -40),
        side=displaced & (np.abs(out) < 40),
        pre_move=pre_move,
        survive_end=dead == 0,
        fire32=discharge > 0,
        win=paid,
    )
    designs = dict(
        base=base,
        smoke_age=np.c_[base, actual, through & (age < 64), through & (age >= 17 * 64)],
        flash_age=np.c_[base, actual, sa, sb],
        actual=np.c_[base, actual],
        lag=np.c_[base, lagged],
        other=np.c_[base, controls],
        fresh=np.c_[base, actual, sa, sb, through & (age < 64), through & (age >= 17 * 64)],
    )
    flags = dict(
        smoke=through,
        settled=through & (age >= 64) & (age < 17 * 64),
        off_line=other & ~through,
        victim=fb & ~fa,
        shooter=fa & ~fb,
        victim_new=sb & ~fa,
        shooter_new=sa & ~fb,
        clear=~(fa | fb | through),
        clear_ray=wall[r, a],
        fresh_victim=sb,
        fresh_shooter=sa,
    )
    detail = dict(
        age=age,
        distance=distance,
        gun=np.argmax(np.c_[guns[:, 1:], ~guns[:, 1:].any(1)], axis=1),
        first=a < 5,
        post=now[r, b, 5],
        early=z["remaining"] < 64,
        again=repeat,
        pair=through,
        assist=helper.any(1),
        sa=fa,
        sb=fb,
        initial=second[:, 5],
        turn=aim[r, b],
        shot=shot,
        volume=volume,
        range=distance,
        wall=wall[r, a],
        damage=z["dmg"],
        prespeed=velocity(b)[:, 0],
        aim=aim[r, a],
        ammo=first[:, 8],
        gear=second[:, 7],
        unknown=match < 0,
        own=mates.sum(1),
        foe=opposite.sum(1),
        clock=(time - z["start"]) / 64,
    )
    return frame, z, designs, outcomes_by_name, flags, detail


def paired(frame, take, control, values):
    # Series-block bootstrap of paired differences by index exposure.
    # Reuse of controls is fixed across draws. Include a second interval
    # reweighting controls by their own series, preserving their reuse.
    code = pd.factorize(frame.series)[0]
    groups = np.unique(np.r_[code[take], code[control]])
    n = len(groups)
    index = np.full(code.max() + 1, -1)
    index[groups] = np.arange(n)
    code = index[code]
    rand = np.random.default_rng(160).multinomial(n, np.full(n, 1 / n), size=4000)

    def boot(x, w):
        counts = np.bincount(code[x], minlength=n)
        total = np.zeros((n, w.shape[1]))
        np.add.at(total, code[x], w)
        return (rand @ total) / (rand @ counts)[:, None]

    a, b = values[take], values[control]
    ci = np.quantile(boot(take, a - b), [0.025, 0.975], axis=0)
    ci2 = np.quantile(boot(take, a) - boot(control, b), [0.025, 0.975], axis=0)
    return np.c_[a.mean(0), b.mean(0), a.mean(0) - b.mean(0), ci.T, ci2.T]


def matched(frame, flags, v, y, rows):
    # All matching variables are fixed at or before injury. Exact side,
    # gun class, unoccluded ray and prior victim firing status. Calipers
    # for range and HP, nearest pre-impact orientation, speed and equipment.
    from scipy.spatial.distance import cdist

    cases = dict(
        smoke=flags["smoke"] & ~v["sa"] & ~v["sb"],
        settled=flags["settled"] & ~v["sa"] & ~v["sb"],
        shooter_new=flags["shooter_new"] & ~v["pair"],
        victim_new=flags["victim_new"] & ~v["pair"],
    )
    unmatched = flags["clear"] & ~v["unknown"]
    main = np.c_[
        np.log1p(v["range"]) / 0.35,
        v["post"] / 25,
        v["damage"] / 20,
        v["prespeed"] / 45,
        v["gear"] / 2800,
        np.minimum(v["volume"], 6) / 4,
        v["assist"],
        v["ammo"] <= 1,
        v["own"] / 1.6,
        v["foe"] / 1.6,
        v["clock"] / 55,
        v["turn"] > 0.98,
        np.exp(-(1 - v["turn"]) * 150),
        np.exp(-(1 - v["aim"]) * 500),
    ]
    strata = pd.factorize(
        pd.MultiIndex.from_arrays([v["gun"], v["first"], v["wall"], v["shot"], v["own"] == 0, v["foe"] == 0])
    )[0]
    extra = dict(hp=v["post"], range=v["range"], prior_speed=v["prespeed"], early=v["early"])
    series = frame.series.to_numpy()
    for name, exposed in cases.items():
        take = []
        ctrl = []
        for k in np.unique(strata):
            ix = np.flatnonzero(exposed & ~v["unknown"] & (strata == k))
            ref = np.flatnonzero(unmatched & (strata == k))
            if not len(ix) or not len(ref):
                continue
            delta = cdist(main[ix], main[ref])
            delta[series[ix, None] == series[ref]] = np.inf
            delta[np.abs(v["post"][ix, None] - v["post"][ref]) > 25] = np.inf
            delta[np.abs(main[ix, None, 0] - main[ref, 0]) > 1.5] = np.inf
            q = delta.argmin(1)
            eligible = delta[np.arange(len(ix)), q] <= 2.9
            take.extend(ix[eligible])
            ctrl.extend(ref[q[eligible]])
        if len(take) < 12:
            continue
        take, ctrl = np.array(take), np.array(ctrl)
        obs = {**y, **extra}
        table = paired(frame, take, ctrl, np.column_stack(list(obs.values())).astype(float))
        for endpoint, (a, b, delta, lo, hi, low, high) in zip(obs, table):
            rows.append(
                dict(
                    test="matched",
                    model=name,
                    outcome=endpoint,
                    n=len(take),
                    available=exposed.sum(),
                    distinct=len(np.unique(ctrl)),
                    rate=a,
                    reference=b,
                    delta=delta,
                    low=lo,
                    high=hi,
                    own_low=low,
                    own_high=high,
                )
            )
            if endpoint in ["return32", "isolated", "alive64", "move64", "win"]:
                print(name, len(take), endpoint, np.round([a, b, delta, lo, hi], 4))


def score(d, z, frame, x, y, flags, detail, rows):
    r = z["r"]
    n = len(load_forecasts()[0])
    split = list(partners(d, r, n, "both", True))
    selected = ["repeat32", "isolated", "return32", "alive64", "move64", "win"]
    target = np.column_stack([y[k] for k in selected]).astype(float)
    # Batch a few endpoints in parallel under a single CPU thread.
    models = {}
    for key in x:
        print("fitting", key, flush=True)
        models[key] = np.column_stack(
            [predict(x[key].astype(float), target[:, j : j + 2], split) for j in range(0, len(selected), 2)]
        )
    for stage, mask in dict(
        all=r >= 0,
        core=r < n,
        extra=r >= n,
        screen=flags["smoke"],
        flash=flags["fresh_shooter"] | flags["fresh_victim"],
    ).items():
        f = frame[mask]
        w = weights(f)
        tests = [("base", "fresh"), ("lag", "fresh"), ("other", "fresh"), ("actual", "fresh")]
        if stage == "all":
            tests.extend([("smoke_age", "fresh"), ("flash_age", "fresh")])
        for ctl, test in tests:
            for j, endpoint in enumerate(selected):
                result = compare(f, target[mask, j], models[ctl][mask, j], models[test][mask, j], w)
                rows.append(dict(test="strict", model=test, control=ctl, stage=stage, outcome=endpoint, **result))
                if ctl == "base" and stage == "all":
                    print(endpoint, result)
    # Illustrative clocks, selected by magnitude of the model change.
    for name in ("settled", "shooter_new", "victim_new"):
        sel = np.flatnonzero(flags[name])
        shift = models["fresh"][:, 2] - models["base"][:, 2]
        k = sel[np.abs(shift[sel]).argmax()]
        print(
            name,
            frame.iloc[k][["series", "demo", "round"]].tolist(),
            z["tick"][k] - z["start"][k],
            z["i"][k],
            z["j"][k],
            models["base"][k, 2],
            models["fresh"][k, 2],
            y["return32"][k],
            detail["again"][k],
        )


def main():
    from refugegrid16 import read

    d = development()[0]
    frame, z, x, y, flags, detail = build(d, read())
    print(len(frame), detail["unknown"].sum(), "unknown weapon")
    rows = []
    for stage, mask in {"all": np.ones(len(frame), bool), **flags}.items():
        rows.append(
            dict(
                test="incidence",
                stage=stage,
                n=mask.sum(),
                early=detail["early"][mask].sum(),
                **{k: v[mask].sum() for k, v in y.items()},
            )
        )
    matched(frame, flags, detail, y, rows)
    score(d, z, frame, x, y, flags, detail, rows)
    pd.DataFrame(rows).to_csv(OUT / "refugeflash.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
