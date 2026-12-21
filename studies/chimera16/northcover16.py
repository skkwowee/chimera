"""Does off-ball motion matter a second after a preplant gun injury?

The initial risk set is deltagrid16, both sides have support and the
victim may die on impact. Require a carried C4 there. Freeze the target
site as the nearer radar footprint by route from that carrier. Forecast
at tick +64 conditional on play continuing unplanted with both sides
alive. Impact is a stale-information benchmark on this same sample, not
an unconditional injury forecast. State updates both rosters, aggregate
firing, health, carrying, zones, headings, and site presence through +64.
Focal adds motion by shooter, victim and original carrier. Near adds
movement by the other close allies or opponents. Remote adds movement
of living players who were >=900 world units from BOTH protagonists on
impact, excluding the original carrier. Use site-facing changes and
distance gains toward either site or the fight. Earlier substitutes the
preceding second of such movements for the same players. Wrong rotates
motion among living nonfocal, noncarrier teammates (sometimes unchanged).
Spectator estimates only. None establishes awareness or a tactical plan.

Resolution is a round end without a plant by injury+15s, plant is any
completed plant by that time. T_win is eventual. Pressure means Ts
outnumber CTs within 650 route units of the frozen target at +5s.
Remote_T and remote_CT require a remote player outside 650 at forecast
to survive inside at +5s. Score these only when at least one teammate
qualifies. Early round endings without a +5s sample are failures. All
held inputs end at +1s. Private cache includes future labels and poses.
Refits exclude both teams, event and map in development. Episode clocks
can overlap. Series then round then example weights, fixed-score series
bootstrap intervals. Integrate averages near predictions conditional on
remote entry using independent individual entry probabilities. These
are imperfect approximations to correlated movements. No_advance means
at most 30 route units of progress in the prior second. Still means
at most 40 units of horizontal displacement then. No_fire means the
candidate did not shoot from injury+1 tick through +64. Blocked groups
use obstruction by static geometry or smoke from candidate to the
opposite member of the injury pair at impact at range 900..1800 with
sound data. Gun, step without gun or neither are recorded in ticks
-31..0. No audibility claim. Alerts are first crossings within each round.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from deltagrid16 import read
from gapfresh16 import rotate
from grovebomb16 import ZONE, DemoParser, sources
from grovegrid16 import routes
from havenbomb16 import logistic
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights
from refugegrid16 import read as raw

FILE = OUT / "northcover-local.npz"


def load(d, z):
    if FILE.exists():
        with np.load(FILE) as f:
            for k in ("r", "tick", "i", "j"):
                np.testing.assert_array_equal(z[k], f[k])
            return dict(f)
    ref = raw()
    keys = ["r", "tick", "i", "j"]

    def idx(v):
        return pd.MultiIndex.from_arrays([v[k] for k in keys])

    ids = idx(ref).get_indexer(idx(z))
    assert (ids >= 0).all()
    sample = np.array([-64, -32, 0, 32, 64, 320])
    pick = np.searchsorted(ref["off"], sample)
    np.testing.assert_array_equal(ref["off"][pick], sample)
    x = ref["x"][ids[:, None], pick[None, :]]
    np.testing.assert_array_equal(x[:, 2], z["x"][:, -1])
    dist = routes(d, z["r"], x)
    plant = ref["plant"][ids] - z["tick"]
    alive = x[:, 4, :, 5] > 0
    use = (plant > 64) & (z["remaining"] > 64) & alive[:, :5].any(1) & alive[:, 5:].any(1)
    frame = d.iloc[z["r"]].reset_index(drop=True)
    names = frame.series.astype(str) + "/" + frame.demo
    jobs = {k: p for p, k in sources() if k in set(names)}
    assert len(jobs) == 83
    inv = np.zeros((len(x), 10, 3), bool)
    for m, (key, grp) in enumerate(frame.groupby(names).indices.items()):
        sub = grp[use[grp]]
        if not len(sub):
            continue
        t = z["tick"][sub] + 64
        starts = z["start"][sub]
        tab = DemoParser(str(jobs[key])).parse_ticks(
            ["health", "team_num", "inventory", "active_weapon_name", ZONE], ticks=np.unique(np.r_[starts, t]).tolist()
        )
        tab = tab[tab.team_num.isin([2, 3])].set_index(["tick", "steamid"])
        tab["carry"] = tab.inventory.apply(lambda y: isinstance(y, list) and "C4 Explosive" in y)
        tab["equipped"] = tab.active_weapon_name.fillna("").str.lower().isin(["c4 explosive", "c4"])
        for start in np.unique(starts):
            f = tab.loc[start]
            order = [j for team in (2, 3) for j in sorted(f.index[(f.team_num == team) & (f.health > 0)])]
            assert len(order) == 10
            ok = starts == start
            rec = tab.reindex(pd.MultiIndex.from_product([t[ok], order]))
            hp = rec.health.to_numpy(dtype=float, na_value=0).reshape(-1, 10)
            np.testing.assert_array_equal(hp, x[sub[ok], 4, :, 5])
            inv[sub[ok]] = (
                rec[["carry", "equipped", ZONE]].to_numpy(dtype=bool, na_value=False).reshape(-1, 10, 3)
                & (hp > 0)[:, :, None]
            )
        if m % 10 == 0:
            print(m, flush=True)
    assert inv[:, :, 0].sum(1).max() == 1 and not inv[:, 5:, 0].any()
    result = dict(x=x, dist=dist, plant=plant, use=use, inv=inv, **{k: z[k] for k in keys})
    np.savez(FILE, **result)
    return result


def setup(d, z, w):
    n = len(z["r"])
    u = np.arange(n)
    t = z["tick"]
    a, v = z["i"], z["j"]
    with np.load(OUT / "grovebomb-local.npz") as g:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(g[k], z[k])
        hold = g["carry"]
        center = g["center"]
        init = np.stack([hold, g["active"], g["zone"]], axis=2)
        np.testing.assert_array_equal(g["delay"] <= 15, w["plant"] <= 960)
        np.testing.assert_allclose(g["path"][:, :, 1], w["dist"][:, 2].transpose(0, 2, 1), atol=0.01)
    with np.load(OUT / "grovegrid-local.npz") as g:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(g[k], z[k])
        times = g["times"]
    x = w["x"]
    live = x[:, 4, :, 5] > 0
    fixed = hold.argmax(1)
    # Site assignment is frozen at injury, including when C4 changes hands.
    focus = w["dist"][u, 2, fixed].argmin(1)
    use = w["use"] & hold.any(1)
    origin = x[:, 2, :, :3]

    def norm(p):
        return np.linalg.norm(p, axis=-1)

    gap = np.minimum(norm(origin - origin[u, a, None]), norm(origin - origin[u, v, None]))
    other = (np.arange(10) != a[:, None]) & (np.arange(10) != v[:, None])
    remote = other & (gap >= 900) & ~hold
    dist = w["dist"][u, :, :, focus]
    otherdist = w["dist"][u, :, :, 1 - focus]
    time = (t - z["start"]) / 64
    active = x[:, 2, :, 5] > 0
    close = active & other & ~remote

    def static(j, inv):
        pos = x[:, j]
        valid = pos[:, :, 5] > 0
        carry, armed, zone = inv.transpose(2, 0, 1)
        rush = np.exp((time.clip(0, 115) - 115) / 25)
        stuff = [
            time,
            rush,
            time**2,
            z["dmg"],
            a < 5,
            active[u, v],
            valid[u, v],
            valid[u, a],
            carry.any(1),
            armed.any(1),
            (carry & zone).any(1),
            carry[u, a],
            carry[u, v],
            (carry & remote).any(1),
        ]
        for side in (np.arange(10) < 5, np.arange(10) >= 5):
            m = valid & side
            stuff.extend(
                [
                    m.sum(1),
                    (pos[:, :, 5] * m).sum(1) / 100,
                    (pos[:, :, 7] * m).sum(1) / 5000,
                    (m & remote).sum(1),
                    (m & zone).sum(1),
                ]
            )
        for site, route in [(focus, dist), (1 - focus, otherdist)]:
            length = route[:, j]
            prox = np.exp(-length / 750)
            aim = center[u, site, None, :2] - pos[:, :, :2]
            face = np.cos(np.arctan2(aim[:, :, 1], aim[:, :, 0]) - np.deg2rad(pos[:, :, 3]))
            now = (prox * carry).sum(1)
            stuff.extend([now, now**2, now * rush, (carry * face).sum(1), (length * carry).sum(1) / 2000])
            for side in (np.arange(10) < 5, np.arange(10) >= 5):
                m = valid & side
                access = m * prox
                stuff.extend(
                    [
                        access.sum(1),
                        access.max(1),
                        (access * remote).sum(1),
                        (access * face).sum(1),
                        (m & (length < 500)).sum(1),
                        access.sum(1) * now,
                    ]
                )
        return np.column_stack(stuff)

    old = static(2, init)
    now = static(4, w["inv"])
    event = times <= 64
    now = np.c_[
        now,
        ((x[:, 2, :, 5] - x[:, 4, :, 5])[:, :5]).sum(1) / 100,
        ((x[:, 2, :, 5] - x[:, 4, :, 5])[:, 5:]).sum(1) / 100,
    ]
    for s in [slice(0, 5), slice(5, 10)]:
        now = np.c_[now, event[:, s].sum(1)]

    def changes(start, end, which, wrong=False):
        perm = rotate(live & other & ~hold) if wrong else np.broadcast_to(np.arange(10), live.shape)
        delta = (dist[:, start] - dist[:, end]).clip(-250, 250) / 250
        alt = (otherdist[:, start] - otherdist[:, end]).clip(-250, 250) / 250

        # Heading change to static site bearing from the starting position.
        def turn(target):
            vec = target[:, None, :2] - x[:, start, :, :2]
            yaw = np.arctan2(vec[:, :, 1], vec[:, :, 0])
            return np.cos(yaw - np.deg2rad(x[:, end, :, 3])) - np.cos(yaw - np.deg2rad(x[:, start, :, 3]))

        towards = turn(center[u, focus])
        fight = turn(origin[u, a])
        fight2 = turn(origin[u, v])
        drift = (norm(x[:, start, :, :3] - origin[u, v, None]) - norm(x[:, end, :, :3] - origin[u, v, None])).clip(
            -250, 250
        ) / 250
        face = np.where(z["ours"], fight, fight2)

        def assign(b):
            return b[u[:, None], perm]

        delta, alt, towards, face, drift = [assign(q) for q in [delta, alt, towards, face, drift]]
        prox = np.exp(-dist[:, 4] / 750)
        result = []
        for team in (np.arange(10) < 5, np.arange(10) >= 5):
            m = live & team & which
            for q in (
                delta,
                delta.clip(0),
                delta * prox,
                alt,
                towards,
                towards * prox,
                face,
                drift,
                (delta - drift).clip(0),
            ):
                result.append((q * m).sum(1))
        return np.column_stack(result)

    allie = other & live
    near = changes(2, 4, close)
    far = changes(2, 4, remote)
    timing = changes(0, 2, remote)
    wrong = changes(2, 4, remote, True)
    focal = changes(2, 4, ~other)
    # Distinct original carrier gets separate motion regardless of role.
    c4 = changes(2, 4, hold)
    common = np.c_[now, focal, c4]
    base = np.c_[common, near]
    X = dict(
        impact=old,
        state=now,
        focal=common,
        near=base,
        remote=np.c_[base, far],
        earlier=np.c_[base, timing],
        wrong=np.c_[base, wrong],
    )
    # Outcome at injury+5, including no pressure credit on early round endings.
    occ = (dist[:, 5] <= 650) & (x[:, 5, :, 5] > 0) & (z["remaining"][:, None] >= 320)
    manifest = live & remote & (dist[:, 4] > 650)
    occupy = occ[:, :5].sum(1) > occ[:, 5:].sum(1)
    plant = w["plant"] <= 960
    end = (z["remaining"] <= 960) & ~plant
    yr = dict(
        plant=plant,
        end=end,
        T_win=d.win.to_numpy(float)[z["r"]],
        pressure=occupy,
        remote_T=(occ[:, :5] & manifest[:, :5]).any(1),
        remote_CT=(occ[:, 5:] & manifest[:, 5:]).any(1),
    )
    return (
        X,
        yr,
        use,
        dict(remote=manifest, focus=focus, dist=dist, quiet=~event[:, :, 2].any(1), other=allie, hold=hold),
    )


def fit(d, z, X, y, use):
    Y = np.column_stack(list(y.values())).astype(float)
    p = {k: np.full_like(Y, np.nan) for k in X}
    with np.load(OUT / "estuarybank-local.npz") as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(z[k], f[k])
        folds = f["strict_train"], f["strict_test"]
    frame = d.iloc[z["r"]]
    teams = frame.pair.str.split("|", regex=False)
    for n, (tr, te) in enumerate(zip(*folds, strict=True)):
        tr = tr & use
        te = te & use
        if not te.any():
            continue
        for k in ("event", "map"):
            assert set(frame[k][tr]).isdisjoint(frame[k][te])
        assert set(teams[tr].explode()).isdisjoint(teams[te].explode())
        for key, x in X.items():
            p[key][te] = logistic(x[tr], Y[tr], x[te])
        if n % 20 == 0:
            print(n, flush=True)
    assert all(np.isfinite(v[use]).all() for v in p.values())
    return {k: dict(zip(y, a.T, strict=True)) for k, a in p.items()}


def entrants(d, z, w, info, use):
    """Predict entry by each remote candidate. Score only eligible players.
    A player starts outside 650, must be alive inside at +5s. Compare role
    assignments on identical held candidate sets. Swapped motion cycles only
    among eligible players on that side. The paired subset requires a real
    reassignment opportunity. Alerts pick one slot per side at first crossing.
    """
    valid = use[:, None] & info["remote"]
    perm = rotate(valid)
    u, j = np.where(valid)
    k = perm[u, j]
    x = w["x"]
    end = x[u, 4, j]
    dist = info["dist"]
    here = dist[u, 4, j]
    site = info["focus"]
    alt = w["dist"][u, 4, j, 1 - site[u]]
    hold = w["inv"][:, :, 0]
    live = x[:, 4, :, 5] > 0
    prox = np.exp(-dist[:, 4] / 750) * live
    with np.load(OUT / "grovebomb-local.npz") as g:
        center = g["center"][np.arange(len(site)), site]
    with np.load(OUT / "grovegrid-local.npz") as g:
        times = g["times"]
    same = np.arange(10) // 5 == j[:, None] // 5
    far = np.linalg.norm(x[u, 4, :, :3] - end[:, None, :3], axis=-1)
    mask = (np.arange(10) != j[:, None]) & live[u]
    slot = np.arange(len(u))
    ally = (np.exp(-far / 750) * same * mask).max(1)
    enemy = (np.exp(-far / 750) * ~same * mask).max(1)
    delta = center[u, :2] - end[:, :2]
    yaw = np.arctan2(delta[:, 1], delta[:, 0])
    facing = np.cos(yaw - np.deg2rad(end[:, 3]))
    meter = ((here - 650) / 500).clip(0, 3)
    loc = np.exp(-meter)
    base = np.c_[
        j < 5,
        here / 2500,
        meter,
        loc,
        loc**2,
        alt / 2000,
        loc * (j < 5),
        facing,
        facing * loc,
        (z["tick"][u] - z["start"][u]) / 6400,
        end[:, 5] / 100,
        end[:, 7] / 5000,
        ally,
        enemy,
        hold[u, j],
        (hold * prox).sum(1)[u],
        (prox[u] * same).sum(1),
        (prox[u] * ~same).sum(1),
        (live[u] * same).sum(1),
        (live[u] * ~same).sum(1),
        z["ours"][u, j],
        (z["died"][u, z["j"][u]] <= 64),
        times[u, j] <= 64,
    ]

    def change(actor, start, mid, last):
        startp = x[u, start, actor]
        cur = x[u, last, actor]
        adv = (dist[u, start, actor] - dist[u, last, actor]).clip(-260, 260) / 260
        recent = (dist[u, mid, actor] - dist[u, last, actor]).clip(-130, 130) / 130
        gain = recent - adv
        vec = center[u, :2] - startp[:, :2]
        angle = np.arctan2(vec[:, 1], vec[:, 0])
        across = np.cos(angle - np.deg2rad(cur[:, 3])) - np.cos(angle - np.deg2rad(startp[:, 3]))
        speed = np.linalg.norm(cur[:, :2] - startp[:, :2], axis=-1).clip(0, 260) / 260
        reach = (meter - 1.4 * recent).clip(-1, 2)
        return np.c_[adv, recent, gain, speed, across, adv * loc, recent * loc, recent * facing, reach, reach.clip(0)]

    old = change(j, 0, 1, 2)
    fresh = change(j, 2, 3, 4)
    rotated = change(k, 2, 3, 4)
    X = {"state": base, "actual": np.c_[base, fresh], "lag": np.c_[base, old], "swap": np.c_[base, rotated]}
    y = ((dist[u, 5, j] <= 650) & (x[u, 5, j, 5] > 0) & (z["remaining"][u] >= 320)).astype(float)
    p = {key: np.zeros(len(u)) for key in X}
    with np.load(OUT / "estuarybank-local.npz") as f:
        folds = f["strict_train"], f["strict_test"]
    for a, b in zip(*folds, strict=True):
        tr = a[u]
        te = b[u]
        if not te.any():
            continue
        for name, arr in X.items():
            p[name][te] = logistic(arr[tr], y[tr, None], arr[te]).ravel()
    rows = []
    # Source is the opposing member of the injury pair. A firearm hit by
    # itself is not proof of a perceived sound. Separate the demo records.
    opp = np.where(z["ours"][u, j], z["i"][u], z["j"][u])
    blocked = ~(z["wall"][u, 1, j, opp] & ~z["screen"][u, 1, j, opp])
    gap = np.linalg.norm(x[u, 2, j, :3] - x[u, 2, opp, :3], axis=1)
    gun = z["emit"][u, 1, opp, 0] > 0
    step = z["emit"][u, 1, opp, 1] > 0
    with np.load(OUT / "demosound-local.npz") as sound:
        observed = sound["available"][z["r"][u]]
    sample = observed & blocked & (gap <= 1800)
    r = z["r"][u]
    t = z["tick"][u]
    for side, select in [("T", j < 5), ("CT", j >= 5)]:
        label = "named_" + side
        for name, m in [
            ("all", select),
            ("multiple", select & (k != j)),
            ("no_advance", select & (dist[u, 0, j] - dist[u, 2, j] <= 30)),
            ("still", select & (np.linalg.norm(x[u, 0, j, :2] - x[u, 2, j, :2], axis=1) <= 40)),
            ("no_fire", select & (times[u, j, 2] > 64)),
            ("first", select),
            ("blocked_gun", select & sample & gun),
            ("blocked_step", select & sample & ~gun & step),
            ("blocked_quiet", select & sample & ~gun & ~step),
        ]:
            ids = np.flatnonzero(m)
            if name == "first":
                earliest = first(m, r, t)
                ids = ids[np.isin(u[ids], u[earliest])]
            frame = d.iloc[r[ids]].reset_index(drop=True)
            wt = weights(frame)
            for key in ("state", "lag", "swap"):
                a = (y[ids] - p[key][ids]) ** 2
                b = (y[ids] - p["actual"][ids]) ** 2
                ci = compare(frame, a - b, wt)
                rows.append(
                    dict(
                        label=label,
                        group=name,
                        base=key,
                        model="actual",
                        n=len(ids),
                        positive=y[ids].sum(),
                        rate=wt @ y[ids],
                        mean=wt @ p["actual"][ids],
                        before=wt @ a,
                        brier=wt @ b,
                        gain=wt @ (a - b),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
        for key in p:
            # Ties prefer lowest slot in the first qualifying injury record.
            rank = np.lexsort((j, -p[key], u))
            ranked = rank[select[rank]]
            top = ranked[np.unique(u[ranked], return_index=True)[1]]
            for cutoff in (0.25, 0.4, 0.6):
                ids = first(np.isin(slot, top) & (p[key] >= cutoff), r, t)
                if not len(ids):
                    continue
                rows.append(
                    dict(
                        label=label,
                        group="alert",
                        model=key,
                        n=len(ids),
                        positive=y[ids].sum(),
                        rate=y[ids].mean(),
                        mean=p[key][ids].mean(),
                        threshold=cutoff,
                    )
                )
                if key == "actual" and cutoff == 0.4:
                    for ok in (1, 0):
                        valid_ids = ids[y[ids] == ok]
                        if not len(valid_ids):
                            continue
                        i = valid_ids[(p[key][valid_ids] - p["lag"][valid_ids]).argmax()]
                        q = u[i]
                        print(
                            label,
                            ok,
                            d.iloc[r[i]][["series", "demo", "round"]].to_dict(),
                            t[i],
                            z["i"][q],
                            z["j"][q],
                            info["hold"][q].argmax(),
                            site[q],
                            j[i],
                            dist[q, :, j[i]].round(),
                            gap[i],
                            gun[i],
                            step[i],
                            blocked[i],
                            p["lag"][i],
                            p["actual"][i],
                            w["plant"][q],
                            d.win.iloc[r[i]],
                            flush=True,
                        )
    entry = {k: np.zeros_like(valid, dtype=float) for k in p}
    for k in p:
        entry[k][u, j] = p[k]
    return rows, entry


def price(d, z, yr, use, X, entry, p):
    # Conditional learning sees true future entries in training only.
    # At inference average four mutually exclusive side-presence states.
    answer = []
    r, t = z["r"], z["tick"]
    targets = ("plant", "end", "T_win", "pressure")
    Y = np.column_stack([yr[k] for k in targets]).astype(float)
    flags = np.c_[yr["remote_T"], yr["remote_CT"]].astype(float)
    table = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    mix = {}
    for name, players in entry.items():
        prob = 1 - (1 - players.reshape(len(use), 2, 5)).prod(2)
        mix[name] = np.where(table[None].astype(bool), prob[:, None], 1 - prob[:, None]).prod(2)
        assert np.allclose(mix[name].sum(1), 1)
    with np.load(OUT / "estuarybank-local.npz") as f:
        folds = f["strict_train"], f["strict_test"]
    base = X["near"]
    value = np.zeros((len(r), 4, len(targets)))
    design = np.c_[base, flags]
    for a, b in zip(*folds, strict=True):
        tr = a & use
        te = b & use
        if not te.any():
            continue
        xt = np.c_[base[te].repeat(4, axis=0), np.tile(table, (te.sum(), 1))]
        value[te] = logistic(design[tr], Y[tr], xt).reshape(-1, 4, len(targets))
    pred = {k: (m[:, :, None] * value).sum(1) for k, m in mix.items()}
    for j, label in enumerate(targets):
        for name, ids in (("all", np.flatnonzero(use)), ("first", first(use, r, t))):
            frame = d.iloc[r[ids]].reset_index(drop=True)
            wt = weights(frame)
            for key in ("near", "remote", "swap", "lag"):
                basep = p[key][label] if key in ("near", "remote") else pred[key][:, j]
                estimate = pred["actual"][ids, j]
                y = Y[ids, j]
                a = (basep[ids] - y) ** 2
                b = (estimate - y) ** 2
                ci = compare(frame, a - b, wt)
                answer.append(
                    dict(
                        label=label,
                        group=name,
                        base=key,
                        model="integrate",
                        n=len(ids),
                        positive=y.sum(),
                        rate=wt @ y,
                        mean=wt @ estimate,
                        before=wt @ a,
                        brier=wt @ b,
                        gain=wt @ (a - b),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
    return answer


def report(d, z, w, yr, use, info, p, X):
    rows, entry = entrants(d, z, w, info, use)
    rows.extend(price(d, z, yr, use, X, entry, p))
    r, t = z["r"], z["tick"]
    remote = info["remote"]
    for label, y in yr.items():
        take = use.copy()
        side = slice(0, 5) if label == "remote_T" else slice(5, 10)
        if label.startswith("remote_"):
            take &= remote[:, side].any(1)
        firsts = first(take, r, t)
        for name, ids in (
            ("all", np.flatnonzero(take)),
            ("first", firsts),
            ("no_death", np.flatnonzero(take & ~(z["died"] <= 64).any(1))),
            ("away", np.flatnonzero(take & remote.any(1))),
        ):
            if name == "away" and label.startswith("remote_"):
                continue
            frame = d.iloc[r[ids]].reset_index(drop=True)
            weight = weights(frame)
            for base, key in (
                ("impact", "state"),
                ("state", "focal"),
                ("focal", "near"),
                ("near", "remote"),
                ("wrong", "remote"),
                ("earlier", "remote"),
                ("state", "remote"),
            ):
                if name != "all" and base not in ("near", "wrong", "earlier"):
                    continue
                obs = y[ids]
                prob = p[key][label][ids]
                a = (obs - p[base][label][ids]) ** 2
                b = (obs - prob) ** 2
                ci = compare(frame, a - b, weight)
                rows.append(
                    dict(
                        label=label,
                        group=name,
                        base=base,
                        model=key,
                        n=len(ids),
                        positive=int(obs.sum()),
                        mean=weight @ prob,
                        rate=weight @ obs,
                        before=weight @ a,
                        brier=weight @ b,
                        gain=weight @ (a - b),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
        for key in ("near", "remote"):
            prob = p[key][label]
            for threshold in (0.25, 0.4, 0.6):
                sel = first(take & (prob >= threshold), r, t)
                if not len(sel):
                    continue
                ok = y[sel] > 0
                rows.append(
                    dict(
                        label=label,
                        group="alert",
                        model=key,
                        n=len(sel),
                        positive=ok.sum(),
                        mean=prob[sel].mean(),
                        rate=ok.mean(),
                        threshold=threshold,
                        lead5=np.sum(ok & (w["plant"][sel] >= 384)) if label == "plant" else None,
                    )
                )
            if label.startswith("remote_") and key == "remote":
                for yes in (True, False):
                    ids = first(take & (prob >= 0.25), r, t)
                    ids = ids[y[ids] == yes]
                    if not len(ids):
                        continue
                    m = ids[(prob[ids] - p["near"][label][ids]).argmax()]
                    player = np.flatnonzero(remote[m, side]) + (5 if label == "remote_CT" else 0)
                    print(
                        label,
                        yes,
                        d.iloc[r[m]][["series", "demo", "round"]].to_dict(),
                        t[m],
                        z["i"][m],
                        z["j"][m],
                        info["hold"][m].argmax(),
                        info["focus"][m],
                        player,
                        info["dist"][m, 2:, player].round(),
                        p["near"][label][m],
                        prob[m],
                        w["plant"][m],
                        yr["T_win"][m],
                        flush=True,
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "northcover.csv", index=False, float_format="%.9f")
    print(
        out.loc[
            (out.group == "all") & out.base.isin(["near", "wrong", "earlier"]),
            ["label", "base", "n", "positive", "before", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d = development()[0]
    z = read()
    w = load(d, z)
    X, y, use, info = setup(d, z, w)
    print("cohort", int(use.sum()), flush=True)
    p = fit(d, z, X, y, use)
    report(d, z, w, y, use, info, p, X)


if __name__ == "__main__":
    main()
