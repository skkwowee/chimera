"""Onyx. Does turning toward a gun report precede visible contact?

Development only. Start from Malachite Initial's 3382 helper records.
A helper was quiet for 32 ticks and had no enemy on four sampled
screens before or at a friendly gun injury. The injured player lived
through the wound tick. The sole nearby report sector, 30 to 150
degrees from current yaw, appears at impact. Subsequent updates keep
a living helper who has not discharged since the wound and has no
potential enemy screen at ANY tick since it. Sample relaxes this last
rule to multiples of eight ticks only, matching Nephrite at +38.
Screen uses nominal viewport, scope, static triangles, smoke and flash.
Neither actual gun audibility nor actual awareness is available.

Primary before scoring. At +38, strict held Brier of Lock vs Travel for
the helper personally dealing gun damage to the original shooter by
+128. Repeat at +0,8,16,24,32. Both include the wounded ally's initial
and last living bearings, own motion, yaw, prior sampled screens, gear,
ally screen availability, and 30-degree anonymous gun side, including
how far movement heads toward it. Lock adds the angular difference
between current yaw and the frozen gun sector. Blind knows unsigned
gun magnitude only. Body omits post-wound yaw. Yaw omits movement
alignment to report only. Peer, Mirror and Stale replace the Lock
interaction with another ally's relative sector (or zero), random sign
or +16 facing respectively. Earlier updates use the available facing.
Oracle adds true opponent angle and open ray to Travel. Plus adds them
to Lock. These two controls use privileged data only for diagnostics.

Models fit all eligible opportunities separately at each clock by
grouped ridge, same penalty as Nephrite. Strict holds out map, teams
and event. Teams holds out teams and event. Maps holds out map. Refits
overlap. Bootstrap intervals keep fitted predictions fixed and sample
whole series. Positive gains favor the first model. Matched_hit compares
the +38 model to earlier forecasts on the common remaining risk set.
Onset compares held forecasts at +38 in descriptive slices. Aligned
needs a final error <=25 degrees to the report. Entry needs at least
25 degrees error reduction too. Quiet entry means the first 16 ticks
stayed within five degrees of impact yaw, early entry violates that
limit. Turned is a >=25 degree final turn. Opposite places the ally
15..165 degrees from initial yaw on the opposite side from the report.
Onset rows give raw hit-rate intervals and expected counts from Lock
and Travel under expected and old, respectively. All other comparisons
are sensitivity tests on development records.

Trade requires the original opponent to kill the injured player before
the helper kills them, both gun deaths and helper alive through +128 or
round end. Late and Half require the first helper discharge at least
16 and 32 ticks after the forecast and no later than their damage.
Far needs >=64 ticks before damage only. Untimely or unrelated events
stay in the denominator. Calls use the first crossing per round per
update, resolving simultaneous candidates by higher score. Median lead
times are for correct hits only. Shot is any personal gun discharge,
not necessarily aimed at the target. No causal claim or latent intent.
"""

import numpy as np
import pandas as pd
from epidotecue16 import angle, eye, norm
from gaplivecache16 import FIELDS, DemoParser, sources
from garnetcue16 import stats
from history16 import OUT
from labradoritecue16 import base, cosine, sine, wrap
from malachitecue16 import series
from peonycue16 import slot
from perception16 import frame
from recoverfield16 import rays
from varisciteview16 import ridge

FILE = OUT / "onyxcue-local.npz"
OFF = np.arange(39)


def parse(path, name, frame, tick):
    bounds = np.load(OUT / "smokecenters_local" / (name.replace("/", "_") + ".npz"))["rounds"]
    s, e = bounds[frame["round"].to_numpy() - 1].T
    times = tick[:, None] + OFF
    live = times <= e[:, None]
    all_ticks = np.unique(np.r_[s, times[live]])
    roster = DemoParser(str(path)).parse_ticks(["team_num", *FIELDS], ticks=all_ticks.tolist())
    roster = roster[roster.team_num.isin([2, 3])].set_index(["tick", "steamid"])
    assert roster.index.is_unique
    roster_by_start = {}
    for when in np.unique(s):
        at = roster.loc[when]
        order = [sorted(at.index[(at.team_num == side) & (at.health > 0)]) for side in (2, 3)]
        assert list(map(len, order)) == [5, 5]
        roster_by_start[when] = order[0] + order[1]
    ids = np.asarray([roster_by_start[k] for k in s], np.uint64)
    index = pd.MultiIndex.from_arrays(
        [np.repeat(times.ravel(), 10), np.broadcast_to(ids[:, None], (*times.shape, 10)).ravel()]
    )
    x = roster.reindex(index)[FIELDS].fillna(0).to_numpy("f").reshape(len(tick), len(OFF), 10, -1)
    x[~live] = 0
    return x


def initial():
    t, c, actors, pose, cue = series()
    use = c["initial"][actors] & c["clear"][actors]
    ids = actors[use]
    assert len(ids) == 3382
    w, first, g = np.unique(c["g"][ids], return_index=True, return_inverse=True)
    f = c["f"].iloc[ids[first]].reset_index(drop=True)
    keys = {k: t[k][w] for k in ("r", "tick", "v", "k")}
    if not FILE.exists():
        names = f.series.astype(str) + "/" + f.demo
        paths = {name: path for path, name in sources() if name in set(names)}
        x = np.zeros((len(w), len(OFF), 10, len(FIELDS)), "f")
        for k, (name, ix) in enumerate(names.groupby(names).indices.items()):
            x[ix] = parse(paths[name], name, f.iloc[ix], keys["tick"][ix])
            if k % 10 == 0:
                print(k, len(ix), len(paths), flush=True)
        np.savez(FILE, **keys, off=OFF, x=x)
    with np.load(FILE) as bank:
        for k, val in keys.items():
            np.testing.assert_array_equal(bank[k], val)
        np.testing.assert_array_equal(OFF, bank["off"])
        x = bank["x"]
    p = x[g, :, c["j"][ids]]
    np.testing.assert_array_equal(p[:, :, [0, 1, 3, 5]], pose[use, 40:79])
    return t, c, ids, g, x, cue[use]


def prepare():
    t, c, ids, g, x, cue = initial()
    u = c["g"][ids]
    f = c["f"].iloc[ids].reset_index(drop=True)
    w, h = np.unique(g, return_index=True)
    np.testing.assert_array_equal(w, np.arange(len(x)))
    with np.load(OUT / "refugegrid-local.npz") as a:
        e = pd.MultiIndex.from_arrays([a[k] for k in ("r", "tick", "i", "j")]).get_indexer(
            pd.MultiIndex.from_arrays([t[k][u[h]] for k in ("r", "tick", "k", "v")])
        )
        assert (e >= 0).all()
        sample = np.arange(0, 39, 8)
        np.testing.assert_array_equal(x[:, sample], a["x"][e][:, a["off"].searchsorted(sample)])
    # Every original roster slot remains in its native absolute side.
    good = (x[..., 5] > 0).any(2)
    xs = x[good]
    rr, tt = np.where(good)
    dates = t["clock"][u[h]][rr] + tt / 64
    wall, smoke = rays(f.iloc[h[rr]].reset_index(drop=True), xs, dates)
    open_line = wall & ~smoke
    clear = np.zeros((*x.shape[:3], 10), bool)
    shown = clear.copy()
    clear[good] = open_line
    shown[good] = (
        np.concatenate([frame(q, q[..., 10] > 0)[1] for q in np.array_split(xs, 32)])
        & open_line
        & (xs[..., 14, None] <= 0)
    )
    a = c["j"][ids]
    v = t["v"][u]
    b = t["k"][u]
    enemy = np.arange(10) // 5 != a[:, None] // 5
    screen = (shown[g, :, a] & enemy[:, None]).any(-1)
    assert not screen[:, 0].any()
    face = x[g, :, a]
    ally = x[g, :, v]
    shooter = x[g, :, b]
    side = (shown[g, :, v] & enemy[:, None]).any(-1)
    grid = clear[g, :, a, b]
    s = shown[g, :, a, b]
    motion, last, aux = base(t, c)
    prev = c["p"][ids, 3]
    pace = norm(prev[:, :2] - face[:, 0, :2]) / 30
    baseline = np.c_[motion[ids], last[ids], c["silent"][ids], abs(cue) / 90, cosine(cue), abs(cue) > 105, pace]
    wrong = c["audio"][t["wrong"][ids], 1, 0]
    peer = wrap(30 * wrong.argmax(1)) * wrong.any(1)
    z = dict(
        f=f,
        actor=a,
        ally=v,
        attacker=b,
        face=face,
        other=ally,
        source=shooter,
        side=side,
        screen=screen,
        permitted=grid,
        apparent=s,
        group=t["group"][u],
        folds=t["folds"],
        cue=cue,
        peer=peer,
        initial=baseline,
        origin=prev,
        near=aux["near"][ids],
        mirror=np.random.default_rng(16).choice([-1, 1], len(cue)),
        trade=c["y"]["trade"][ids],
        rel=aux["rel"][ids],
    )
    z.update({k: c[k][ids] for k in ("r", "tick", "lost", "shot", "killed", "victim_fell", "hit")})
    assert z["group"].max() + 1 == len(z["folds"]["strict"][0][0])
    print(
        "wounds, helpers, any sight, original shooter, on original line",
        len(x),
        len(a),
        screen.any(1).sum(),
        s.any(1).sum(),
        grid.any(1).sum(),
        flush=True,
    )
    return z


def design(z, t):
    p = z["face"]
    r = z["other"]
    row = np.arange(len(p))
    x = p[:, 0]
    q = p[:, t]
    initial = x[:, 3]
    p8 = p[:, t - 8] if t >= 8 else z["origin"]
    # Mark the most recent living position of the victim.
    last = np.where(r[:, : t + 1, 5] > 0, np.arange(t + 1), 0).max(1)
    ally = r[row, last]
    opp = z["source"][:, t]
    alive = r[:, t, 5] > 0
    vel = q[:, :2] - p8[:, :2]
    speed = norm(vel) / 30
    travel = q[:, :2] - x[:, :2]
    amount = norm(travel) / 130
    movement = angle(travel)
    facing = angle(vel)
    target = angle(ally[:, :2] - q[:, :2])
    loss = x[:, 5] - q[:, 5]
    near = z["near"]
    cue = z["cue"]
    spin = wrap(q[:, 3] - initial)
    old_spin = wrap(p[:, min(16, t), 3] - initial)
    shift = wrap(q[:, 3] - p8[:, 3])
    yaw = wrap(p[:, : t + 1, 3] - initial[:, None])
    rates = np.c_[
        sine(spin),
        cosine(spin),
        abs(spin) / 90,
        spin / 90,
        sine(old_spin),
        abs(old_spin) / 90,
        sine(shift),
        abs(shift) / 90,
        abs(spin) > 25,
        np.max(abs(yaw), axis=1) / 130,
        np.clip(shift / 20, -1, 1),
        np.clip((q[:, 4] - x[:, 4]) / 20, -2, 2),
    ]
    ready = np.c_[
        q[:, 5] / 100,
        loss / 50,
        q[:, 9:12],
        q[:, 8] <= 0,
        q[:, 14] > 0,
        alive,
        last / 38,
        r[:, t, 5] / 100,
        (r[:, 0, 5] - r[:, t, 5]) / 100,
        z["side"][:, t],
        z["side"][:, : t + 1].any(1),
    ]
    drive = np.c_[
        speed,
        speed**2,
        amount,
        amount**2,
        amount * sine(movement - initial),
        amount * cosine(movement - initial),
        speed * sine(facing - initial),
        speed * cosine(facing - initial),
        norm(eye(q) - eye(ally)) / 1500,
    ]

    def walk(bearing):
        return np.c_[
            speed * cosine(facing - bearing),
            amount * cosine(movement - bearing),
            speed * sine(facing - bearing),
            amount * sine(movement - bearing),
            speed * (cosine(facing - bearing) > 0.8),
            amount * (cosine(movement - bearing) > 0.8),
        ]

    def aim(bearing, at):
        gap = abs(wrap(at - bearing))
        prev = abs(wrap(initial - bearing))
        steady = np.exp(-gap / 25)
        return np.c_[
            steady,
            (gap <= 15),
            (gap <= 30),
            (gap <= 45),
            gap / 180,
            (prev - gap) / 90,
            steady * amount,
            steady * near,
            steady * (abs(spin) >= 25),
            steady * speed,
            steady * alive,
            sine(bearing - initial) * sine(spin),
        ]

    ally0 = z["rel"] + initial
    reported = initial + cue
    first = np.c_[
        z["initial"], ready, drive, walk(target), walk(ally0), cosine(target - initial), sine(target - initial)
    ]
    full = np.c_[first, rates, aim(ally0, q[:, 3]), aim(target, q[:, 3]), aim(ally[:, 3], q[:, 3])]
    d = np.c_[np.sign(cue), sine(cue), sine(cue) * near, cosine(reported - target)]
    route = walk(reported)
    new = aim(reported, q[:, 3])
    root = np.c_[full, d, route]
    live = np.c_[root, new]
    result = dict(
        blind=full,
        travel=root,
        body=np.c_[first, d, route],
        yaw=np.c_[full, d, new],
        lock=live,
        mirror=np.c_[root, aim(initial + cue * z["mirror"], q[:, 3])],
        peer=np.c_[root, aim(initial + z["peer"], q[:, 3])],
        stale=np.c_[root, aim(reported, initial + old_spin)],
    )
    # Privileged controls are diagnostic, never used for the call.
    same = opp[:, 5] > 0
    now = angle(opp[:, :2] - q[:, :2])
    truth = np.c_[
        same,
        z["permitted"][:, t],
        z["permitted"][:, : t + 1].any(1),
        np.exp(-norm(eye(opp) - eye(q)) / 650) * same,
        aim(now, q[:, 3]) * same[:, None],
    ]
    result.update(oracle=np.c_[root, truth], plus=np.c_[live, truth])
    return result


def alerts(z, age, use, prob):
    order = np.lexsort((-prob, z["tick"], z["r"]))
    order = order[use[order]]
    return order[np.unique(z["r"][order], return_index=True)[1]]


def compare(z, rows, label, age, split, name, ref, m, y, p, q):
    if m.sum() == 0:
        return
    err = ((y - p) ** 2)[m]
    prev = ((y - q) ** 2)[m]
    gain = prev - err
    rows.append(
        dict(
            scope=label,
            age=age,
            split=split,
            model=name,
            ref=ref,
            n=m.sum(),
            events=y[m].sum(),
            expected=p[m].sum(),
            loss=err.mean(),
            old=prev.mean(),
            gain=gain.mean(),
            **stats(z["f"].iloc[m], gain),
        )
    )


def med(lag):
    return np.median(lag) if len(lag) else np.nan


def evaluate(z, rows, age, screen):
    s = z["screen"][:, : age + 1]
    obscured = ~(s[:, ::8] if screen == "sample" else s).any(1)
    live = (z["face"][:, age, 5] > 0) & (z["lost"] > age) & (z["shot"] > age)
    use = obscured & live
    hit = z["hit"] <= 128
    lead = z["shot"] - age
    assert (z["hit"][use] > age).all()
    report = z["shot"] <= z["hit"]
    target = dict(
        hit=hit,
        trade=z["trade"],
        late=hit & (lead >= 16) & report,
        half=hit & (lead >= 32) & report,
        far=hit & ((z["hit"] - age) >= 64),
        fire=z["shot"] <= 128,
    )
    labels = np.column_stack(list(target.values())).astype(float)
    inputs = design(z, age)
    fore = {}
    for name, a in inputs.items():
        assert np.isfinite(a).all()
        pred = ridge(a, labels, use, z["group"], z["folds"], 95, True)
        for split, p in pred.items():
            fore[split, name] = p.clip(0, 1)
    print(age, screen, use.sum(), labels[use].sum(0), flush=True)
    for split in z["folds"]:
        for key, ref in [("lock", q) for q in ("travel", "blind", "peer", "stale", "mirror", "body", "yaw")] + [
            ("travel", "blind"),
            ("plus", "oracle"),
            ("oracle", "travel"),
        ]:
            for j, (task, y) in enumerate(target.items()):
                core = screen == "exact" and age == 38
                if not core and (task != "hit" or key != "lock" or ref not in ("travel", "blind")):
                    continue
                if split != "strict" and (key != "lock" or ref not in ("travel", "blind")):
                    continue
                compare(
                    z,
                    rows,
                    screen + "_" + task,
                    age,
                    split,
                    key,
                    ref,
                    use,
                    y,
                    fore[split, key][:, j],
                    fore[split, ref][:, j],
                )
    strict = {k: v for (s, k), v in fore.items() if s == "strict"}
    for model in ("lock", "travel", "blind"):
        p = strict[model][:, 0]
        for cut in [0.10, 0.15, 0.20]:
            a = alerts(z, age, use & (p >= cut), p)
            if not len(a):
                continue
            good = a[hit[a]]
            rows.append(
                dict(
                    scope=screen + "_calls",
                    age=age,
                    split="strict",
                    model=model,
                    n=len(a),
                    events=len(good),
                    expected=p[a].sum(),
                    cut=cut,
                    shot_ticks=med(lead[good]),
                    hit_ticks=med(z["hit"][good] - age),
                    late=target["late"][a].sum(),
                    half=target["half"][a].sum(),
                    far=target["far"][a].sum(),
                    trade=z["trade"][a].sum(),
                    all_shots=(z["shot"][a] <= 128).sum(),
                    removed=s[a].any(1).sum(),
                    removed_hits=s[good].any(1).sum(),
                )
            )
    if age == 38:
        print(
            "newly seen all, hits, trade, shooter",
            [(use & s.any(1) & m).sum() for m in [live, hit, z["trade"], z["apparent"].any(1)]],
        )
        for name, filter_ in dict(
            no_ally_screen=~z["side"].any(1),
            no_hp=z["face"][:, 0, 5] == z["face"][:, age, 5],
            no_line=~z["permitted"].any(1),
            opposite=(z["rel"] * z["cue"] < 0) & (abs(z["rel"]) >= 15) & (abs(z["rel"]) <= 165),
            unseen=~s.any(1),
            screened=s.any(1),
            not_turned=abs(wrap(z["face"][:, 0, 3] - z["face"][:, age, 3])) < 25,
        ).items():
            compare(
                z,
                rows,
                screen + "_" + name,
                age,
                "strict",
                "lock",
                "travel",
                use & filter_,
                hit,
                strict["lock"][:, 0],
                strict["travel"][:, 0],
            )
    return use, strict


def cases(z, final, sample):
    use, bank = final
    p = bank["lock"][:, 0]
    aged = p - bank["travel"][:, 0]
    order = alerts(z, 38, use & (p >= 0.15), p)
    high = np.zeros(len(use), bool)
    high[order] = True
    new = sample[0] & ~use
    face = z["face"]
    first = np.where(z["screen"], OFF, 999).min(1)
    old = face[:, 0, 3]
    onset = np.where(abs(wrap(face[:, :, 3] - old[:, None])) >= 25, OFF, 999).min(1)
    quiet = (abs(wrap(face[:, :17, 3] - old[:, None])) <= 5).all(1)
    for name, select in dict(
        fresh=quiet & high & z["trade"],
        lead=high & z["trade"] & (z["shot"] >= 54),
        trade=high & z["trade"],
        other=high & (z["hit"] < 999) & (z["shot"] >= 70),
        miss=high & (z["hit"] > 128),
        seen=new & (z["hit"] <= 128),
    ).items():
        ii = np.flatnonzero(select)
        if not len(ii):
            continue
        k = ii[np.argmax(aged[ii])]
        f = z["f"].iloc[k]
        print(
            name,
            "r,t",
            z["r"][k],
            z["tick"][k],
            f.demo,
            f["round"],
            "helper victim enemy",
            *[slot(z[a][k]) for a in ("actor", "ally", "attacker")],
            "angles absolute yaw, rel ally, rel report",
            np.round([old[k], z["rel"][k], z["cue"][k]], 2),
            "yaw ages 8 16 24 32 38",
            np.round(face[k, [8, 16, 24, 32, 38], 3], 2),
            "onset first-screen",
            onset[k],
            first[k],
            "fire hit trade-tick allyloss death",
            *[z[a][k] for a in ("shot", "hit", "killed", "victim_fell", "lost")],
            "p ally walk lock",
            np.round([(sample[1] if new[k] else bank)[q][k, 0] for q in ("blind", "travel", "lock")], 4),
            flush=True,
        )


def onset(z, use, bank, rows):
    # Descriptive subgroups at +38. No later screen, firing or survival filters.
    face = z["face"]
    delta = wrap(face[:, :, 3] - face[:, 0, None, 3])
    fresh = (abs(delta[:, :17]) <= 5).all(1)
    aligned = abs(wrap(delta[:, -1] - z["cue"])) <= 25
    gained = (abs(z["cue"]) - abs(wrap(delta[:, -1] - z["cue"]))) >= 25
    turns = abs(delta[:, -1]) >= 25
    lead = z["shot"] - 38
    hit = z["hit"] <= 128
    first = np.where((abs(delta) >= 25) & (face[:, :, 5] > 0), OFF, 999).min(1)
    for name, ok in dict(
        quiet_entry=fresh & aligned & gained,
        early_entry=~fresh & aligned & gained,
        fresh_other=fresh & turns & ~aligned,
        preturned=~fresh & turns & ~aligned,
        turned=turns,
        steady=~turns,
        aligned=aligned,
        unaligned=~aligned,
        opposite_aligned=aligned & (z["cue"] * z["rel"] < 0) & (abs(z["rel"]) > 15) & (abs(z["rel"]) < 165),
    ).items():
        m = use & ok
        k = m & hit
        if not m.any():
            continue
        rows.append(
            dict(
                scope="onset",
                age=38,
                model=name,
                n=m.sum(),
                events=k.sum(),
                expected=bank["lock"][m, 0].sum(),
                old=bank["travel"][m, 0].sum(),
                onset_ticks=med(first[m & (first <= 38)]),
                hit_ticks=med(z["hit"][k] - 38),
                shot_ticks=med(lead[k]),
                all_shots=(m & (z["shot"] <= 128)).sum(),
                trade=(m & z["trade"]).sum(),
                late=(k & (lead >= 16)).sum(),
                half=(k & (lead >= 32)).sum(),
                far=(k & (z["hit"] >= 102)).sum(),
                **stats(z["f"].iloc[m], hit[m].astype(float)),
            )
        )


def main():
    z = prepare()
    rows = []
    sample = evaluate(z, rows, 38, "sample")
    assert sample[0].sum() == 3216
    forecasts = {k: evaluate(z, rows, k, "exact") for k in [0, 8, 16, 24, 32, 38]}
    use, best = forecasts[38]
    onset(z, use, best, rows)
    for age, (m, b) in forecasts.items():
        for model in ("lock", "travel"):
            compare(
                z,
                rows,
                "matched_hit",
                age,
                "strict",
                "lock",
                model,
                use & m,
                z["hit"] <= 128,
                best["lock"][:, 0],
                b[model][:, 0],
            )
    cases(z, forecasts[38], sample)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "onyxcue.csv", index=False, float_format="%.10g")
    print(
        df[(df.scope == "exact_hit") & (df.ref == "travel") & (df.model == "lock")]
        .dropna(axis=1, how="all")
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
