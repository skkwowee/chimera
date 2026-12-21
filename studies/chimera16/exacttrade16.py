"""Trade forecasts conditional on an observed first opposing firearm death.

The first forecast sees the killer, victim and poses through tick -1.
Updated forecasts see through +16 or +32. A live teammate must kill the
original killer by firearm strictly after the landmark through opening+128.
Round endings and nontrades are retained as negatives. Every comparison
refits on the same at-risk roster, with the same available alternatives.
Future trade times and helper gunshot times are labels only. Development only.
Five-way Brier is the sum over four helpers plus no trade. Event is the
binary Brier reduction, role holds control event mass fixed and changes
the identity mix only. Intervals resample series with held forecasts fixed.
A named call requires p>=0.20. Before_shot counts correct calls at least
32 ticks before that helper's first reported discharge since the opening.
Quiet excludes reported fire and opposing firearm damage by or to helpers
from tick -32 through the forecast, or through -1 for the first model.
No_action uses only ticks 0 through forecast. Unchanged also requires
unchanged HP on the four helpers and the opening killer from tick -1.
Wall and smoke geometry estimate lines of sight, not actual perception.
Coarse comparisons freeze temporal pose information only. They share the
same pre-death resources and event cues. One missing -8 sample carries
the earlier -16 geometry for that control. At later clocks only a
complete current state with the attacker and at least one helper alive is
needed. The trajectory test at +32 uses +16 motion history when available.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fusehunt16 import fit
from fuserisk16 import sets
from gapdouble16 import setup
from history16 import OUT, development, load_forecasts
from recoverfield16 import rays

TIMES = (-32, -16, -8, -1, 16, 32)


def outcomes(r, tick, k, v, events):
    assert len(np.unique(r)) == len(r)
    assert (np.diff(events[:, 0]) >= 0).all()
    helpers = v[:, None] // 5 * 5 + np.arange(5)
    helpers = helpers[helpers != v[:, None]].reshape(-1, 4)
    wait = np.full((len(r), 4), 999, int)
    fire = wait.copy()
    lost = wait.copy()
    killer_lost = np.full(len(r), 999, int)
    prior = {cut: np.zeros((len(r), 4, 6), float) for cut in (-1, 16, 32)}
    strict = np.zeros(len(r), bool)
    for q, key in enumerate(r):
        left, right = np.searchsorted(events[:, 0], [key, key + 1])
        _, t, a, b, gun, kind, amount = events[left:right].T
        lag = t - tick[q]
        dead = np.flatnonzero(kind == 1)
        h = dead[0]
        assert lag[h] == 0 and gun[h] == 1 and a[h] == k[q] and b[h] == v[q]
        assert k[q] // 5 != v[q] // 5 and (lag[dead] == 0).sum() == 1
        assert np.all(np.diff(t) >= 0)
        active = gun == 1
        hurt = active & (kind == 0) & (amount > 0) & (a >= 0) & (b >= 0) & (a // 5 != b // 5)
        shot = active & (kind == 2)
        killer_lost[q] = lag[dead[b[dead] == k[q]]].min(initial=999)
        for j, helper in enumerate(helpers[q]):
            lost[q, j] = lag[dead[b[dead] == helper]].min(initial=999)
            fire[q, j] = lag[shot & (a == helper) & (lag >= 0)].min(initial=999)
            trade = dead[(a[dead] == helper) & (b[dead] == k[q]) & active[dead] & (lag[dead] <= 128)]
            if len(trade):
                ret = lag[trade[0]]
                assert len(trade) == 1 and 0 < ret <= lost[q, j] and ret == killer_lost[q]
                wait[q, j] = ret
                strict[q] = trade[0] == dead[1] and (lag[dead] == ret).sum() == 1
            for cut, info in prior.items():
                scope = (lag >= (-32 if cut < 0 else 0)) & (lag <= cut)
                attack = scope & hurt & (a == helper)
                victim = scope & hurt & (b == helper)
                bursts = scope & shot & (a == helper)
                info[q, j] = [
                    bursts.any(),
                    attack.any(),
                    victim.any(),
                    (attack & (b == k[q])).any(),
                    (victim & (a == k[q])).any(),
                    np.log1p(bursts.sum()),
                ]
    assert (np.sum(wait <= 128, 1) <= 1).all()
    return dict(helpers=helpers, wait=wait, fire=fire, lost=lost, killer_lost=killer_lost, prior=prior, strict=strict)


def fields(d, z):
    # Batch all observed scene clocks in one geometry pass. Each smoke
    # lookup uses only events up to that clock. Missing poses are excluded.
    col = np.searchsorted(z["offsets"], TIMES)
    np.testing.assert_array_equal(z["offsets"][col], TIMES)
    seen = z["present"][:, col].all(2)
    i, j = np.where(seen)
    time = z["clock"][i] + np.array(TIMES)[j] / 64
    frame = z["x"][:, col]
    vis, smoke = rays(d.iloc[z["r"][i]].reset_index(drop=True), frame[i, j], time)
    wall = np.zeros((*seen.shape, 10, 10), bool)
    wall[i, j] = vis & ~smoke
    # The only missing pre-death sample is at -8. Use the entire earlier
    # -16 geometry including its wall mask, never the later -1 state.
    miss = ~seen[:, TIMES.index(-8)]
    assert miss.sum() == 1 and seen[miss, TIMES.index(-16)].all()
    for arr in [frame, wall, seen]:
        arr[miss, TIMES.index(-8)] = arr[miss, TIMES.index(-16)]
    return {mark: (frame[:, m], wall[:, m], seen[:, m]) for m, mark in enumerate(TIMES)}


def stack(*vals):
    return np.stack(np.broadcast_arrays(*vals), axis=2).astype(float)


def combine(*vals):
    return np.concatenate(vals, axis=2)


def design(z, o, f, cut):
    x, open_ray, present = f[cut]
    living = x[..., 5] > 0
    n = len(x)
    h = np.arange(n)[:, None]
    j = o["helpers"]
    k = z["killer"][:, None]
    v = z["victim"][:, None]
    before = f[-1][0]
    # The victim position is not updated after death.
    helper_live = living[h, j]
    killer_live = living[h, k][:, 0]
    exact = f[-1][2] & ((before[..., 5] > 0).all(1))
    keep = present & exact & helper_live.any(1) & killer_live
    if cut < 0:
        for earlier in (-32, -16, -8):
            assert f[earlier][2].all() and (f[earlier][0][..., 5] > 0).all()
        assert keep.all()
    else:
        np.testing.assert_array_equal(helper_live[present], o["lost"][present] > cut)
        np.testing.assert_array_equal(killer_live[present], o["killer_lost"][present] > cut)
    assert (o["wait"][keep] > cut).all()
    ok = helper_live[keep]
    assert ((o["wait"][keep] <= 128) <= ok).all()
    # Cyclically permute within eligible living candidates only.
    col = np.arange(4)
    abc = (col[:, None] + np.arange(1, 5)) % 4
    rot = np.take_along_axis(j, abc[col, helper_live[:, abc].argmax(2)], axis=1)

    def resources(u):
        clip = (u[h, j, 8] > 0) & (u[h, j, 9] == 0)
        return stack(u[h, j, 5] / 100, u[h, k, 5] / 100, clip, u[h, j, 9] > 0, u[h, j, 14], u[h, k, 14])

    def spatial(u, ray, aim=None):
        source = u if aim is None else aim
        theta = degrees(source)
        ally = np.where((u[h, v, 5] > 0)[..., None], u[h, v, :3], before[h, v, :3])
        dist = np.linalg.norm(u[h, j, :3] - ally, axis=2)
        foe = np.linalg.norm(u[h, j, :3] - u[h, k, :3], axis=2)
        vis = ray[h, j, k]
        facing = np.exp(-theta[h, j, k] / 20)
        incoming = np.exp(-theta[h, k, j] / 20)
        reach = np.exp(-foe / 750)
        position = stack(np.exp(-dist / 650), reach, vis)
        orient = stack(facing, incoming, facing * reach, facing * vis)
        return position, orient, dist

    pre = o["prior"][-1]
    base = stack(v // 5, z["clock"][:, None] / 90, before[h, j, 7] / 5000, before[h, k, 7] / 5000)
    start = combine(base, resources(before), pre)
    old, look, near = spatial(before, f[-1][1])
    frozen = combine(start, old, look)
    bank = dict(frozen=frozen)
    if cut < 0:
        bank["distance"] = combine(start, old[:, :, :2])
        bank["ray"] = combine(start, old)
        for t in (-32, -16, -8):
            u, ray, _ = f[t]
            pos, aim, _ = spatial(u, ray)
            bank[f"lag{-t}"] = combine(start, pos, aim)
            if t == -16:
                swap = before.copy()
                swap[:, :, 3:5] = u[:, :, 3:5]
                bank["prior_aim"] = combine(start, old, spatial(before, f[-1][1], swap)[1])
                bank["prior_position"] = combine(start, pos, look)
    else:
        pos, orient, near = spatial(x, open_ray)
        code = o["prior"][cut]
        action = combine(resources(x), code)
        bank.update(
            motion=combine(start, pos, orient),
            action=combine(frozen, action),
            full=combine(start, pos, orient, action),
            position=combine(start, pos, look, action),
            aim=combine(start, old, orient, action),
        )
        # Hold the updated positions, shares and visibility fixed. Only
        # change helper turn since the opening by a living peer's turn.
        wrong = x.copy()
        wrong[h, j, 3:5] = before[h, j, 3:5] + x[h, rot, 3:5] - before[h, rot, 3:5]
        wrong[h, j, 4] = np.clip(wrong[h, j, 4], -89, 89)
        bank["wrong_turn"] = combine(start, pos, spatial(x, open_ray, wrong)[1], action)
        swapped = before.copy()
        swapped[:, :, 3:5] = x[:, :, 3:5]
        bank["turn_only"] = combine(start, old, spatial(before, f[-1][1], swapped)[1], action)
        prior = x.copy()
        prior[:, :, 3:5] = before[:, :, 3:5]
        bank["translation_only"] = combine(start, pos, spatial(x, open_ray, prior)[1], action)
        helper_hold = x.copy()
        helper_hold[h, j, 3:5] = before[h, j, 3:5]
        killer_hold = x.copy()
        killer_hold[h, k, 3:5] = before[h, k, 3:5]
        bank["hold_helper"] = combine(start, pos, spatial(x, open_ray, helper_hold)[1], action)
        bank["hold_killer"] = combine(start, pos, spatial(x, open_ray, killer_hold)[1], action)
        # Is the bearing tied specifically to where the killer moved?
        # Only helper aim is retargeted. Keep current incoming aim, ray
        # and distance controls. Old locations are spectator references.
        for name, location in [("attack_origin", k), ("victim_origin", v)]:
            alt = x.copy()
            alt[h, k, :3] = before[h, location, :3]
            alt[h, k, 11] = before[h, location, 11]
            facing = np.exp(-degrees(alt)[h, j, k] / 20)
            align = stack(facing, orient[:, :, 1], facing * pos[:, :, 1], facing * pos[:, :, 2])
            bank[name] = combine(start, pos, align, action)
        bank["no_aim"] = combine(start, pos, orient[:, :, 1:2], action)
        bank["no_resource_update"] = combine(start, pos, orient, code)
        bank["no_cue_update"] = combine(start, pos, orient, resources(x))
        # Preserve the number of active helpers, shifting only the current
        # cue assignment among surviving candidates.
        peer_index = abc[col, helper_live[:, abc].argmax(2)]
        bank["swap_cues"] = combine(start, pos, orient, resources(x), code[h, peer_index])
    # Test whether trajectory adds information beyond the same exact
    # endpoint. Transfer a candidate's last quarter-second displacement and
    # turn to another candidate, or negate it. Keep killer and victim fixed.
    past = f[{-1: -16, 16: -1, 32: 16}[cut]][0]
    delta = x[h, j, :5] - past[h, j, :5]
    delta[past[h, j, 5] <= 0] = 0
    delta[:, :, 3] = (delta[:, :, 3] + 180) % 360 - 180
    at = x[h, j, :3]
    delta[:, :, :3] *= np.minimum(1, 70 / np.linalg.norm(delta[:, :, :3], axis=2).clip(1))[:, :, None]
    delta[:, :, 3:] = np.clip(delta[:, :, 3:], -45, 45)
    peer_index = abc[col, helper_live[:, abc].argmax(2)]
    for name, move in [("trajectory", delta), ("backward", -delta), ("transfer", delta[h, peer_index])]:
        trial = x.copy()
        trial[h, j, :5] += move
        trial[h, j, 4] = np.clip(trial[h, j, 4], -89, 89)
        # Endpoint contacts are hypothetical. Do not manufacture future rays.
        turn = x.copy()
        turn[h, j, 3:5] = trial[h, j, 3:5]
        a = np.exp(-degrees(turn)[h, j, k] / 20)
        projected = np.exp(-degrees(trial)[h, j, k] / 20)

        def advance(anchor, at=at, move=move):
            return (np.linalg.norm(anchor - at, axis=2) - np.linalg.norm(anchor - at - move[:, :, :3], axis=2)) / 70

        supplement = stack(a, projected, advance(x[h, k, :3]), advance(before[h, v, :3]))
        bank[name] = combine(bank["frozen" if cut < 0 else "full"], supplement)
    quiet = ~pre[:, :, :3].any((1, 2))
    quiet_now = quiet if cut < 0 else ~o["prior"][cut][:, :, :3].any((1, 2))
    clean = (o["lost"] > cut).all(1)
    # Does a pose refresh help in the absence of any gun exchange by
    # the four helpers or changes in HP on the five relevant slots?
    same = clean & quiet_now & (x[h, j, 5] == before[h, j, 5]).all(1) & (x[h, k, 5] == before[h, k, 5]).all(1)
    # Existing engagement flags are strictly through the landmark.
    fighting = o["prior"][cut][:, :, :3].any((1, 2))
    # Endpoint rays only. Intervening peeks can be missed.
    blocked = np.ones(n, bool)
    for clock in [-1, 16, 32]:
        if clock <= cut:
            blocked &= f[clock][2] & ~f[clock][1][h, j, k].any(1)
    return (
        keep,
        ok,
        {key: value[keep] for key, value in bank.items()},
        dict(
            near=near[keep],
            blocked=(blocked & same)[keep],
            same=same[keep],
            fighting=fighting[keep],
            quiet=quiet[keep] & quiet_now[keep],
            inactive=quiet_now[keep],
            all_live=clean[keep],
        ),
    )


def evaluate(d, n, z, o, f, cut):
    keep, alive, forms, limits = design(z, o, f, cut)
    r = z["r"][keep]
    lag = o["wait"][keep]
    shot = o["fire"][keep]
    helper = lag <= 128
    target = np.c_[helper, ~helper.any(1)]
    group = np.where(alive)[0]
    labels = helper[alive][:, None]
    assert target.sum(1).min() == target.sum(1).max() == 1
    comparisons = (
        [("frozen", k) for k in ("lag32", "lag16", "lag8", "distance", "ray", "prior_aim", "prior_position")]
        if cut < 0
        else [
            ("action", "frozen"),
            ("motion", "frozen"),
            ("full", "frozen"),
            ("full", "action"),
            ("full", "motion"),
            ("full", "hold_helper"),
            ("full", "hold_killer"),
            ("full", "attack_origin"),
            ("full", "victim_origin"),
            ("full", "no_aim"),
            ("full", "no_resource_update"),
            ("full", "no_cue_update"),
            ("full", "swap_cues"),
            ("full", "translation_only"),
            ("full", "turn_only"),
            ("full", "wrong_turn"),
            ("full", "position"),
            ("full", "aim"),
        ]
    )
    comparisons.extend(
        [("trajectory", "frozen" if cut < 0 else "full"), ("trajectory", "backward"), ("trajectory", "transfer")]
    )
    rows = []
    for split in ["teams", "maps", "extra"]:
        held = (r >= n) if split == "extra" else (r < n)
        forecast = {k: np.zeros((len(r), 5)) for k in forms}
        seen = np.zeros(len(r), bool)
        for tr, te in sets(d, n, r, split):
            assert not seen[te].any()
            seen[te] = True
            for key, design_matrix in forms.items():
                prob = fit(design_matrix[alive], labels, group, tr, te)
                p = forecast[key]
                p[:, :4][te[:, None] & alive] = prob[:, 0]
                p[te, 4] = 1 - p[te, :4].sum(1)
        np.testing.assert_array_equal(held, seen)
        for p in forecast.values():
            assert np.isfinite(p[held]).all() and (p[held] >= 0).all()
            assert not p[:, :4][~alive].any()
        groups = dict(all=held, quiet=limits["quiet"])
        if cut > 0:
            groups.update(
                no_action=limits["inactive"],
                four_helpers=limits["all_live"],
                engaged=limits["fighting"],
                unchanged=limits["same"],
                blocked_unchanged=limits["blocked"],
            )
        for scope, mask in groups.items():
            q = held & mask
            compare = setup(d, r[q])
            y = target[q]
            order = np.arange(len(y))
            actual = helper[q].any(1)
            nearest = np.where(alive[q], limits["near"][q], np.inf).argmin(1)
            for model, ref in comparisons:
                if (
                    scope != "all"
                    and not (scope == "blocked_unchanged" and ref in ("attack_origin", "victim_origin", "no_aim"))
                    and (model, ref)
                    not in [
                        ("frozen", "lag16"),
                        ("full", "frozen"),
                        ("full", "action"),
                        ("full", "wrong_turn"),
                        ("full", "hold_helper"),
                    ]
                ):
                    continue
                p, b = forecast[model][q], forecast[ref][q]

                def loss(a, y=y):
                    return ((a - y) ** 2).sum(1)

                def binary(a, y=y):
                    return (a[:, 4] - y[:, 4]) ** 2

                # Fix the probability of any trade to isolate role assignment.
                role = p[:, :4] / p[:, :4].sum(1, keepdims=True)
                fixed = np.c_[role * (1 - b[:, 4:5]), b[:, 4]]
                top = p[:, :4].argmax(1)
                correct = y[order, top]
                confident = p[order, top] >= 0.20
                first = shot[q][order, top]
                wait = lag[q][order, top]
                lead = wait - max(cut, 0)
                row = dict(
                    split=split,
                    cut=cut,
                    scope=scope,
                    model=model,
                    reference=ref,
                    n=len(y),
                    series=d.series.iloc[r[q]].nunique(),
                    trades=actual.sum(),
                    strict=o["strict"][keep][q].sum(),
                    expected=(1 - p[:, 4]).sum(),
                    nearest=y[order, nearest].sum(),
                    correct=correct.sum(),
                    ref_correct=y[order, b[:, :4].argmax(1)].sum(),
                    brier=loss(p).mean(),
                    control_brier=loss(b).mean(),
                    binary=binary(p).mean(),
                    calls=confident.sum(),
                    hits=(confident & correct).sum(),
                    named_expected=p[order, top][confident].sum(),
                    none=(confident & ~actual).sum(),
                    half=(confident & correct & (lead >= 32)).sum(),
                    second=(confident & correct & (lead >= 64)).sum(),
                    before_shot=(confident & correct & (first >= max(0, cut) + 32) & (first <= wait)).sum(),
                    **compare(loss(b) - loss(p)),
                )
                for label, values in [("role", loss(b) - loss(fixed)), ("event", binary(b) - binary(p))]:
                    row.update({label + "_" + key: val for key, val in compare(values).items() if key != "improved"})
                rows.append(row)
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "exactgrid-local.npz") as file:
        z = dict(file)
    with np.load(OUT / "popfire-local.npz") as file:
        events = file["events"]
    o = outcomes(z["r"], z["tick"], z["killer"], z["victim"], events)
    f = fields(d, z)
    # Verify trade identities independently on the post-flash subset.
    from poptrade16 import openings

    with np.load(OUT / "popgrid-local.npz") as pops:
        prior, _ = openings(dict(pops), events)
    loc = np.searchsorted(z["r"], prior["r"])
    np.testing.assert_array_equal(z["r"][loc], prior["r"])
    np.testing.assert_array_equal(o["wait"][loc].min(1), prior["wait"])
    np.testing.assert_array_equal(np.where(o["wait"][loc] <= 128, o["helpers"][loc], -1).max(1), prior["trade"])
    rows = []
    for cut in (-1, 16, 32):
        rows.extend(evaluate(d, n, z, o, f, cut))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "exacttrade.csv", index=False, float_format="%.8g")
    print(
        out.query("scope=='all' and reference in ('lag16','frozen','action')")[
            [
                "split",
                "cut",
                "model",
                "reference",
                "n",
                "trades",
                "brier",
                "gain",
                "low",
                "high",
                "correct",
                "nearest",
                "calls",
                "hits",
                "before_shot",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
