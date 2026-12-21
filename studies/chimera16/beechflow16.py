"""Beech. Measured defender support and route detours on development clocks.

At least 55 seconds after freeze end, with at least two CTs and either
side down to three or fewer, estimate the nearest living ally and enemy
of each living CT. Straight uses Euclidean 3D, navigation uses directed
paths from each candidate toward that CT via pairpaths16. Use the nearest
player separately in each metric. Cap both distances at 5,000 units.
A missing candidate is assigned 5,000. Take tanh((ally - enemy)/1200) for each metric.
Race uses the CT mean of straight minus navigation. A greater detour for
an enemy can raise T win odds. The sign is empirical. A route is neither
a prediction of motion nor a claim that anyone saw or heard the threat.

Multiply that mean by .25 and 4p(1-p) for Spruceblend Center T-win p,
then add to p within the same Yarnflow 15-second resolution bounds.
Short removes the time criterion at weight .2. Strong multiplies Race
by 1.5, Strong_even only at tied counts. Earlier uses all positions
one second ago and the current living roster. Reverse uses outgoing and
Flat uses undirected paths. Wrong_enemy and Wrong_ally replace only the
navigation distance by another living CT's corresponding value. The two
delay variants exchange only the detours. Resolved keeps the players
chosen by Euclidean distance in both calculations. Trusted excludes
clocks with a fallback on a selected path to any living CT. Uncapped
removes only the route cap. Geometry and State compare with predictions
of the route adjustment from ridge models fitted inside each development
training fold without outcomes or held predictions.

Additional diagnostics on eligible clocks use Shoal Team for the first
unique gun kill within 5s and Spruce Reply for the first and next distinct
gun damage links within 3s. Preserve total assigned mass, reweight links
by exp(+.5 times the target CT's score) for T attacks or exp(-.5 times
the attacking CT's score) for CT attacks. Team substitutes the CT mean,
Wrong a cyclic living CT. Corrections do not assume a realized pair.
Plant adds .1 times the CT mean times 4p(1-p) to Yarnflow's 15-second
plant probability. Kill_error uses observed T minus CT opener indicator
less the Shoal mix_time_team expectation. Plant_error uses observed
minus predicted plant. Positive gain elsewhere reduces Brier.

Clock scores pauses equally. Review balances series, rounds and clocks
in each scope. Breakdown uses post-prediction weighted group means only
to decompose gain into twice the residual cross product between and
within groups, less the shift penalty. No group mean enters a forecast.
Both reserves stay closed. Over 20,000 development feature, phase and
scale comparisons, including screening without Dust2, informed selection.
Series intervals keep forecasts fixed and ignore refitting and selection.
Panels overlap. These spectator diagnostics are observational."""

import numpy as np
import pandas as pd
from birchflow16 import load
from history16 import OUT
from islegrid16 import SPLITS, I, J
from larchearly16 import LINK
from order16 import weights
from spruceflow16 import data
from tarnearly16 import compare
from zephyrflow16 import calibrate


def read():
    z = data()
    z["nav"] = np.load(OUT / "pairpaths-local.npy", mmap_mode="r")[z["r"]]
    z["corner"] = load("tarnroute-rays", z["r"], "probe")[0]
    return z


def side(x):
    return x.reshape(len(x), 2, 5).sum(2)


def distances(z, offset=-1, kind=3):
    live = z["live"]
    side = np.arange(10) // 5
    active = live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    same = side[:, None] == side
    d = z["nav"][:, offset, :, :, kind]
    if kind == -1:
        d = z["nav"][:, offset, :, :, 3].transpose(0, 2, 1)
    near = np.where(active & same, d, np.inf)
    far = np.where(active & ~same, d, np.inf)
    ally = np.minimum(near.min(1), 5000)
    enemy = np.minimum(far.min(1), 5000)
    source = near.argmin(1)
    rival = far.argmin(1)
    return dict(ally=ally, enemy=enemy, source=source, rival=rival, d=d)


def response(z):
    n = z["n"]
    row = np.arange(n)[:, None]
    slot = np.arange(10)[None, :]
    live = z["live"]
    count = z["count"]
    thin = count.min(1) <= 3
    crowd = (count[:, 1] >= 2) & thin
    late = z["time"] >= 55
    phase = late & crowd

    def mean(x):
        return side(x * live) / count

    def ct(x):
        return mean(x)[:, 1]

    def balance(u, v):
        return np.tanh((u - v) / 1200)

    paths = distances(z)
    direct = distances(z, kind=0)
    a = paths["ally"]
    b = paths["enemy"]
    c = direct["ally"]
    d = direct["enemy"]
    straight = balance(c, d)
    route = balance(a, b)
    shift = straight - route
    timing = ct(shift)
    turns = z["peer"]
    fixed_a = np.minimum(np.where(c == 5000, 5000, paths["d"][row, direct["source"], slot]), 5000)
    fixed_b = np.minimum(paths["d"][row, direct["rival"], slot], 5000)
    trusted = z["nav"][:, -1, :, :, 4] > 0
    good = trusted[row, paths["source"], slot] & trusted[row, paths["rival"], slot]
    exact = (good[:, 5:] | ~live[:, 5:]).all(1)
    switched_actor = ((paths["source"] != direct["source"]) | (paths["rival"] != direct["rival"])) & live
    changed = switched_actor[:, 5:].any(1)

    def alt(offset, kind):
        u = distances(z, offset, 0)
        v = distances(z, offset, kind)
        return balance(u["ally"], u["enemy"]) - balance(v["ally"], v["enemy"])

    wrong = straight - balance(a, b[row, turns])
    flip = straight - balance(a[row, turns], b)
    shuffled = straight - balance(a, d + (b - d)[row, turns])
    switched = straight - balance(c + (a - c)[row, turns], b)
    pressure = z["access"]

    def weight(x, p):
        return side(x * p)[:, 1] / side(p)[:, 1].clip(1e-5)

    nearby = weight(shift, pressure)
    helpgap = ct(straight - balance(a, d))
    rivalgap = ct(straight - balance(c, b))
    out = dict(
        race=0.25 * phase * timing,
        short=0.2 * crowd * timing,
        earlier=0.25 * phase * ct(alt(0, 3)),
        reverse=0.25 * phase * ct(alt(-1, -1)),
        flat=0.25 * phase * ct(alt(-1, 1)),
        resolved=0.25 * phase * ct(straight - balance(fixed_a, fixed_b)),
        own=0.25 * phase * helpgap,
        rival=0.25 * phase * rivalgap,
        mix=0.25 * phase * (helpgap + rivalgap),
        straight=0.25 * phase * ct(straight),
        route=-0.25 * phase * ct(route),
        wrong_enemy=0.25 * phase * ct(wrong),
        wrong_ally=0.25 * phase * ct(flip),
        enemy_delay=0.25 * phase * ct(shuffled),
        ally_delay=0.25 * phase * ct(switched),
        other=0.25 * phase * mean(shift)[:, 0],
        short_scale=0.2 * phase * ct(np.tanh((c - d) / 600) - np.tanh((a - b) / 600)),
        long_scale=0.25 * phase * ct(np.tanh((c - d) / 1800) - np.tanh((a - b) / 1800)),
        every=0.25 * (count[:, 1] >= 2) * timing,
        pre=0.25 * (~late) * crowd * timing,
        even=0.25 * (count[:, 0] == count[:, 1]) * crowd * timing,
        all_five=0.25 * (count.min(1) == 5) * timing,
        all_late=0.25 * late * (count[:, 1] >= 2) * timing,
        taper=np.clip((z["time"] - 20) / 40, 0, 1) * 0.25 * crowd * timing,
        nearby=0.25 * phase * nearby,
        blend=0.25 * phase * (0.5 * timing + 0.5 * nearby),
        peer=0.25 * phase * weight(shift[row, turns], pressure),
        weak=0.125 * phase * timing,
        strong=0.375 * phase * timing,
        cap=(0.25 * phase * timing).clip(-0.1, 0.1),
    )
    exposed = z["sight"][:, 25:].reshape(n, 5, 5).any(2)
    covered = z["sight"][:, :25].reshape(n, 5, 5).any(1)
    observed = np.concatenate([np.zeros_like(exposed), exposed | covered], 1)
    moving = np.linalg.norm(z["motion"], axis=-1) > 160
    hidden = ~observed
    sight = z["sight"].any(1)
    delayed = z["corner"][:, 25:, 0].reshape(n, 5, 5).max(2)
    solo = count[:, 0] == 1
    durable = (~solo) & phase
    corners = np.c_[np.zeros_like(delayed), delayed]

    def alt_strength(cutoff):
        return 0.25 * crowd * (z["time"] >= cutoff) * timing

    out.update(
        hidden=0.25 * phase * ct(shift * hidden),
        moving=0.25 * phase * ct(shift * moving),
        still=0.25 * phase * ct(shift * ~moving),
        visible=0.25 * phase * ct(shift * observed),
        quiet=0.25 * phase * ~sight * timing,
        corner=0.25 * phase * ct(shift * (1 - corners)),
        fifty=alt_strength(50),
        sixty=alt_strength(60),
        forty=alt_strength(40),
        thirty=alt_strength(30),
        seventy=alt_strength(70),
        duration=0.25 * durable * timing,
        strong_even=0.25 * phase * timing * np.where(count[:, 0] == count[:, 1], 1.5, 1.0),
        adaptive=0.25 * phase * timing * np.where(count[:, 0] == count[:, 1], 2.0, 1.0),
        negative=0.25 * phase * timing.clip(max=0),
        positive=0.25 * phase * timing.clip(0),
        deep=0.25 * phase * timing * (1 + 0.5 * (timing < 0)),
        narrow=0.25 * phase * timing * np.where(abs(count[:, 0] - count[:, 1]) <= 1, 1.5, 0.5),
    )
    out.update(
        trusted=0.25 * phase * timing * exact,
        unchanged=0.25 * phase * timing * ~changed,
        changed=0.25 * phase * timing * changed,
        uncapped=0.25
        * phase
        * ct(straight - balance(paths["d"][row, paths["source"], slot], paths["d"][row, paths["rival"], slot])),
    )
    z.update(timing=timing, phase=phase, route_shift=shift)
    f = z["h"]["map"]
    masks = dict(
        apply=phase,
        non_dust=~f.eq("dust2").to_numpy(),
        omit_two=~f.isin(["dust2", "inferno"]).to_numpy(),
        thin=crowd,
        early=(~late) & crowd,
        even=phase & (count[:, 0] == count[:, 1]),
        T_fewer=phase & (count[:, 0] < count[:, 1]),
        CT_fewer=phase & (count[:, 0] > count[:, 1]),
        positive=phase & (timing > 0.1),
        negative=phase & (timing < -0.1),
        before75=phase & (z["time"] <= 75),
        after75=phase & (z["time"] > 75),
    )
    masks.update(
        new_nearest=changed & phase,
        old_nearest=~changed & phase,
        usable=phase & exact,
        missing=phase & ~exact,
        omit_floors=~f.isin(["vertigo", "nuke"]).to_numpy(),
        normal=~f.isin(["vertigo", "nuke", "dust2"]).to_numpy(),
        no_sight=phase & ~sight,
        sight=phase & sight,
        single=phase & solo,
    )
    for name in f.unique():
        m = f.eq(name).to_numpy()
        masks["on_" + name] = m
        masks["omit_" + name] = ~m
    return out, masks


def endpoints(z, s, ix, rows):
    n = len(ix)
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    active = z["phase"][ix]
    player = z["route_shift"][ix, 5:]
    average = z["timing"][ix]
    shifted = np.take_along_axis(player, z["peer"][ix, 5:] - 5, axis=1)
    first, second, individual = load(f"sprucenet-{s}-reply", r, "first", "next_pair", "edges")
    roll = first[:, :100].reshape(n, 2, 50).sum(1)
    kills = load(f"shoalnet-{s}-team", r, "p260")[0].reshape(n, -1, 50).sum(1)
    first_kill = load(f"shoalscore-{s}", r, "mix_time_team")[0][:, 1:].reshape(n, 2, 2, 7).sum((1, 3))
    edge = load("islegrid", z["r"], "pos")[0][ix]
    remote = load("sprucegrid", z["r"], "second")[0][ix]
    history = individual[..., :10].reshape(n, 10, 2, 2, 5).sum((3, 4))

    def weight(v):
        return (v * player).sum(1) / v.sum(1).clip(1e-5)

    victim = weight(history[:, 5:, 1])
    shooter = weight(history[:, 5:, 0])
    risk = weight(roll[:, :25].reshape(n, 5, 5).sum(1))
    agent = np.where(I < 5, J, I) - 5
    tilt = np.where(I < 5, 1, -1)
    out = dict(
        victim=0.25 * active * victim,
        shooter=0.25 * active * shooter,
        volatile=0.25 * active * risk,
        danger=0.125 * active * (risk + average),
    )
    residual = np.zeros(n)
    for task, p, k in [("kill", kills, edge[:, 0]), ("hit", roll, edge[:, 1]), ("again", second, remote)]:
        y = np.eye(51)[k, :50]
        mass = p.sum(1)
        bank = {}
        for name, u in dict(
            base=np.zeros((n, 1)), actor=player, wrong=shifted, team=average[:, None], strong=player * 2, contra=-player
        ).items():
            value = u[:, agent] if u.shape[1] > 1 else u
            alt = p * np.exp(0.5 * value * active[:, None] * tilt)
            alt = alt * (mass / alt.sum(1).clip(1e-12))[:, None]
            np.testing.assert_allclose(alt.sum(1), mass, atol=2e-7)
            diff = alt - y
            bank[name] = dict(link=(diff**2).sum(1), T=diff[:, :25].sum(1) ** 2, CT=diff[:, 25:].sum(1) ** 2)
            if name == "actor":
                residual += (alt - p) @ tilt
        for policy in ("clock", "review"):
            compare(
                rows,
                s,
                policy,
                task,
                h,
                bank,
                [("base", k) for k in bank if k != "base"] + [("team", "actor"), ("wrong", "actor")],
                active,
            )
    out["duel"] = 0.15 * residual
    out["joint"] = 0.25 * active * average + 0.15 * residual
    plant = np.isin(load("passagegrid", z["r"], "y15")[0][ix], [1, 2])
    one = (edge[:, 0] < 25).astype(float) - ((edge[:, 0] >= 25) & (edge[:, 0] < 50)).astype(float)
    err = one - (first_kill[:, 0] - first_kill[:, 1])
    for policy in ("clock", "review"):
        p = load(f"spruceblend-{s}-{policy}", r, "center")[0]
        mass = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        plant_p = mass[:, 1]
        trial = (plant_p + 4 * plant_p * (1 - plant_p) * 0.1 * average).clip(0, 1)
        compare(
            rows,
            s,
            policy,
            "plant",
            h,
            {"base": dict(event=(plant_p - plant) ** 2), "team": dict(event=(trial - plant) ** 2)},
            [("base", "team")],
            active,
        )
        new = (p + 4 * p * (1 - p) * 0.25 * average * active).clip(mass[:, 3], 1 - mass[:, 2])
        if s == "strict":
            for name, v in dict(
                negative=average < -0.35,
                negative_soft=(average >= -0.35) & (average < -0.1),
                middle=abs(average) <= 0.1,
                positive_soft=(average > 0.1) & (average <= 0.35),
                positive=average > 0.35,
            ).items():
                sel = v & active
                sub = h.loc[sel]
                w = weights(sub) if policy == "review" else np.full(len(sub), 1 / len(sub))
                rows.append(
                    dict(
                        split=s,
                        policy=policy,
                        scope="response_" + name,
                        ref="center",
                        model="race",
                        task="bin",
                        n=len(sub),
                        series_n=sub.series.nunique(),
                        rate=w @ sub.win.to_numpy(),
                        ref_mean=w @ p[sel],
                        mean=w @ new[sel],
                        kill_error=w @ err[sel],
                        plant_error=w @ (plant - plant_p)[sel],
                    )
                )
    return out


def proxies(z, s, ix):
    """Estimate the adjustment itself in the training portion only, without win labels."""
    counts = z["count"]
    age = z["time"] / 100
    state = (counts[:, 0] - 1) * 5 + counts[:, 1] - 1
    live = z["live"]

    def summary(v):
        return np.c_[
            side(v * live) / counts,
            np.where(live, v, 10).reshape(-1, 2, 5).min(2),
            np.where(live, v, -10).reshape(-1, 2, 5).max(2),
        ]

    pos = distances(z, kind=0)
    dist = pos["enemy"] / 1200
    friend = pos["ally"] / 1200
    side_difference = counts[:, 0] - counts[:, 1]
    speed = np.linalg.norm(z["motion"], axis=-1) / 250
    health = side(z["hp"])
    gears = side(z["gear"])
    swing = side(z["access"])
    style = np.c_[np.eye(25)[state], age, age**2, side_difference * age, health, gears, swing]
    base = np.c_[
        style, summary(dist), summary(friend), summary(np.tanh(friend - dist)), summary(speed), summary(z["access"])
    ]
    base = np.c_[np.ones(len(base)), base]
    training, testing = z["flags"][s]
    pred = np.zeros((len(state), 2))
    active = z["phase"]
    race = z["timing"]
    for a, b in zip(training, testing, strict=True):
        assert not (a & b).any()
        a = a & active
        b = b & active
        assert a.sum() > 100
        for k, l in enumerate([style.shape[1] + 1, base.shape[1]]):
            x = base[a, :l]
            gram = x.T @ x + np.eye(l) * 3
            pred[b, k] = base[b, :l] @ np.linalg.solve(gram, x.T @ race[a])
    result = {}
    for name, v in zip(["state", "geometry"], pred.T, strict=True):
        result[name] = 0.25 * active[ix] * v[ix]
        result[name + "_residual"] = 0.25 * active[ix] * (race[ix] - v[ix])
        result[name + "_half"] = 0.25 * active[ix] * (race[ix] - 0.5 * v[ix])
    return result


def report(z, s, ix, shift, masks, rows, extra):
    r = z["r"][ix]
    h = z["h"].iloc[ix].reset_index(drop=True)
    y = h.win.to_numpy()
    for policy in ("clock", "review"):
        (p,) = load(f"spruceblend-{s}-{policy}", r, "center")
        mass = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        deltas = {k: q[ix] for k, q in shift.items()}
        deltas.update(extra)
        preds = {k: (p + 4 * p * (1 - p) * v).clip(mass[:, 3], 1 - mass[:, 2]) for k, v in deltas.items()}
        tests = [("center", k) for k in preds]
        tests.extend(
            [
                (k, "race")
                for k in (
                    "earlier",
                    "reverse",
                    "flat",
                    "wrong_enemy",
                    "wrong_ally",
                    "enemy_delay",
                    "ally_delay",
                    "other",
                    "rival",
                    "own",
                    "geometry",
                    "state",
                    "geometry_residual",
                    "forty",
                    "sixty",
                )
            ]
        )
        preds["center"] = p
        np.savez(OUT / f"beechflow-{s}-{policy}-local.npz", r=r, **preds)
        bank = {k: dict(win=(v - y) ** 2) for k, v in preds.items()}
        w = weights(h) if policy == "review" else np.full(len(y), 1 / len(y))
        stats = {k: calibrate(y, v, w) for k, v in preds.items()}
        first = len(rows)
        compare(rows, s, policy, "all", h, bank, tests, r >= 0)
        for row in rows[first:]:
            row.update(stats[row["model"]])
            row.update({"ref_" + k: v for k, v in stats[row["ref"]].items()})
        # Do not fit a calibration on held observations. Use weighted
        # covariance decomposition strictly after all probabilities are frozen.
        for fields in [["map"], ["map", "seconds", "t", "ct"], ["map", "seconds", "t", "ct", "bin"]]:
            group = (
                h.assign(t=z["count"][ix, 0], ct=z["count"][ix, 1], bin=np.minimum(9, (p * 10).astype(int)))
                .groupby(fields)
                .ngroup()
                .to_numpy()
            )
            for k in ("race", "strong", "short"):
                delta = preds[k] - p
                center = np.bincount(group, w * delta) / np.bincount(group, w)
                raw = 2 * w @ ((y - p) * center[group])
                inside = 2 * w @ ((y - p) * (delta - center[group]))
                cost = w @ (delta**2)
                gain = w @ ((y - p) ** 2 - (y - preds[k]) ** 2)
                np.testing.assert_allclose(gain, raw + inside - cost, atol=1e-9)
                rows.append(
                    dict(
                        split=s,
                        policy=policy,
                        scope="within_" + "_".join(fields),
                        task="breakdown",
                        n=len(h),
                        model=k,
                        ref="center",
                        gain=gain,
                        cross_group=raw,
                        cross_inside=inside,
                        penalty=cost,
                    )
                )
        if s == "strict":
            for name, sel in masks.items():
                sub = sel[ix]
                if h.series[sub].nunique() < 2:
                    continue
                start = len(rows)
                compare(
                    rows,
                    s,
                    policy,
                    name,
                    h,
                    bank,
                    [("center", "race"), ("center", "strong_even"), ("center", "adaptive")],
                    sub,
                )
                for row in rows[start:]:
                    row["rounds"] = len(h.loc[sub, ["series", "demo", "round"]].drop_duplicates())
                    row["demos"] = len(h.loc[sub, ["series", "demo"]].drop_duplicates())


def analyze():
    z = read()
    rows = []
    adjust, masks = response(z)
    for s in SPLITS:
        ix = np.flatnonzero(z["flags"][s][1].any(0))
        price = endpoints(z, s, ix, rows)
        price.update(proxies(z, s, ix))
        report(z, s, ix, adjust, masks, rows, price)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "beechflow.csv", index=False, float_format="%.10f")
    print(
        f.query("scope=='all' and ref=='center' and model=='race'")[
            ["split", "policy", "base", "score", "gain", "series_low", "series_high", "series_up", "ref_ece10", "ece10"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    analyze()
