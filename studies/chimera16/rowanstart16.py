"""Development only. Online familiarity and reassignment at preplant clocks.

At each live slot predict site access and death five seconds ahead.
Access is alive inside the fixed focus radius (650 route units) with
play still preplant, starting from the average of Wake and Cedarroute.
Death uses Wake alone. Drop four unknown continuing clocks from both
role scores. Held predictions are frozen. For each player accumulate
earlier-round observed minus predicted outcomes in this demo on this
side, weighted by 1/(1+(3D distance/450)^2)^2. Add this divided by
1.5 plus weighted Bernoulli variance to current log odds. Site identity
is geographic. Geopeer uses the next roster slot's former observations
at the subject's current location, geoteam all five, rotated another
living player's correction at that player's own location. Other omits
self. Global ignores distance. Nearby and timing controls are descriptive.

Step uses the last step-tagged player_sound per opposing survivor per
half-second over one second and reported radius at the preceding 8 Hz
listener pose. Gun uses firearm discharge within 2000 by current position
in the same second. Step scope excludes gun, missing step data can count
as quiet. Alert restricts to messages 32-63 ticks old. Turn and approach
require at least 10 degrees toward or over 40 units along the fixed
pre-event horizontal bearing through four pose intervals, all by cutoff.
Before and preclose use earlier movement, rotated and peerclose reassign
movements, retaining the bearing. These scopes can overlap and do not
identify perception, reaction or intent.

Map_weak adjusts Aspen Travel only from earlier rounds of this demo.
Sum Wake death risk minus realized death for living slots worth <3000
equipment units in earlier preplant clocks. Sign T positive, CT negative
even across halftime. Add 0.1 times the sum divided by 20 plus pooled
Bernoulli variance, clipped to feasible resolution bounds. Same keeps
only rounds with unchanged team sides, cross follows clubs through swaps.
Econ_team thresholds average living team equipment. Econ_wrong uses a
cyclic living teammate's equipment. Swap and other rotate risk and outcome
respectively within live teammates. Econ_skip excludes the latest round.
Past labels update memory only after the round, never fit parameters.
Clock weights equally, review balances series, round and clock. Positive
gain is lower Brier. Fixed-forecast series bootstrap intervals ignore
refitting and search over 400+ online contrasts. Overlapping development
panels only. No independent confirmation, player-facing or causal claim.
"""

import numpy as np
import pandas as pd
from birchflow16 import load
from cedarflow16 import read
from cedarstart16 import stats
from history16 import OUT, development
from larchearly16 import LINK
from order16 import weights
from reefgrid16 import read as roster
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from tarnearly16 import compare
from triggercue16 import emission
from zephyrflow16 import calibrate


def cues(z):
    r = z["r"]
    live = z["live"]
    recent = np.load(OUT / "fireclock-local.npz")["counts"][r, -2:].sum(1) > 0
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")
    _, age = emission(development()[0], r)
    tuned = {
        k: np.zeros_like(live)
        for k in (
            "alert",
            "turn",
            "before",
            "rotated",
            "approach",
            "stepturn",
            "gunturn",
            "preclose",
            "peerclose",
            "stepclose",
            "gunclose",
        )
    }
    step = np.zeros_like(live)
    gun = np.zeros_like(live)
    with np.load(OUT / "demosound-local.npz") as f:
        events = f["events"][r, -2:, :, 1]
        available = f["available"][r]
    for side in (0, 5):
        friends = np.arange(side, side + 5)
        for j in np.arange(5 - side, 10 - side):
            gap = np.linalg.norm(z["x"][:, friends, :3] - z["x"][:, j, None, :3], axis=-1)
            gun[:, friends] |= (gap < 2000) & (recent[:, j] & live[:, j])[:, None]
            for k in range(2):
                a = np.flatnonzero((events[:, k, j, 0] > 0) & available & live[:, j])
                msg = events[a, k, j]
                idx = 15 - msg[:, 1].astype(int) // 8 - (1 - k) * 4
                assert idx.min() >= 0
                xyz = pose[r[a, None], idx[:, None], friends, :3]
                step[np.ix_(a, friends)] |= np.linalg.norm(xyz - msg[:, None, 3:6], axis=-1) <= msg[:, 2, None]
                if k == 0:
                    mask = np.zeros((len(r), 5), bool)
                    mask[a] = np.linalg.norm(xyz - msg[:, None, 3:6], axis=-1) <= msg[:, 2, None]
                    delay = 32 + events[:, 0, j, 1].astype(int)
                    tag = "stepturn"
                else:
                    mask = (gap < 2000) & ((age[:, j] < 64) & live[:, j])[:, None]
                    delay = age[:, j]
                    tag = "gunturn"
                u, i = np.where(mask & live[:, friends] & live[:, j, None])
                i = friends[i]
                b = 15 - delay[u] // 8
                assert ((b >= 8) & (b <= 11)).all()
                anchor = pose[r[u], b, i, :2]
                v = pose[r[u], b, j, :2] - anchor
                az = np.rad2deg(np.arctan2(v[:, 1], v[:, 0]))
                tuned["alert"][u, i] = True
                for name, l, m in (("turn", b, i), ("before", b - 4, i), ("rotated", b, z["peer"][u, i])):
                    diff = np.abs((pose[r[u], l, m, 3] - az + 180) % 360 - 180) - np.abs(
                        (pose[r[u], l + 4, m, 3] - az + 180) % 360 - 180
                    )
                    tuned[name][u[diff >= 10], i[diff >= 10]] = True
                    if name == "turn":
                        tuned[tag][u[diff >= 10], i[diff >= 10]] = True
                close = ((pose[r[u], b + 4, i, :2] - anchor) * v).sum(1) > 40 * np.maximum(np.linalg.norm(v, axis=1), 1)
                tuned["approach"][u[close], i[close]] = True
                tuned[tag.replace("turn", "close")][u[close], i[close]] = True
                for key, l, m in (("preclose", b - 4, i), ("peerclose", b, z["peer"][u, i])):
                    drive = ((pose[r[u], l + 4, m, :2] - pose[r[u], l, m, :2]) * v).sum(1) > 40 * np.maximum(
                        np.linalg.norm(v, axis=1), 1
                    )
                    tuned[key][u[drive], i[drive]] = True
    z["tuned"] = tuned
    return step & live, gun & live


def source(z, s):
    test = z["flags"][s][1]
    assert not np.any(test & z["flags"][s][0]) and test.sum(0).max() == 1
    keep = test.any(0)
    r = z["r"][keep]
    f = z["frame"].iloc[keep].reset_index(drop=True)
    live = z["live"][keep]
    site = z["focus"][keep]
    k = np.arange(len(r))
    q = load(f"wakesite-{s}-readout", r, "fate")[0].astype(float)
    graph = load(f"cedarroute-{s}", r, "graph")[0]
    truth = z["near"][keep]
    y = np.stack([truth[k, site], truth[k, 1 - site], z["dead"][keep]], axis=2)
    p = np.stack([0.5 * (q[:, :, 3] + graph), q[:, :, 4], q[:, :, 0]], axis=2)
    x = z["x"][keep]
    return dict(
        f=f,
        r=r,
        k=k,
        site=site,
        live=live,
        y=y,
        p=p,
        ids=z["ids"][keep],
        test=test[:, keep].argmax(0),
        known=z["known"][keep],
        x=x,
        peer=z["peer"][keep],
        route=z["route"][keep][k, site],
        carrier=z["carrier"][keep],
        tuned={k: v[keep] for k, v in z["tuned"].items()},
        step=z["step"][keep],
        gun=z["gun"][keep],
        geom=z["geom"][keep],
    )


def memory(z):
    f = z["f"]
    live = z["live"]
    ids = z["ids"]
    prior = z["p"]
    y = z["y"]
    x = z["x"]
    seconds = f.seconds.to_numpy()
    roundno = f["round"].to_numpy()
    seen = z["step"] * 1 + z["gun"] * 2
    # Translate visitor/alternate to map-site indices before applying history.
    order = np.c_[z["site"], 1 - z["site"], np.full(len(f), 2)]
    val = (y - prior)[z["k"][:, None], :, order].transpose(0, 2, 1)
    var = (prior * (1 - prior))[z["k"][:, None], :, order].transpose(0, 2, 1)
    active = live & z["known"][:, None]
    old = np.concatenate([val, var, live[:, :, None]], axis=2) * active[:, :, None]
    tags = [
        "global",
        "local",
        "pace",
        "cue",
        "fixed",
        "similar",
        "past",
        "close",
        "wide",
        "geoteam",
        "geopeer",
        "facing",
        "recent",
        "timer",
        "clock",
        "threat",
        "phase",
    ]
    accum = {k: np.zeros(old.shape) for k in tags}
    for ix in f.groupby(["series", "demo"]).indices.values():
        assert len(np.unique(z["test"][ix])) == 1
        for team in (0, 1):
            a = ix[ids[ix, 0] // 5 == team]
            if not len(a):
                continue
            assert (ids[a] == ids[a[0]]).all()
            age = roundno[a, None] - roundno[a]
            valid = age > 0
            # Weights never use activity, survivors or scores later than the current clock.
            agekernel = 1 / (1 + ((seconds[a, None] - seconds[a]) / 14.0) ** 2)
            accum["global"][a] = (valid @ old[a].reshape(len(a), -1)).reshape(len(a), 10, -1)
            for j in range(10):
                loc = x[a, j, :3]
                dist = cdist(loc, loc, "sqeuclidean")
                geo = valid / (1 + dist / 450**2) ** 2
                sound = seen[a, j]
                same = sound[:, None] == sound
                yaw = np.deg2rad(x[a, j, 3])
                face = 0.5 + 0.5 * np.cos(yaw[:, None] - yaw)
                threat = z["geom"][a, j]
                timing = seconds[a]
                earlier = valid & (timing[:, None] == timing)
                same_phase = (timing[:, None] <= 20) == (timing <= 20)
                z0 = x[a, 5 * (j // 5) : 5 * (j // 5) + 5, :3].reshape(-1, 3)
                other = cdist(loc, z0, "sqeuclidean").reshape(len(a), len(a), 5)
                new = valid[:, :, None] / (1 + other / 450**2) ** 2
                ids_other = 5 * (j // 5) + np.arange(5)
                accum["geoteam"][a, j] = new.reshape(len(a), -1) @ old[a][:, ids_other].reshape(-1, 7)
                k = 5 * (j // 5) + (j + 1) % 5
                accum["geopeer"][a, j] = new[:, :, k % 5] @ old[a, k]
                gear = x[a, j, 7]
                loadout = 1 / (1 + ((gear[:, None] - gear) / 1800.0) ** 2)
                for tag, weight in [
                    ("local", geo),
                    ("facing", geo * face),
                    ("recent", geo / np.maximum(1, age / 3)),
                    ("timer", geo * earlier),
                    ("clock", earlier),
                    ("threat", geo / (1 + 10 * abs(threat[:, None] - threat))),
                    ("phase", geo * same_phase),
                    ("pace", geo * agekernel),
                    ("cue", geo * same),
                    ("fixed", valid * agekernel),
                    ("similar", geo * loadout),
                    ("past", geo * (age > 1)),
                    ("close", valid / (1 + dist / 200**2) ** 2),
                    ("wide", valid / (1 + dist / 900**2) ** 2),
                ]:
                    accum[tag][a, j] = weight @ old[a, j]
    return accum, order


def strength(z, base):
    f = z["f"]
    live = z["live"]
    ids = z["ids"]
    t = np.arange(10) < 5
    risk = z["p"][:, :, 2]
    access = z["p"][:, :, 0]
    diff = (risk - z["y"][:, :, 2]) * live
    unc = risk * (1 - risk) * live
    side = np.where(t, 1, -1)
    guns = z["gun"]
    step = z["step"] & ~guns
    gear = z["x"][:, :, 7]
    clean = gear >= 3000
    vals = {}
    for name, flag in dict(
        all=live,
        armed=clean,
        weak=~clean,
        gun=guns,
        step=step,
        quiet=~(step | guns),
        focus=access > 0.2,
        risky=risk > 0.10,
        early=f.seconds.to_numpy()[:, None] <= 25,
    ).items():
        vals[name] = (diff * flag) @ side
        vals[name + "var"] = (unc * flag).sum(1)
    vals["score"] = f.win.to_numpy() - base
    vals["scorevar"] = base * (1 - base)
    vals["flat"] = f.win.to_numpy() - 0.5
    terms = np.column_stack(list(vals.values()))
    rd = f["round"].to_numpy()
    seconds = f.seconds.to_numpy()
    prev = {k: np.zeros_like(terms) for k in ("same", "cross", "other", "map", "old", "recent", "fast")}
    for a in f.groupby(["series", "demo"]).indices.values():
        age = rd[a, None] - rd[a]
        older = age > 0
        team = ids[a, 0] // 5
        is_same = team[:, None] == team
        sign = np.where(is_same, 1.0, -1.0)
        for tag, weights0 in (
            ("same", is_same),
            ("cross", sign),
            ("other", -(~is_same).astype(float)),
            ("map", 1),
            ("old", is_same * (age > 1)),
            ("recent", is_same * np.exp(-np.maximum(0, age - 1) / 4)),
            ("fast", sign * np.exp(-np.maximum(0, age - 1) / 4)),
        ):
            w = weights0 * older
            out = w @ terms[a]
            out[:, 1:-3:2] = abs(w) @ terms[a, 1:-3:2]
            index = seconds[a] == 10
            out[:, -3:] = w[:, index] @ terms[a[index], -3:]
            out[:, -2] = np.abs(w[:, index]) @ terms[a[index], -2]
            prev[tag][a] = out
    scores = {}
    for tag, data in prev.items():
        d = dict(zip(vals, data.T, strict=True))
        for signal in ("all", "armed", "weak", "quiet", "gun", "step", "focus", "risky", "early"):
            v = d[signal] / (20 + d[signal + "var"])
            scores[tag + "_" + signal] = 0.10 * v
        scores[tag + "_round"] = 0.10 * d["score"] / (5 + d["scorevar"])
        scores[tag + "_rate"] = 0.10 * d["flat"] / (5 + d["scorevar"])
        p = scores[tag + "_all"]
        scores[tag + "_half"] = p * 0.5
        scores[tag + "_large"] = p * 1.5
        scores[tag + "_high"] = p * 2
        scores[tag + "_blend"] = 0.5 * p + 0.5 * scores[tag + "_round"]
        scores[tag + "_gate"] = p * 4 * base * (1 - base)
        scores[tag + "_curved"] = expit(logit(base.clip(1e-5, 0.99999)) + 4 * p) - base
        scores[tag + "_focusonly"] = p * (team_dist(z))
    return scores


def team_dist(z):
    return 1 - (np.exp(-z["route"][:, -1] / 850) * z["live"]).max(1)


def check(z):
    f = z["f"]
    live = z["live"]
    risk = z["p"][:, :, 2]
    dead = z["y"][:, :, 2]
    t = np.arange(10) < 5
    sign = np.where(t, 1, -1)
    gear = z["x"][:, :, 7]
    peer = z["peer"]
    weak = gear < 3000
    prior = z["k"][:, None]
    sec = f.seconds.to_numpy()
    rd = f["round"].to_numpy()
    early = sec <= 25
    gun = z["gun"]
    step = z["step"]
    group = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    _, first, which = np.unique(group, return_index=True, return_inverse=True)
    birth = gear[first][which]
    avg = team(gear * live) / np.maximum(team(live), 1)
    features = dict(
        raw=weak,
        wrong=weak[prior, peer],
        low=gear < 2000,
        mid=gear < 2500,
        boost=gear < 3500,
        higher=gear < 4000,
        firstgear=birth < 3000,
        team=avg < 3000,
        early=weak & early[:, None],
        late=weak & ~early[:, None],
        t=weak & t,
        ct=weak & ~t,
        pistol=weak & np.isin(rd, [1, 13])[:, None],
        rest=weak & ~np.isin(rd, [1, 13])[:, None],
        enemy_fire=weak & gun,
        steps=weak & step & ~gun,
        quiet=weak & ~gun & ~step,
        threat=weak & (risk > 0.1),
        safe=weak & (risk <= 0.1),
    )
    features.update({k: weak & v for k, v in z["tuned"].items()})
    x = {}
    for k, w in features.items():
        w = w & live
        x[k] = np.column_stack([((risk - dead) * w) @ sign, (risk * (1 - risk) * w).sum(1)])
    # alternatives retaining opportunity, outcome, expected exposure separately
    count = weak & live
    den = x["raw"][:, 1]
    for key, a in dict(
        flat=0.05 - dead,
        fail=-dead.astype(float),
        proxy=risk - 0.05,
        chance=risk,
        opportunity=0.05 * live,
        swap=risk[prior, peer] - dead,
        other=risk - dead[prior, peer],
        death_delta=dead[prior, peer].astype(float) - dead,
    ).items():
        x[key] = np.column_stack([(a * count) @ sign, den])
    array = np.stack(list(x.values()), axis=-1)
    past = np.zeros_like(array)
    skip = np.zeros_like(array)
    for a in f.groupby(["series", "demo"]).indices.values():
        age = rd[a, None] - rd[a]
        past[a] = ((age > 0) @ array[a].reshape(len(a), -1)).reshape(array[a].shape)
        skip[a] = ((age > 1) @ array[a].reshape(len(a), -1)).reshape(array[a].shape)
    change = {k: 0.1 * past[:, 0, i] / (20 + past[:, 1, i]) for i, k in enumerate(x)}
    change["skip"] = 0.1 * skip[:, 0, 0] / (20 + skip[:, 1, 0])
    change["halve"] = 0.5 * change["raw"]
    change["double"] = 2 * change["raw"]
    change["up"] = np.where(rd > 1, 0.015, 0)
    change["down"] = -change["up"]
    change["strong"] = change["raw"] * ((~weak & live).sum(1) >= 6)
    return {"econ_" + k: v for k, v in change.items()}


def report(z, bank, policy, s, rows):
    f = z["f"]
    y = f.win.to_numpy()
    sq = {k: dict(win=(v - y) ** 2) for k, v in bank.items()}
    mask = f["map"].isin(["mirage", "ancient"]).to_numpy()
    rounds = f["round"].to_numpy()
    names = [
        "map_weak",
        "map_all",
        "map_round",
        "map_armed",
        "map_rate",
        "team_loss_mean",
        "cross_weak",
        "same_weak",
        "local_entry",
        "rotated_entry",
        "geoteam_entry",
        "pace_entry",
        "local_safety",
        "team_safety",
        "peer_loss_front",
        "global_safety",
    ]
    selected = names + [k for k in bank if k.startswith("econ_") and k != "econ_raw"]
    sel = dict(all=~(rounds < 0))
    if s == "strict":
        sel.update(
            neither=~mask,
            no_mirage=f["map"].to_numpy() != "mirage",
            no_ancient=f["map"].to_numpy() != "ancient",
            early=f.seconds.to_numpy() == 10,
            later=f.seconds.to_numpy() > 10,
            opening=rounds <= 12,
            reverse=rounds > 12,
        )
        if policy == "clock":
            for key in sorted(f["map"].unique()):
                sel[key] = f["map"].to_numpy() == key
    refs = [
        "econ_wrong",
        "map_all",
        "map_round",
        "map_armed",
        "cross_weak",
        "same_weak",
        "econ_team",
        "econ_proxy",
        "econ_flat",
    ]
    for key, use in sel.items():
        if f.series[use].nunique() < 2:
            continue
        w = weights(f[use]) if policy == "review" else np.full(use.sum(), 1 / use.sum())
        keep = selected if key == "all" else ["map_weak", "same_weak", "econ_wrong", "econ_team", "map_all"]
        tests = [("travel", k) for k in keep]
        if key == "all":
            tests.extend((k, "map_weak") for k in refs)
        results = []
        compare(results, s, policy, key, f, sq, tests, use)
        cal = {k: calibrate(y[use], bank[k][use], w) for k in set(a for t in tests for a in t)}
        for a in results:
            before = cal[a["ref"]]
            after = cal[a["model"]]
            rows.append(
                dict(
                    mode=policy,
                    scope=key,
                    split=s,
                    ref=a["ref"],
                    model=a["model"],
                    n=a["n"],
                    events=y[use].sum(),
                    predicted=after["mean"],
                    observed=after["rate"],
                    base=a["base"],
                    score=a["score"],
                    gain=a["gain"],
                    low=a["series_low"],
                    high=a["series_high"],
                    series=a["series_n"],
                    up=a["series_up"],
                    ece_ref=before["ece10"],
                    ece=after["ece10"],
                    bias=after["bias"],
                    omit_min=a["series_omit_min"],
                )
            )


def audit(z, expected):
    """Recompute raw offset in stream order, updating only after each round."""
    f = z["f"]
    rd = f["round"].to_numpy()
    sec = f.seconds.to_numpy()
    players = z["live"] & (z["x"][:, :, 7] < 3000)
    risk = z["p"][:, :, 2]
    died = z["y"][:, :, 2]
    actual = np.full(len(rd), np.nan)
    for a in f.groupby(["series", "demo"]).indices.values():
        numerator = 0.0
        denominator = 20.0
        for j in np.unique(rd[a]):
            b = a[rd[a] == j]
            assert np.diff(np.sort(sec[b])).min(initial=5) >= 5
            actual[b] = 0.1 * numerator / denominator
            # Only after all predictions for this round have been written.
            k, i = np.where(players[b])
            v = risk[b[k], i]
            numerator += np.where(i < 5, v - died[b[k], i], died[b[k], i] - v).sum()
            denominator += (v * (1 - v)).sum()
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    for threshold in (3, 9, 15, 20):
        # Alter every outcome for this and later rounds in all demos.
        rot = z["y"].copy()
        rot[rd >= threshold] = ~rot[rd >= threshold]
        test = strength(dict(z, y=rot), np.zeros(len(rd)))["map_weak"]
        np.testing.assert_array_equal(test[rd <= threshold], expected[rd <= threshold])


def changes(z, pred, accum):
    live = z["live"]
    sign = np.where(np.arange(10) < 5, 1.0, -1.0)

    def margin(v):
        return (v * live * sign).sum(1)

    out = {}
    for k in ("local", "global", "team", "pace", "rotated", "geoteam"):
        gap = pred[k] - z["p"]
        out[k + "_entry"] = 0.10 * margin(gap[:, :, 0])
        out[k + "_safety"] = -0.15 * margin(gap[:, :, 2])
    loc = np.exp(-z["route"][:, -1] / 850)
    v = accum["global"]
    err = v[:, :, 2]
    var = v[:, :, 5]
    rate = team(err) / (10 + team(var))
    out["team_loss_mean"] = -0.025 * margin(rate / np.maximum(team(live), 1))
    other = (team(err) - err) / (10 + team(var) - var)
    out["peer_loss_front"] = -0.025 * margin(other * (1 - loc))
    return out


def transform(z, accum, order):
    p = z["p"]
    r = z["k"]
    i = r[:, None]
    live = z["live"]

    def revise(arr, scale=3):
        d = arr[:, :, :3] / (scale + arr[:, :, 3:6])
        return d[i, :, order].transpose(0, 2, 1)

    def prediction(d):
        return live[:, :, None] * expit(logit(p.clip(0.001, 0.999)) + d)

    def aggregate(arr):
        return np.repeat(arr.reshape(len(r), 2, 5, -1).sum(2), 5, 1)

    out = {}
    for k, v in accum.items():
        out[k] = prediction(revise(v, 1.5))
    base = accum["global"]
    local = accum["local"]
    team = aggregate(base)
    peer = z["peer"]
    out["rotated"] = prediction(revise(local[i, peer], 1.5))
    out["global_rotated"] = prediction(revise(base[i, peer], 1.5))
    out["team"] = prediction(revise(team, 10))
    out["away"] = prediction(revise(local, 1.5)[:, :, [1, 0, 2]])
    out["mix"] = prediction(revise(base, 5) + revise(local, 1.5))
    out["blend"] = prediction(revise(team, 25) + revise(base, 7.5) + revise(local, 1.5))
    out["small"] = prediction(revise(local, 0.5))
    out["shrink"] = prediction(revise(local, 3))
    out["other"] = prediction(revise(accum["geoteam"] - local, 1.5))
    out["shared"] = prediction(revise(accum["geoteam"], 3) + revise(local, 3))
    out["own"] = prediction(revise(local, 1.5) - revise(accum["geoteam"], 4))
    out["baseline"] = p
    out["team_only"] = prediction(revise(team - base, 8))
    out["actor"] = prediction(revise(base, 3) - revise(team, 15))
    out["stale_local"] = prediction(revise(accum["past"], 0.5))
    return out


def team(v):
    n = len(v)
    return np.repeat(v.reshape(n, 2, 5).sum(2), 5, 1)


def compare_roles(z, pred, s, rows):
    live = z["live"] & z["known"][:, None]
    f = z["f"]
    usable = live & (~f["map"].isin(["ancient", "mirage"]).to_numpy()[:, None])
    side = np.arange(10) < 5
    main = dict(
        all=live,
        ct=live & ~side,
        t=live & side,
        start=live & (f.seconds.to_numpy()[:, None] == 10),
        late=live & (f.seconds.to_numpy()[:, None] > 10),
        neither=usable,
        gun=live & z["gun"],
        step=live & z["step"] & ~z["gun"],
        quiet=live & ~z["step"] & ~z["gun"],
    )
    main.update({k: live & v for k, v in z["tuned"].items()})
    for label, mask in main.items():
        if s != "strict" and label not in ("all", "t", "ct"):
            continue
        a, b = np.where(mask)
        scope = f.iloc[a]
        for t, target in [(0, "access"), (2, "death")]:
            bank = {k: v[a, b, t] for k, v in pred.items()}
            y = z["y"][a, b, t]
            chosen = (
                ["local", "mix", "rotated", "global", "team", "small", "cue", "geoteam", "geopeer", "other"]
                if label != "all"
                else [k for k in bank if k != "baseline"]
            )
            stats(scope, bank, "baseline", chosen, y, label, s, rows, target)
            if label in ("all", "t", "ct"):
                stats(scope, bank, "rotated", ["local"], y, label, s, rows, target)
                stats(scope, bank, "geopeer", ["local"], y, label, s, rows, target)
                stats(scope, bank, "geoteam", ["local"], y, label, s, rows, target)


def scores(z, pred, accum, s, rows):
    r = z["r"]
    delta = changes(z, pred, accum)
    delta.update(check(z))
    np.savez(
        OUT / f"rowanstart-{s}-factors-local.npz",
        r=r,
        access=pred["local"][:, :, 0],
        death=pred["local"][:, :, 2],
        familiar=accum["local"][:, :, 6],
        base=z["p"],
    )
    for policy in ("clock", "review"):
        base = load(f"aspenflow-{s}-{policy}", r, "travel")[0]
        prior = load(f"yarnflow-{s}-{policy}", r, "relay_none")[0] @ LINK
        delta.update(strength(z, base))
        bank = {k: (base + v).clip(prior[:, 3], 1 - prior[:, 2]) for k, v in delta.items()}
        bank["travel"] = base
        if policy == "clock":
            audit(z, delta["map_weak"])
        np.savez(
            OUT / f"rowanstart-{s}-{policy}-local.npz",
            r=r,
            offset=delta["map_weak"],
            offset_team=delta["econ_team"],
            offset_skip=delta["econ_skip"],
            **bank,
        )
        np.testing.assert_allclose(bank["map_weak"], bank["econ_raw"], atol=1e-8)
        report(z, bank, policy, s, rows)


def main():
    z = read()
    z["step"], z["gun"] = cues(z)
    z["ids"] = roster()[z["r"]]
    rows = []
    for s in z["flags"]:
        print(s, flush=True)
        sub = source(z, s)
        a, o = memory(sub)
        pred = transform(sub, a, o)
        compare_roles(sub, pred, s, rows)
        scores(sub, pred, a, s, rows)
    f = pd.DataFrame(rows)
    f.to_csv(OUT / "rowanstart.csv", index=False, float_format="%.9f")
    print(
        f[(f.split == "strict") & (f.scope == "all") & (f["mode"] == "clock")]
        .sort_values("gain", ascending=False)[["mode", "ref", "model", "base", "gain", "low", "high"]]
        .head(15)
    )


if __name__ == "__main__":
    main()
