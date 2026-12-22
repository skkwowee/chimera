"""Kalmia. Which CT will start the first defuse in the next ten seconds?

At +3,5,10,15,20,25,30 seconds from plant, retain development clocks
with 2+ CTs, 1+ Ts, ongoing, no observed living defuse flag through
the clock. No future eligibility conditions. Primary is strict held
Brier on individual Start vs the same model without anonymous pulses.
Start requires the first living defuse flag within ten seconds, unique
at the tick. A flag can be interrupted. The demo's begin events are
incomplete. Keep all failures and early ends. Known planted site assumed,
using only the nearest of two coarse public radar footprints as a report.
Assume shared CT telemetry and public alive counts. No exact C4
coordinates or hidden rival positions in features. Screen estimates use
the stored wall, nominal viewport, scope, smoke and flash masks. A
pulse is an in-range step (1100u) or gun emission (2000u) in a 125ms
bin without a friendly emission of the same type in that radius/bin.
Different reports are pooled without identifying sources. No estimate
of actual listening, audibility through walls or communications.

Cover proxies are observed gun discharges by a distinct CT while the
first flag lasts (during), or also within two preceding seconds after
the pause (support). Neither implies intent or helpfulness. Support
can extend beyond the ten-second onset horizon if the hold continues.
First-call lead uses the predicted player's actual first qualifying
event. Only rounds with qualifying starts enter retrospective rankings
and cover breakdowns. No such conditioning for scores or alerts.

Use ridge on candidate rows, and a strict separate sensitivity using
logistic pooled timing times normalized conditional role probabilities.
Strict excludes the test event, both teams and the map. Development
splits overlap. Intervals resample series for fixed held predictions.
All comparisons after the anonymous-pulse primary are exploratory.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import forecast, norm
from exactbridge16 import partners
from foxgloveview16 import matrix
from fuseclock16 import rounds
from gapradar16 import graph, sites
from history16 import OUT, development
from perception16 import frame
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression


def extract(d):
    with np.load(OUT / "fusepulse-local.npz") as z:
        t = {k: z[k] for k in ("r", "tick", "age", "x", "live", "wall", "smoke", "bomb")}
    with np.load(OUT / "fuseclock-local.npz") as z:
        loc = np.searchsorted(z["r"], t["r"])
        np.testing.assert_array_equal(t["r"], z["r"][loc])
        wait = z["wait"][loc]
        lag = wait - t["age"] * 64
        keep = ((wait == -1) | (lag > 0)) & (t["live"][:, 5:].sum(1) >= 2)
    t = {k: v[keep] for k, v in t.items()}
    n = len(t["r"])
    alive = t["live"][:, 5:]
    assert t["live"][:, :5].any(1).all()
    assert not ((t["x"][:, -1, 5:, 12] > 0) & alive).any()
    counts = np.zeros((n, 5, 2, 4), float)
    own = np.zeros((n, 5, 2, 4), float)
    name = np.full(n, -1)
    wait = np.full(n, 99999)
    duration = np.zeros(n, int)
    shield = np.zeros((n, 5), bool)
    before = np.zeros((n, 5), bool)
    contested = np.zeros(n, bool)
    fire = np.zeros((n, 5), bool)
    firetime = np.full((n, 5), 99999)
    lag_support = firetime.copy()
    lag_during = firetime.copy()
    earlyshield = np.zeros(n, bool)
    others = np.zeros(n, int)
    helps = np.zeros((n, 5), bool)
    seen = np.zeros(n, bool)
    n_tied = 0
    for key, start, _marker, z, events in rounds(d):
        ix = np.flatnonzero(t["r"] == key)
        if not len(ix):
            continue
        for missing in np.flatnonzero((z == 0).all((1, 2))):
            assert missing > 0
            z[missing] = z[missing - 1]
        users = (z[:, 5:, 0] > 0) & (z[:, 5:, 1] > 0)
        began = np.flatnonzero(users.any(1))
        onset = began[0] if len(began) else -1
        if onset >= 0:
            first_ct = np.flatnonzero(users[onset])
            n_tied += len(first_ct) > 1
        for k in ix:
            seen[k] = True
            tick = int(t["age"][k] * 64)
            assert t["tick"][k] == start + tick and not users[: tick + 1].any()
            np.testing.assert_array_equal(z[tick, :, 0], t["x"][k, -1, :, 5])
            # Anonymous proxy for in-range step and gun pulses in 125ms bins.
            w = slice(tick - 127, tick + 1)
            xyz = z[w, :, 2:5]
            emissions = events[w][:, :, [6, 4]]
            own[k] = emissions[:, 5:].reshape(4, 32, 5, 2).sum(1).transpose(1, 2, 0)
            tt, src, kind = np.where(emissions)
            dist = norm(xyz[tt, src, None] - xyz[tt, 5:])
            a, b = np.where(dist <= np.where(kind[:, None] == 0, 1100, 2000))
            bins = np.zeros((2, 5, 2, 16), bool)
            bins[src[a] // 5, b, kind[a], tt[a] // 8] = True
            counts[k] = (bins[0] & ~bins[1]).reshape(5, 2, 4, 4).sum(3)
            # Only outcomes below this point use later game state.
            next_fire = events[tick + 1 : tick + 641, 5:, 4]
            fire[k] = next_fire.any(0)
            firetime[k] = np.where(fire[k], next_fire.argmax(0) + 1, 99999)
            if onset < 0 or len(first_ct) != 1:
                continue
            slot = first_ct[0]
            assert alive[k, slot]
            name[k] = slot
            wait[k] = onset - tick
            breaks = np.flatnonzero(~users[onset:, slot])
            hold = breaks[0] if len(breaks) else len(z) - onset
            duration[k] = hold
            contested[k] = (z[onset, :5, 0] > 0).any()
            # Alternative and strict windows both exclude the holder.
            shield[k] = events[onset : onset + hold, 5:, 4].any(0)
            before[k] = events[max(tick + 1, onset - 128) : onset, 5:, 4].any(0)
            shield[k, slot] = before[k, slot] = False
            for lower, target in ((onset, lag_during), (max(tick + 1, onset - 128), lag_support)):
                act = events[lower : onset + hold, 5:, 4]
                target[k] = np.where(act.any(0), act.argmax(0) + lower - tick, 99999)
                target[k, slot] = 99999
            assert np.array_equal(lag_during[k] < 99999, shield[k])
            assert np.array_equal(lag_support[k] < 99999, shield[k] | before[k])
            others[k] = (z[onset, 5:, 0] > 0).sum() - 1
            helps[k] = events[onset : onset + min(64, hold), 5:, 4].any(0)
            helps[k, slot] = False
            earlyshield[k] = helps[k].any()
    assert seen.all()
    assert ((wait == lag[keep]) | (wait == 99999)).all()
    assert n_tied == 0
    ct, j = np.where(alive)
    t.update(
        lag_support=lag_support[ct, j],
        lag_during=lag_during[ct, j],
        others=others,
        early=earlyshield,
        firetime=firetime,
        helps=helps,
        e=ct,
        j=j,
        valid=alive,
        name=name,
        delay=wait,
        hold=duration,
        contest=contested,
        shield=shield,
        before=before,
        fire=fire,
        own=own,
        pulse=counts,
        win=d.win.to_numpy()[t["r"]] == 0,
    )
    print("clocks,rounds,players", n, len(np.unique(t["r"])), len(ct))
    return t


def truth(t):
    e, j = t["e"], t["j"]
    soon = t["delay"] <= 640
    start = (t["name"][e] == j) & soon[e]
    shield = t["shield"]
    prior = t["before"]
    aid = shield | prior
    return dict(
        quick=t["firetime"][e, j] <= 64,
        earliest=soon[e] & t["helps"][e, j],
        start=start,
        late=start & (t["delay"][e] >= 64),
        first=t["name"][e] == j,
        contested=start & t["contest"][e],
        longhold=start & (t["hold"][e] >= 64),
        clear=start & ~t["contest"][e],
        convert=start & t["win"][e],
        brief=start & (t["hold"][e] < 64),
        support=soon[e] & aid[e, j],
        during=soon[e] & shield[e, j],
        covered=start & aid[e].any(1),
        secure=start & aid[e].any(1) & t["win"][e],
        fire=t["fire"][e, j],
        won=t["win"][e],
    )


def distances(d, t):
    pos = t["x"][:, :, 5:, :3]
    n = len(pos)
    center = np.zeros((n, 3))
    lengths = np.zeros((n, 2, 5, 5))
    folder = Path.home() / ".awpy"
    info = json.loads((folder / "maps/map-data.json").read_text())
    for name, ix in d.iloc[t["r"]].groupby("map").indices.items():
        tree, adj = graph(folder / "navs" / f"de_{name}.json")
        roots = list(sites(name, tree.data, info["de_" + name]))
        footprints = [cKDTree(tree.data[s]) for s in roots]
        # Assume only a binary A/B call, even for a nearby player.
        which = np.argmin([f.query(t["bomb"][ix])[0] for f in footprints], axis=0)
        for k, ids in enumerate(roots):
            sel = ix[which == k]
            err, node = tree.query(pos[sel])
            direct = footprints[k].query(pos[sel])[0]
            route = dijkstra(adj.T, indices=ids, min_only=True)[node]
            lengths[sel, 0] = direct
            lengths[sel, 1] = np.where(np.isfinite(route) & (err < 180), np.maximum(route, direct), direct)
            center[sel] = tree.data[ids].mean(0)
    return lengths[:, 0], lengths[:, 1], center


def design(d, t):
    direct, route, center = distances(d, t)
    e, j = t["e"], t["j"]
    y = t["x"]
    x = y[:, -1]
    live = t["valid"]
    s = frame(x, x[:, :, 10] > 0)[1] & t["wall"] & ~t["smoke"] & (x[:, :, 14, None] <= 0)
    see = s[:, 5:, :5].any(2)
    ct = x[:, 5:]
    n = live.sum(1)
    rivals = t["live"][:, :5].sum(1)
    a = t["age"] / 30
    lead = n - rivals
    kit = (ct[:, :, 15] > 0) & live
    friends = live[e] & (j[:, None] != np.arange(5))
    other = np.where(friends, (np.arange(5) - j[:, None]) % 5, 6).argmin(1)
    remap = np.full(live.shape, -1)
    remap[e, j] = np.arange(len(j))
    peer = remap[e, other]
    assert (peer >= 0).all() and (other != j).all()
    t.update(kit=kit[e, j], route=route[e, -1, j], near=direct[e, -1, j])

    def both(z):
        if z.ndim == 2:
            z = z[..., None]
        return np.c_[z[e, j], ((z[e] * friends[:, :, None]).sum(1) / (n[e, None] - 1))]

    def ranges(g):
        v = g[:, -1]
        behind = np.where(friends, v[e], np.inf).min(1)
        u = v[e, j]
        return np.c_[
            both(np.stack([v / 1000, np.exp(-v / 500), v < 250, v < 800], -1)),
            (u < behind),
            (u - behind) / 1000,
            np.exp(-u / 500) * a[e],
            np.exp(-u / 500) * lead[e],
        ]

    def motion(k, l):
        start, end = y[:, k, 5:], y[:, l, 5:]
        diff = end[:, :, :3] - start[:, :, :3]
        dest = center[:, None, :] - end[:, :, :3]
        aim = np.arctan2(dest[:, :, 1], dest[:, :, 0]) - np.deg2rad(end[:, :, 3])
        gain = (direct[:, k] - direct[:, l]) / 200
        velocity = norm(diff)
        return both(
            np.stack(
                [
                    gain,
                    velocity / 250,
                    velocity < 25,
                    np.cos(aim),
                    np.cos(aim) * velocity / 250,
                    np.cos(np.deg2rad(end[:, :, 3] - start[:, :, 3])),
                    (diff * dest).sum(-1) / (norm(dest).clip(min=1) * 250),
                ],
                -1,
            )
        )

    close = norm(ct[e, :, :3] - ct[e, j, None, :3])
    clock = np.c_[
        np.ones(len(n)),
        a,
        a * a,
        n,
        rivals,
        rivals == 1,
        lead > 0,
        lead > 1,
        lead * a,
        (ct[:, :, 5] * live).sum(1) / 100,
        (ct[:, :, 7] * live).sum(1) / 5000,
    ]
    state = both(
        np.stack(
            [
                ct[:, :, 5] / 100,
                ct[:, :, 6] / 100,
                ct[:, :, 7] / 5000,
                (ct[:, :, 8] > 0) & (ct[:, :, 9] == 0),
                ct[:, :, 10],
                ct[:, :, 11],
                ct[:, :, 14] > 0,
                see,
                (y[:, 1, 5:, 5] - ct[:, :, 5]) / 100,
            ],
            -1,
        )
    )
    recent = both(np.log1p(t["own"].reshape(len(n), 5, -1)))
    moves = np.c_[motion(1, -1), motion(2, -1)]
    blocks = dict(
        clock=clock[e],
        direct=ranges(direct),
        route=ranges(route),
        near=np.c_[np.where(friends, close, np.inf).min(1) / 1000, (friends & (close < 500)).sum(1)],
        state=state,
        activity=recent,
        kit=np.c_[both(kit), t["kit"] * np.exp(-t["route"] / 500)],
        move=moves,
        mpeer=moves[peer],
        prior=motion(0, 1),
    )
    for key, clip in [("fresh", t["pulse"][:, :, :, 2:]), ("old", t["pulse"][:, :, :, :2])]:
        values = np.log1p(clip.reshape(len(n), 5, 4))
        z = both(values)
        pool = (values * live[..., None]).sum(1) / n[:, None]
        blocks[key] = z
        if key == "fresh":
            blocks.update(group=pool[e], peer=z[peer], steps=z[:, [0, 1, 4, 5]], guns=z[:, [2, 3, 6, 7]])
    base = "clock direct near route state activity kit"
    path = base + " move"
    specs = dict(
        clock="clock",
        straight="clock direct near",
        static=base,
        no_route=path.replace(" route", "") + " fresh",
        no_kit=path.replace(" kit", "") + " fresh",
        no_status=path.replace(" state", "") + " fresh",
        path=path,
        full=path + " fresh",
        old=path + " old",
        peer=path + " peer",
        group=path + " group",
        guns=path + " guns",
        steps=path + " steps",
        stale_move=base + " prior fresh",
        peer_move=base + " mpeer fresh",
    )
    return matrix(blocks, specs)


def logistic(x, y, test):
    model = LogisticRegression(C=1 / 8, max_iter=400, tol=1e-7).fit(x[:, 1:], y)
    assert model.n_iter_.max() < 400
    return model.predict_proba(test[:, 1:])[:, 1]


def stages(d, t, x, specs, y):
    """Separate any-start hazard and identity. Train ranks only on training positives.
    All held rows scored without conditioning. One unit of total mass per clock.
    """
    e = t["e"]
    g = t["r"]
    n = len(g)
    target = y["start"].astype(float)
    any_start = np.bincount(e, target) > 0
    for name in ("path", "full"):
        z = x[:, specs[name]]
        mean = np.zeros((n, z.shape[1]))
        np.add.at(mean, e, z)
        mean /= np.bincount(e)[:, None]
        # Include a single nearest-CT profile to describe progress of the front.
        front = first(e, e, -t["route"], e >= 0)
        assert np.array_equal(e[front], np.arange(n))
        pooled = np.c_[mean, z[front, 1:] - mean[:, 1:]]
        direct = np.zeros(len(e))
        joint = np.zeros(len(e))
        for tr, te in partners(d, g, 0, "both", True):
            train, test = tr[e], te[e]
            direct[test] = logistic(z[train], target[train], z[test])
            hit = logistic(pooled[tr], any_start[tr].astype(float), pooled[te])
            rank = train & any_start[e]
            cond = logistic(z[rank], target[rank], z[test])
            mass = np.bincount(e[test], cond, minlength=n)
            q = cond / mass[e[test]]
            joint[test] = q * hit[np.searchsorted(np.flatnonzero(te), e[test])]
            np.testing.assert_allclose(np.bincount(e[test], joint[test], minlength=n)[te], hit)
        yield "direct_" + name, dict(start=direct)
        yield "joint_" + name, dict(start=joint)


def evaluate(d, t, y, split, p, rows):
    e = t["e"]
    r = t["r"][e]
    tick = t["tick"][e]
    valid = e >= 0
    meta = dict(split=split)
    stat = bootstrap(d, r)
    clockstat = bootstrap(d, t["r"][t["delay"] <= 640])

    def loss(key, name):
        return (p[name][key] - y[key]) ** 2

    tasks = (
        [
            "start",
            "quick",
            "earliest",
            "support",
            "covered",
            "during",
            "convert",
            "fire",
            "won",
            "late",
            "contested",
            "longhold",
        ]
        if split == "strict"
        else ["start"]
    )
    for key in tasks:
        for name, q in p.items():
            if key not in q:
                continue
            refs = ["path"] if name != "path" else ["static"]
            if key != "start" and name not in ["path", "full", "peer", "old"]:
                continue
            if name == "full":
                refs += ["peer", "old", "group", "no_route", "no_kit", "peer_move", "stale_move"]
            if name == "joint_full":
                refs += ["joint_path", "direct_full"]
            if name == "direct_full":
                refs += ["direct_path"]
            for alt in refs:
                a, b = loss(key, name), loss(key, alt)
                rows.append(
                    dict(
                        **meta,
                        test="score",
                        label=key,
                        model=name,
                        ref=alt,
                        n=len(a),
                        hits=y[key].sum(),
                        forecast=q[key].mean(),
                        rate=y[key].mean(),
                        brier=a.mean(),
                        base=b.mean(),
                        **stat(b - a),
                    )
                )
    if split != "strict":
        return
    for label in ["quick", "fire"]:
        for sub, sel in {
            "silent": ~t["own"][e, t["j"], 1, :].any(1),
            "active": t["own"][e, t["j"], 1, :].any(1),
        }.items():
            local = bootstrap(d, r[sel])
            for ref in ["path", "peer", "group", "steps", "guns", "old"]:
                a, b = loss(label, "full")[sel], loss(label, ref)[sel]
                rows.append(
                    dict(
                        **meta,
                        test=sub,
                        label=label,
                        model="full",
                        ref=ref,
                        n=len(a),
                        hits=y[label][sel].sum(),
                        forecast=p["full"][label][sel].mean(),
                        rate=y[label][sel].mean(),
                        brier=a.mean(),
                        base=b.mean(),
                        **local(b - a),
                    )
                )

    def best(q):
        return first(e, tick, q, valid)

    scores = {name: q["start"] for name, q in p.items()}
    scores.update(nearest=-t["route"], nearest_kit=-t["route"] + t["kit"] * 400)
    start = y["start"]
    anyhit = t["delay"] <= 640
    for name, q in scores.items():
        ix = best(q)
        assert np.array_equal(e[ix], np.arange(len(ix)))
        rows.append(
            dict(
                **meta,
                test="ranking",
                model=name,
                n=anyhit.sum(),
                hits=start[ix].sum(),
                rate=start[ix].sum() / anyhit.sum(),
                ref="nearest",
                **clockstat((start[ix].astype(float) - start[best(scores["nearest"])])[anyhit]),
            )
        )
    for label in ["start", "support", "during"]:
        for name in ["path", "full", "direct_full", "joint_path", "joint_full"] if label == "start" else ["full"]:
            q = p[name][label]
            for level in (0.10, 0.20, 0.30, 0.40):
                ix = first(r, tick, q, q >= level)
                if not len(ix):
                    continue
                positive = ix[y[label][ix]]
                lead = (t["delay"][e[positive]] if label == "start" else t["lag_" + label][positive]) / 64
                assert (lead > 0).all() and (lead < 100).all()
                ci = bootstrap(d, r[ix])(y[label][ix].astype(float))
                rows.append(
                    dict(
                        **meta,
                        test="first_call",
                        label=label,
                        model=name,
                        threshold=level,
                        n=len(ix),
                        hits=len(positive),
                        rate=y[label][ix].mean(),
                        forecast=q[ix].mean(),
                        low=ci["low"],
                        high=ci["high"],
                        series=ci["series"],
                        false=len(ix) - len(positive),
                        no_start=(~anyhit[e[ix]]).sum(),
                        lead_s=np.median(lead) if len(lead) else None,
                        lead1=(lead >= 1).sum(),
                        lead3=(lead >= 3).sum(),
                        won=y["won"][positive].sum(),
                        contested=y["contested"][positive].sum() if label == "start" else None,
                        covered=y["covered"][positive].sum() if label == "start" else None,
                    )
                )
                if label == "start" and name == "joint_full" and level == 0.30:
                    for i in ix[:8]:
                        k = e[i]
                        print(
                            "example",
                            r[i],
                            d.iloc[r[i]]["map"],
                            "age",
                            t["age"][k],
                            "slot",
                            t["j"][i] + 5,
                            "kit",
                            t["kit"][i],
                            "route",
                            round(t["route"][i]),
                            "score",
                            round(q[i], 3),
                            "actual",
                            t["name"][k] + 5 if anyhit[k] else None,
                            "lead",
                            t["delay"][k] / 64 if anyhit[k] else None,
                            "hold",
                            t["hold"][k] / 64,
                            "ally discharge",
                            t["shield"][k].any(),
                            "contested",
                            t["contest"][k],
                            "win",
                            t["win"][k],
                        )
    # Lock the defuser at the first 30% call, then assign another live CT.
    q = p["joint_full"]["start"]
    calls = first(r, tick, q, q >= 0.30)
    rest = valid.copy()
    rest[calls] = False
    target = y["start"][calls]
    for label in ["support", "during"]:
        for method, z in {"focused": p["full"][label], "fire": p["full"]["fire"], "nearest": scores["nearest"]}.items():
            pick = first(e, tick, z, rest)[e[calls]]
            assert np.all(pick != calls) and np.array_equal(e[pick], e[calls])
            success = target & y[label][pick]
            delay = np.minimum(t["delay"][e[calls]], t["lag_" + label][pick])[success] / 64
            rows.append(
                dict(
                    **meta,
                    test="pair",
                    label=label,
                    model=method,
                    n=len(calls),
                    hits=success.sum(),
                    rate=success.mean(),
                    false=(~success).sum(),
                    lead_s=np.median(delay) if len(delay) else None,
                    lead1=(delay >= 1).sum(),
                    lead3=(delay >= 3).sum(),
                    won=y["won"][calls][success].sum(),
                )
            )
    # Each observed start counted once in the retrospective round breakdown.
    once = first(r, tick, np.zeros(len(r)), start)
    print("distinct starts", len(once))
    for scope, sel in {
        "all": valid,
        "contested": t["contest"][e],
        "cleared": ~t["contest"][e],
        "contested_ally": t["contest"][e] & (t["others"][e] > 0),
        "contested_ally_second": t["contest"][e] & (t["others"][e] > 0) & y["longhold"],
    }.items():
        for kind, flag in {
            "any": valid,
            "ally_fired": t["shield"][e].any(1),
            "no_ally_fire": ~t["shield"][e].any(1),
            "first_second": t["early"][e],
            "silent_first_second": ~t["early"][e],
        }.items():
            ix = once[sel[once] & flag[once]]
            if len(ix):
                rows.append(
                    dict(
                        **meta,
                        test="rounds",
                        label=scope,
                        model=kind,
                        n=len(ix),
                        hits=y["won"][ix].sum(),
                        rate=y["won"][ix].mean(),
                        longhold=y["longhold"][ix].sum(),
                        kit=t["kit"][ix].sum(),
                    )
                )


def main():
    d = development()[0]
    t = extract(d)
    y = truth(t)
    x, specs = design(d, t)
    rows = []
    for split, pred in forecast(d, dict(r=t["r"][t["e"]]), x, specs, y):
        if split == "strict":
            pred.update(stages(d, t, x, specs, y))
        evaluate(d, t, y, split, pred, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "kalmiaview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
