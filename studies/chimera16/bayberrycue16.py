"""Bayberry. Can a spectator name a trade or repeat one second early?

Primary fixed in advance. At Aster's kill tick, predict the first later
opposing gun kill involving that killer. It must fall 64..128 ticks from
the forecast. Name the opponent and whether the opponent kills the
killer (trade) or dies to the killer (repeat). Any earlier such kill,
tie, or absence is null. Strict held 21-state summed Brier compares Route
with Direct. Direct fits late probability without modeling the early
period. Route learns survival without a qualifying kill for 63 ticks and
then the conditional late probability. It adds projected lines to both
stages and the name fit. All landmarks retain the complete Aster risk set
including short rounds. No future pose, damage, round length, death or
predicted result from another held fold enters inference.

Earlier landmarks here are on the selected development sample, including
multiple events per round. Secondary +16 cutoff forecasts lead 64..112
ticks. Clean is an additional target requiring no opposing gun damage
involving that killer after forecast through tick 63, including all
short-lead outcomes as null. This means first HP exchange with the killer
starts at least one second later. Repeated rounds and panels overlap.
Strict excludes teams, event and map. Fixed-prediction intervals resample
series. Positive gain favors the model named in each row. Other splits
and methods are exploratory.

From each live player propose standing and eight compass headings.
Snap each 180-unit destination to its nearest reachable navigation center
or current position, retaining duplicated choices near obstructions.
Reach includes a straight link of at most 180 to the nearest center then
a directed path for a total of at most 300. Trace all 81 pairs of choices
between the killer and each possible opponent. Freeze aim, stance and
active smoke clouds. Weight destinations toward recent travel and favor
standing.
The rays use head heights with a current smoke ellipsoid. The sampled
headings and coarse mesh cannot establish travel, perception or intent.

Baseline features come from Aster Team. Static removes the route terms
but keeps Team movement. Wrong rotates nav probes among surviving
helpers, leaving pooled maxima intact. Flat removes recent heading
weight. Reverse negates it. Retained uses earlier shot geometry and
current event cues for timing and identity. All use the same compact
Aster role fit trained only on late events. Static_name and All_names
substitute Team identity learned on late or all events. Pooled_role uses
all events for role. Aster estimates all-kill probabilities with Team,
compact role and a constant training late fraction. Direct_route keeps
the new geometry but skips two-stage timing. No_gate ignores early risk.

Exploratory Given_event reverses the timing split. Learn probability of
any qualifying gun death involving this killer through the deadline,
then its conditional late fraction. Lean_event and Lean_safe refit both
factorizations with a shorter feature list for timing and identity.
Lean_pool uses Lean_event with all-event direction. Average gives equal
weight to Route and Lean_pool. Logistic and variable-choice softmax fits
use training-only scaling, ridge 80 for timing and identity, 60 for role.

Participant collapses both directions before naming a helper.
First alerts stop at the first call per round crossing threshold. Earlier
kill, wrong direction, wrong helper, no event, and prior HP disqualifying
a late kill on Clean are distinct counts. Lead is the median seconds
among correct calls. Volume budgets choose a retrospective threshold from
round peaks. Calibration and lead_choice refer to the highest named role.
The latter scores binary correctness against each method's own choice.
Early_same means matching helper and direction but under a second early.
Scores weight clocks equally. Examples are diagnostic hindsight checks.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from astercue16 import OUT, cohort, labels, observe, opportunity, restore
from pairpaths16 import graph
from quincecue16 import odds
from redbudcue16 import identity
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats


def opening(z, age):
    # First subsequent opposing HP damage involving the killer.
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    first = np.full(len(z["r"]), 999)
    for r, (key, origin, i) in enumerate(zip(z["r"], z["tick"] + age, z["i"], strict=True)):
        lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
        _, tick, a, b, gun, kind, hp = events[lo:hi].T
        hit = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & ((a == i) | (b == i)) & (kind == 0) & (gun == 1) & (hp > 0)
        first[r] = (tick[hit & (tick > origin)] - origin).min(initial=999)
    return first


def probes(nav, x, who):
    tree, adj = graph(nav)
    loc = x[who][:, :3]
    dist0, node = tree.query(loc)
    unique, inv = np.unique(node, return_inverse=True)
    dist = dijkstra(adj, indices=unique, limit=300).astype("f")
    centers = tree.data.astype("f")
    a = np.arange(8) * np.pi / 4
    headings = np.stack((np.cos(a), np.sin(a), np.zeros(8)), 1) * 180
    out = np.repeat(loc[:, None], 9, axis=1)
    for start in range(0, len(loc), 384):
        ix = np.arange(start, min(start + 384, len(loc)))
        h, j = np.where(dist[inv[ix]] + dist0[ix, None] <= 300)
        use = dist0[ix[h]] <= 180
        h, j = h[use], j[use]
        g = centers[j] - loc[ix[h]]
        cost = (g**2).sum(1)[:, None] - 2 * g @ headings.T
        best = np.zeros((len(ix), 8))
        np.minimum.at(best, h, cost)
        q, d = np.where((cost == best[h]) & (cost < 0))
        out[ix[h[q]], d + 1] = centers[j[q]]
    poses = np.zeros((*x.shape[:2], 9, 3), "f")
    poses[who] = out
    return poses


def routes(z, o):
    age = o["age"]
    k = 2 + age // 16
    x = z["poses"][:, k]
    vel = x[:, :, :3] - z["poses"][:, k - 1, :, :3]
    yaw, pitch = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
    facing = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    d = z["frame"].assign(seconds=(z["tick"] + age - z["start"]) / 64)
    smoke = clouds(d)
    out = {name: np.zeros((*o["ok"].shape, 7)) for name in ("route", "reverse", "flat")}
    root = Path.home() / ".awpy"
    for name, ix in d.groupby("map").indices.items():
        sel = ix[o["active"][ix]]
        include = o["ok"][sel].copy()
        include[np.arange(len(sel)), z["i"][sel]] = True
        spot = probes(root / "navs" / f"de_{name}.json", x[sel], include)
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        h, b = np.where(o["ok"][sel])
        r = sel[h]
        a = z["i"][r]
        # h identifies the killer clock, a killer, b helper.
        dpos = spot - x[sel, :, None, :3]
        tilt = (dpos * vel[sel, :, None]).sum(-1) / np.linalg.norm(dpos, axis=-1).clip(min=1) / 62.5
        tilt = tilt.clip(-1, 1)
        delta = np.linalg.norm(dpos, axis=-1)
        stay = 1.8 * (np.arange(9) == 0) - delta / 450
        a_pick, b_pick = np.indices((9, 9)).reshape(2, 81)
        start = spot[h, a][:, a_pick].copy()
        end = spot[h, b][:, b_pick].copy()
        start[:, :, 2] += 64 - 18 * x[r, a, None, 11]
        end[:, :, 2] += 64 - 18 * x[r, b, None, 11]

        def ray(start, end, r=r, scene=scene):
            lo, hi = start.reshape(-1, 3), end.reshape(-1, 3)
            open_ray = clear(scene, lo, hi)
            j = np.flatnonzero(open_ray)
            open_ray[j] &= ~obscured(smoke, r[j // 81], lo[j], hi[j])
            return open_ray.reshape(-1, 81)

        opened = ray(start, end)
        fwd = end - start
        fwd /= np.linalg.norm(fwd, axis=2, keepdims=True).clip(min=1)

        def align(v, angle=fwd):
            dot = (v[:, None] * angle).sum(-1)
            return np.exp(-np.rad2deg(np.arccos(dot.clip(-1, 1))) / 20)

        k_aim = align(facing[r, a])
        h_aim = align(-facing[r, b])
        for key, bias in (("route", 1.75), ("reverse", -1.75), ("flat", 0)):
            w = softmax(stay + bias * tilt, axis=-1)
            k_w = w[h, a]
            h_w = w[h, b]
            joint = k_w[:, a_pick] * h_w[:, b_pick] * opened
            edge = joint.sum(1)
            p = (k_w * opened[:, ::9]).sum(1)
            q = (h_w * opened[:, :9]).sum(1)
            both = (joint * (k_aim * h_aim)).sum(1)
            out[key][r, b] = np.stack(
                [edge, p, q, (joint * k_aim).sum(1), (joint * h_aim).sum(1), both, np.log1p(15 * edge)], 1
            )
        del mesh, scene, tri
    peer = np.tile(np.arange(10), (len(x), 1))
    for count in range(2, 5):
        r, j = np.where(o["ok"] & (o["ok"].sum(1)[:, None] == count))
        peer[r, j] = np.roll(j.reshape(-1, count), 1, axis=1).ravel()
    out["wrong"] = out["route"][np.arange(len(x))[:, None], peer]
    return out


def data():
    z = cohort()
    restore(z)
    labels(z)
    observe(z)
    return z


def fit(z, o, split, y, early, xtra, rich):
    use = o["active"]
    masks = z["folds"][split]
    test = use & masks[1].any(0)
    event = o["yes"]
    c = dict(o, yes=y)
    n = len(y)
    controls = {}
    fields = {}
    name = {}
    timing = {}
    direct = {}
    survival = {}
    base, feat = o["models"]["team"]
    prior, ignored = o["models"]["retained"]
    ok = o["ok"]

    def extend(x):
        peak = (x * ok[:, :, None]).max(1)
        return np.c_[base, peak], np.concatenate([feat, x], 2)

    fields["static"] = (base, feat)
    fields["route"] = extend(xtra["route"])
    if rich:
        for key in ("wrong", "reverse", "flat"):
            fields[key] = extend(xtra[key])
        fields["retained"] = (prior, ignored)
    # Reserve full shape for aligned predictions in held panels.
    role = np.zeros((n, 10))
    pooled_role = np.zeros_like(role)
    all_name = np.zeros_like(role)
    all_mass = np.zeros(n)
    scale = np.zeros(n)
    for key in fields:
        name[key] = np.zeros_like(role)
        timing[key] = np.zeros(n)
        direct[key] = np.zeros(n)
        survival[key] = np.zeros(n)
    # A second timing decomposition and smaller models to probe tail errors.
    # Actor-only terms here are Aster Team channels before the added routes.
    nav = xtra["route"]
    actor = feat[:, :, [0, 1, 2, 3, 4, 6, 8, 9, 11, 12, 16, 17, 21, 23, 24, 36, 39, 42]]
    compact = np.concatenate([actor, nav], 2)
    peak = (compact * ok[:, :, None]).max(1)
    cstate = np.c_[base[:, :5], feat[np.arange(n), z["i"]][:, [0, 12, 15, 16, 23, 36]], peak]
    mass_event = np.zeros(n)
    mass_slim = np.zeros(n)
    mass_safe = np.zeros(n)
    slim_name = np.zeros_like(role)
    for train, held in zip(*masks, strict=True):
        tr = train & use
        te = held & use
        if not te.any():
            continue
        early_y = early & use
        safe = tr & ~early_y
        assert not (y & early_y).any()
        assert y[safe].sum() > 0
        for key, (state, actors) in fields.items():
            if key in ("route", "static"):
                direct[key][te] = odds(state, tr, te, y)
            survival[key][te] = 1 - odds(state, tr, te, early_y)
            timing[key][te] = odds(state, safe, te, y)
            name[key][te] = identity(actors, tr, te, c)
        all_name[te] = identity(feat, tr, te, o)
        all_mass[te] = odds(base, tr, te, event)
        scale[te] = y[tr].sum() / event[tr].sum()
        f = fields["route"][0]
        mass_event[te] = odds(f, tr, te, event) * odds(f, tr & event, te, y)
        mass_slim[te] = odds(cstate, tr, te, event) * odds(cstate, tr & event, te, y)
        mass_safe[te] = (1 - odds(cstate, tr, te, early_y)) * odds(cstate, safe, te, y)
        slim_name[te] = identity(compact, tr, te, c)
        b, w = np.where(te[:, None] & ok)
        for target, filter_ in ((role, y), (pooled_role, event)):
            a = np.flatnonzero(tr & filter_)
            ix = np.r_[a, b]
            who = np.r_[o["outcome"][a], w]
            x = o["role"][ix, who]
            keep = np.arange(len(ix)) < len(a)
            target[b, w] = odds(x, keep, ~keep, np.r_[o["trade"][a], np.zeros(len(b))], penalty=60)

    def pack(m, slot, d):
        return np.c_[m[:, None] * slot * d, m[:, None] * slot * (1 - d), 1 - m]

    for key in fields:
        controls[key] = pack(survival[key] * timing[key], name[key], role)
    m = survival["route"] * timing["route"]
    controls["direct"] = pack(direct["static"], name["static"], role)
    controls["direct_route"] = pack(direct["route"], name["route"], role)
    controls["no_gate"] = pack(timing["route"], name["route"], role)
    controls["static_name"] = pack(m, name["static"], role)
    controls["pooled_role"] = pack(m, name["route"], pooled_role)
    controls["all_names"] = pack(m, all_name, role)
    controls["aster"] = pack(scale * all_mass, all_name, pooled_role)
    controls["given_event"] = pack(mass_event, name["route"], role)
    controls["lean_event"] = pack(mass_slim, slim_name, role)
    controls["lean_safe"] = pack(mass_safe, slim_name, role)
    controls["lean_pool"] = pack(mass_slim, slim_name, pooled_role)
    controls["average"] = (controls["lean_pool"] + controls["route"]) / 2
    for v in controls.values():
        assert np.isfinite(v[test]).all() and (v >= -1e-9).all()
        np.testing.assert_allclose(v.sum(1), 1.0)
    return test, controls


def evaluation(z, o, split, task, y, test, bank, rows):
    key = "route"
    target = o["outcome"] + 10 * (~o["trade"])
    truth = np.eye(21)[np.where(y, target, 20)]

    def metrics(p):
        names = p[:, :10] + p[:, 10:20]
        hit = truth[:, :10] + truth[:, 10:20]
        return {
            "named": ((truth - p) ** 2).sum(1),
            "nll": -(truth * np.log(p.clip(min=1e-15))).sum(1),
            "event": (truth[:, -1] - p[:, -1]) ** 2,
            "identity": ((names - hit) ** 2).sum(1) + (truth[:, -1] - p[:, -1]) ** 2,
            "trade": (truth[:, :10].sum(1) - p[:, :10].sum(1)) ** 2,
            "repeat": (truth[:, 10:20].sum(1) - p[:, 10:20].sum(1)) ** 2,
            "lead_choice": (p[:, :20].max(1) - (y & (p[:, :20].argmax(1) == target))) ** 2,
        }

    p = bank[key]
    lead = metrics(p)
    for ref, q in bank.items():
        if ref == key:
            continue
        for metric, a in metrics(q).items():
            if metric != "named" and ref not in ("direct", "static", "aster"):
                continue
            for tag, select in [("all", test), ("new", o["fresh"]), ("no_view", o["no_line"]), ("mutual", o["both"])]:
                if tag != "all" and (
                    metric != "named" or ref not in ("direct", "static") or split != "strict" or task != "kill"
                ):
                    continue
                t = test & select
                if not t.any():
                    continue
                delta = a[t] - lead[metric][t]
                rows.append(
                    dict(
                        target=task,
                        age=o["age"],
                        split=split,
                        task=metric,
                        scope=tag,
                        model=key,
                        ref=ref,
                        n=t.sum(),
                        events=y[t].sum(),
                        trades=(o["trade"] & y & t).sum(),
                        base=a[t].mean(),
                        score=lead[metric][t].mean(),
                        gain=delta.mean(),
                        forecast=(1 - p[t, -1]).mean(),
                        **stats(z["frame"].iloc[t], delta),
                    )
                )
                if (
                    metric == "named"
                    and tag == "all"
                    and (ref in ("direct", "static", "aster") or (split == "strict" and task == "kill"))
                ):
                    print(
                        "result",
                        task,
                        o["age"],
                        split,
                        ref,
                        round(a[t].mean(), 6),
                        round(lead[metric][t].mean(), 6),
                        round(rows[-1]["series_low"], 6),
                        round(rows[-1]["series_high"], 6),
                        flush=True,
                    )


def alerts(z, o, split, task, y, first, test, bank, rows):
    k = o["age"]
    tick = z["tick"] + k
    late = z["when"] >= k + 64
    early = o["yes"] & ~late
    for model in (
        "route",
        "direct",
        "static",
        "aster",
        "direct_route",
        "pooled_role",
        "given_event",
        "lean_event",
        "lean_pool",
        "lean_safe",
        "average",
        "participant",
    ):
        p = bank["route" if model == "participant" else model]
        actor = p[:, :20].argmax(1) % 10
        role = p[:, :20].argmax(1) < 10
        best = o["outcome"] == actor
        right = best & (role == o["trade"])
        score = p[:, :20].max(1)
        if model == "participant":
            name = p[:, :10] + p[:, 10:20]
            actor = name.argmax(1)
            score = name.max(1)
            best = o["outcome"] == actor
            right = best
        good = right & y

        def report(scope, level, model=model, score=score, right=right, best=best, good=good, actor=actor, role=role):
            q = np.flatnonzero(test & (score >= level))
            if not len(q):
                return
            order = q[np.lexsort((z["j"][q], z["i"][q], -score[q], tick[q], z["r"][q]))]
            r = order[np.unique(z["r"][order], return_index=True)[1]]
            win = r[good[r]]
            lead = (z["when"][win] - k) / 64
            assert np.all(lead >= 1)
            assert (
                len(win)
                + (y[r] & best[r] & ~right[r]).sum()
                + (y[r] & ~best[r]).sum()
                + (~o["yes"][r]).sum()
                + early[r].sum()
                + (o["yes"][r] & late[r] & ~y[r]).sum()
            ) == len(r)
            rows.append(
                dict(
                    target=task,
                    age=k,
                    split=split,
                    task="calls",
                    scope=scope,
                    model=model,
                    threshold=level,
                    n=len(r),
                    events=y[r].sum(),
                    hits=len(win),
                    trades=o["trade"][win].sum(),
                    forecast=score[r].mean(),
                    rate=good[r].mean(),
                    lead=np.median(lead) if len(win) else np.nan,
                    early=early[r].sum(),
                    early_same=(early[r] & right[r]).sum(),
                    clean=(first[win] >= 64).sum(),
                    blocked=(o["yes"][r] & late[r] & ~y[r]).sum(),
                    flipped=(y[r] & best[r] & ~right[r]).sum(),
                    wrong=(y[r] & ~best[r]).sum(),
                    none=(~o["yes"][r]).sum(),
                )
            )
            if scope == "volume250" and split == "strict" and task == "kill" and k == 0:
                print(
                    "budget", model, len(win), rows[-1]["clean"], rows[-1]["early_same"], rows[-1]["lead"], flush=True
                )
                if model == "route":
                    rank = r[np.argsort(-score[r])]
                    for mask in (
                        good & role & (first >= 64),
                        good & ~role & (first >= 64),
                        y & best & ~right,
                        early & right,
                        ~o["yes"],
                    ):
                        for b in rank[mask[rank]][:1]:
                            print(
                                "sample",
                                int(z["r"][b]),
                                int(tick[b]),
                                z["i"][b],
                                z["j"][b],
                                actor[b],
                                role[b],
                                round(score[b], 5),
                                o["outcome"][b],
                                o["trade"][b],
                                first[b],
                                z["when"][b],
                                flush=True,
                            )

        for level in (0.05, 0.075, 0.10, 0.15, 0.20) if split == "strict" else (0.1,):
            report("first", level)
        if split == "strict":
            peak = np.zeros(z["r"].max() + 1)
            np.maximum.at(peak, z["r"][test], score[test])
            for size in (100, 250, 500):
                report(f"volume{size}", np.sort(peak)[-size])
            if model in ("route", "direct", "static", "aster", "lean_pool", "average"):
                for a, b in pairwise([0, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 1.01]):
                    r = test & (score >= a) & (score < b)
                    if r.any():
                        rows.append(
                            dict(
                                task="calibration",
                                target=task,
                                age=k,
                                split=split,
                                scope="all",
                                model=model,
                                threshold=a,
                                n=r.sum(),
                                hits=good[r].sum(),
                                rate=good[r].mean(),
                                forecast=score[r].mean(),
                            )
                        )


def main():
    z = data()
    rows = []
    for age in (0, 16):
        o = opportunity(z, age)
        first = opening(z, age)
        extra = routes(z, o)
        dt = z["when"] - age
        for task in ("kill", "clean"):
            early = (dt < 64) | ((task == "clean") & (first < 64))
            y = o["yes"] & ~early
            print("target", age, task, y.sum(), (y & o["trade"]).sum(), flush=True)
            for split in z["folds"] if age == 0 and task == "kill" else ("strict",):
                test, bank = fit(z, o, split, y, early, extra, split == "strict" and task == "kill")
                evaluation(z, o, split, task, y, test, bank, rows)
                alerts(z, o, split, task, y, first, test, bank, rows)
    pd.DataFrame(rows).to_csv(OUT / "bayberrycue.csv", index=False, float_format="%.11f")


if __name__ == "__main__":
    main()
