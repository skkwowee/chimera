"""Xylia. Can the pattern of friendly step reports locate upcoming contact?

Development only. Fixed primary compares map and direct for actor Brier
summed over all five teammates. Quince preplant 5v5 pauses, friendly team
silent for one second and no estimated rival screen presence for this side
at any of the three half-second samples. The target is the friendly actor
in the first unique opposing gun HP pair at +64..320 ticks. Any earlier
friendly shot, cross-team gun HP or death before +64, ties, and no qualifying
event are failures. No opponent location or player ID is a model input.

Use a hypothetical shared friendly perspective. Each 125ms step bin is
an anonymous in-range report after removing bins with a potential friendly
step. Screen estimates include flash, smoke and geometry. No assumption
of actual hearing or communication is established. Reports may combine
multiple emitters or miss them entirely. No step data counts as silence.

Base includes current and earlier friendly motion, clock, equipment, HP,
spacing, anonymous gun cues and pooled steps. Direct adds personal and
paired bins. Map scores static nav cell centers by a soft 1100-unit
radius likelihood for the latest occupied team bin in the last second.
Reporting and non-reporting listeners contribute, without assuming a
unique true location. Positive ignores non-reporters. Shift cycles
reporters across players. Mirror cycles derived features. Old uses the
same bin one second earlier at current listener geometry. Uniform,
Short and Wide use flat weights or radii of 700 and 1550. Map additions
are zero without a report.

Nav uses 64 quantiles of the weights to test estimated sightlines and
shortest paths toward the friendly player. Static probes ignore smoke,
flash, stance and dynamic blockages. Fwd adds half-second movement
extrapolation, Rev reverses movement. Swap variants retain Map but cycle
the report pattern for the route and probe additions. Rank fits conditional
softmax on identified training actors with shared team event probabilities.
Gate estimates survival of the lead constraint, then predicts actors
given no violation using training rows only. Ridge scores are clipped
marginals and need not sum to one. All fits exclude teams, tournament and
map. Intervals bootstrap series, holding fits fixed. Secondary results
are exploratory.

Hit scores include all clocks and assign fractional ties. First and mixed
use the earliest step or shared report per side-round. Call uses earliest
step clock over threshold per side-round and the highest score then lowest
slot. False includes early events and wrong actors. Lead is median seconds
to first HP on correct calls. Give and Take identify the friendly dealer
or victim, Hold and Loss also require the corresponding manpower edge
at both +5 and +7s, retaining final counts in ended rounds. Positive
gain indicates lower squared error or better accuracy. Call gain is the
observed rate minus mean prediction.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayview16 import fit
from history16 import OUT, development
from pairpaths16 import graph
from quinceview16 import build, heading, rows
from rotateroute16 import bootstrap


def norm(x):
    return np.linalg.norm(x, axis=-1)


def sample():
    d, h, *_ = development()
    t, y = rows(d, h)
    pooled, cols = build(d, h, t)
    keep = ~t["view"].any((1, 2))
    t = {key: v[keep] for key, v in t.items()}
    pooled = pooled[keep][:, cols["state"]]
    y = {key: v[keep] for key, v in y.items()}
    r = t["r"]
    with np.load(OUT / "marshview-rhythm-local.npz") as z:
        index = np.full((len(h), 10), -1)
        index[z["r"], z["j"]] = np.arange(len(z["r"]))
        k = index[r[:, None], t["team"]]
        assert (k >= 0).all()
        pulse = z["bits"][k].reshape(len(r), 5, 16)
        np.testing.assert_array_equal(pulse.reshape(len(r), 5, 4, 4).sum(3), t["step"])
    actor = np.where(y["give"], t["dealer"], t["victim"])
    flags = (actor[:, None] == t["team"]) & (y["give"] | y["take"])[:, None]
    label = dict(
        actor=flags,
        give=flags & y["give"][:, None],
        take=flags & y["take"][:, None],
        hold=flags & y["hold"][:, None],
        loss=flags & y["loss"][:, None],
    )
    ok = t["clean"] & (t["lag"] <= 320) & (t["dealer"] >= 0)
    np.testing.assert_array_equal(flags.sum(1), ok)
    pose = np.load(OUT / "poseprior-local.npy", mmap_mode="r")[r[:, None], :, t["team"]]
    now = pose[:, :, 16]
    last = pulse[:, :, :8]
    idx = last.any(1).argmax(1)
    signal = last.any((1, 2))
    reporters = last[np.arange(len(r)), :, idx]
    t.update(
        pulse=pulse,
        pos=pose,
        now=now,
        signal=signal,
        reporters=reporters,
        multi=reporters.sum(1) >= 2,
        age=idx,
        won=y["won"],
    )
    print("n", len(r), "actors", ok.sum(), "signal", signal.sum(), "multi", t["multi"].sum(), flush=True)
    return d, t, label, pooled


def direct(t, group):
    # Include own and nearest teammate motion, report identity, spacing
    # and coincidences even before inferring any plausible location.
    s = t["state"]
    pos = s[:, :, :3]
    other = pos[:, None] - pos[:, :, None]
    gap = norm(other)
    exclude = ~np.eye(5, dtype=bool)
    w = np.exp(-gap / 600) * exclude
    closest = np.argmin(gap + np.eye(5) * 9999, axis=2)
    head = heading(s[:, :, 3])
    aim = (head[:, :, None] * other[:, :, :, :2]).sum(3) / gap.clip(1)
    n = len(s)
    kin = np.concatenate([t["motion"], t["previous"], np.broadcast_to(group[:, None], (n, 5, group.shape[1]))], axis=2)
    base = np.stack(
        [
            s[:, :, 5] / 100,
            s[:, :, 6] / 100,
            s[:, :, 7] / 5000,
            t["armed"],
            t["injured"],
            w.sum(2),
            w.max(2),
            (w * aim).sum(2),
            (w * aim).max(2),
            (w * (head[:, :, None] * head[:, None]).sum(-1)).sum(2),
        ],
        axis=2,
    )

    def acoustic(bits):
        count = bits.sum(2)
        shared = bits.sum(1)
        peer = bits[np.arange(n)[:, None], closest]
        near = w @ bits.astype(float)
        overlap = bits & (shared[:, None] > 1)
        return np.stack(
            [
                count,
                count > 0,
                count > 1,
                overlap.sum(2),
                overlap.any(2),
                peer.sum(2),
                (peer & bits).sum(2),
                near.sum(2) / 4,
                (near * bits).sum(2) / 4,
            ],
            axis=2,
        )

    p = t["pulse"]
    v = t["reporters"]
    local = np.stack(
        [v, (w * v[:, None]).sum(2), (w * v[:, None] * aim).sum(2), v * t["armed"], v * t["age"][:, None] / 8], axis=2
    )
    ref = np.concatenate([kin, base, acoustic(t["bits"]), acoustic(p[:, :, 8:])], 2)
    own = np.concatenate([acoustic(p[:, :, :4]), acoustic(p[:, :, 4:8]), local], 2)
    return ref, own


def route_features(scene, points, weights, state, previous, tree, shortest, prev):
    from sight16 import clear

    # Fixed quantiles approximate the distribution, not top cells.
    qs = (np.arange(64) + 0.5) / 64
    draws = np.stack([np.searchsorted(a, qs) for a in weights.cumsum(1)])
    source = points[draws]
    destination = tree.query(state[:, :, :3])[1]
    source_node = tree.query(source)[1]
    offset = source[:, None] - state[:, :, None, :3]
    distance = norm(offset)
    path = shortest[destination[:, :, None], source_node[:, None]]
    route = np.where(np.isfinite(path), np.maximum(path, distance), distance)
    aligned = (heading(state[:, :, 3])[:, :, None] * offset[:, :, :, :2]).sum(-1) / distance.clip(1)

    def aim(v):
        return np.maximum(0, (heading(v[:, :, 3])[:, :, None] * offset[:, :, :, :2]).sum(-1) / distance.clip(1))

    turned = aim(state) - aim(previous)
    torso = source.copy()
    torso[:, :, 2] += 48

    def visible(p):
        src = p.copy()
        src[:, :, 2] += 62
        a, b = np.broadcast_arrays(src[:, :, None], torso[:, None])
        return clear(scene, a.reshape(-1, 3), b.reshape(-1, 3)).reshape(distance.shape)

    now = state[:, :, :3]
    delta = now - previous[:, :, :3]
    delta *= np.minimum(1.0, 125 / norm(delta).clip(1))[:, :, None]
    delta[:, :, 2] = 0
    view = visible(now)

    def forecast(sign):
        end = now + sign * delta
        head = now.copy()
        head[:, :, 2] += 62
        valid = clear(scene, head.reshape(-1, 3), (head + sign * delta).reshape(-1, 3)).reshape(len(now), 5)
        endpoint = np.where(valid[:, :, None], end, now)
        born = visible(endpoint) & ~view
        progress = (distance - norm(source[:, None] - endpoint[:, :, None])) / 125
        return np.stack(
            [
                born.mean(2),
                (born & (aligned > 0.8)).mean(2),
                progress.mean(2),
                (progress * born).mean(2),
                (progress * view).mean(2),
                (progress * (aligned > 0.8)).mean(2),
            ],
            2,
        )

    # Hypothetical opponents moving one to four nav links toward each
    # player's current node, capped at 240 units along the shortest route.
    target = np.broadcast_to(destination[:, :, None], path.shape)
    active = np.broadcast_to(source_node[:, None], path.shape)
    np.zeros_like(view)
    for _ in range(4):
        nxt = prev[target, active]
        nxt = np.where(nxt >= 0, nxt, active)
        active = np.where(shortest[target, nxt] >= path - 240, nxt, active)
    approached = tree.data[active].copy()
    approached[:, :, :, 2] += 48
    head = now.copy()
    head[:, :, 2] += 62
    src = np.broadcast_to(head[:, :, None], approached.shape)
    inbound = clear(scene, src.reshape(-1, 3), approached.reshape(-1, 3)).reshape(view.shape)
    threat = inbound & ~view
    facing = aligned > 0.8
    nearest = route == route.min(1, keepdims=True)
    stats = np.stack(
        [
            np.exp(-route / 650),
            (route < 900),
            nearest,
            (route - distance).clip(max=2000) / 1500,
            view,
            view & facing,
            view & (aligned > 0.97),
            view * turned,
            inbound,
            threat,
            threat & facing,
            inbound & nearest,
            nearest & facing,
            inbound * turned,
            nearest * turned,
        ],
        3,
    )
    return stats.mean(2), forecast(1), forecast(-1)


def rank(d, t, x, forms, y, p):
    from exactbridge16 import partners
    from scipy.optimize import minimize
    from scipy.special import softmax

    r = t["r"]
    actor = y["actor"].astype(float)
    event = actor.sum(1) > 0
    # Same team mass for every conditional player choice model.
    pooled = x[:, forms["direct"]].reshape(len(r), 5, -1)
    table = np.c_[pooled.mean(1), pooled.max(1)]
    probability = fit(d, r, table, event[:, None], dict(team=np.arange(table.shape[1])))["team"][:, 0]
    for name in ["direct", "fwd", "swapfwd"]:
        data = x[:, forms[name]].reshape(len(r), 5, -1)
        # Subtract common information for conditional choice only.
        data = data - data.mean(1, keepdims=True)
        pick = np.zeros_like(actor)
        for tr, te in partners(d, r, 0, "both", True):
            use = tr & event
            a = data[use].reshape(-1, data.shape[2])
            labels = actor[use]

            def objective(beta, a=a, labels=labels):
                logits = (a @ beta).reshape(-1, 5)
                prob = softmax(logits, axis=1)
                loss = -np.log(prob[labels > 0]).sum() + 4 * (beta @ beta)
                return loss, a.T @ (prob - labels).ravel() + 8 * beta

            result = minimize(objective, np.zeros(a.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 150})
            assert result.success
            pick[te] = softmax(data[te] @ result.x, axis=1)
        np.testing.assert_allclose(pick.sum(1), 1.0)
        p["rank_" + name] = {"actor": pick * probability[:, None]}


def calls(d, t, y, p, out):
    # Earliest call per friendly side-round. No inspection of future records.
    r = t["r"]

    def first(eligible):
        ix = np.flatnonzero(eligible)
        ix = ix[np.argsort(r[ix], kind="stable")]
        return ix[np.unique(t["seq"][ix], return_index=True)[1]]

    for key in ["direct", "fwd", "rank_direct", "rank_fwd", "gate_fwd"]:
        score = p[key]["actor"]
        who = score.argmax(1)
        chance = score.max(1)
        for level in [0.0, 0.08, 0.12, 0.16, 0.20, 0.25]:
            idx = first(t["signal"] & (chance >= level))
            if len(idx) < 15:
                continue
            pick = who[idx]
            success = y["actor"][idx, pick]
            hit = idx[success]
            lag = t["lag"][hit]
            ci = bootstrap(d, r[idx])
            out.append(
                dict(
                    kind="call",
                    model=key,
                    task="actor",
                    cut=level,
                    n=len(idx),
                    events=success.sum(),
                    value=success.mean(),
                    baseline=chance[idx].mean(),
                    rounds=len(np.unique(t["seq"])),
                    possible=len(np.unique(t["seq"][t["signal"] & y["actor"].any(1)])),
                    wrong=(y["actor"][idx].any(1) & ~success).sum(),
                    early=(~t["clean"][idx]).sum(),
                    false=(~success).sum(),
                    lead=np.median(lag) / 64 if len(lag) else np.nan,
                    second2=(lag >= 128).sum(),
                    won=t["won"][idx].mean(),
                    **{task: m[idx, pick].sum() for task, m in y.items() if task != "actor"},
                    **ci(success - chance[idx]),
                )
            )
            if key == "rank_fwd" and level == 0.12:
                for tag, mask in [
                    ("hit", success & (t["lag"][idx] >= 128)),
                    ("wrong", ~success & y["actor"][idx].any(1)),
                    ("silent", t["clean"][idx] & (t["lag"][idx] == 999)),
                ]:
                    if not mask.any():
                        continue
                    i = idx[mask][chance[idx][mask].argmax()]
                    print(
                        tag,
                        r[i],
                        "team",
                        t["side"][i],
                        "reports",
                        np.where(t["reporters"][i])[0],
                        "pick",
                        who[i],
                        "p",
                        chance[i],
                        "lag",
                        t["lag"][i],
                        "dealer",
                        t["dealer"][i],
                        "victim",
                        t["victim"][i],
                        "won",
                        t["won"][i],
                    )
    for name, ix in dict(first=first(t["signal"]), mixed=first(t["multi"])).items():
        ci = bootstrap(d, r[ix])
        for a, b in [
            ("fwd", "direct"),
            ("fwd", "swapfwd"),
            ("rank_fwd", "rank_direct"),
            ("gate_fwd", "fwd"),
            ("gate_fwd", "gate_direct"),
            ("gate_fwd", "gate_swapfwd"),
            ("rank_fwd", "fwd"),
        ]:

            def loss(k, ix=ix):
                score = p[k]["actor"][ix]
                m = y["actor"][ix]
                return ((score - m) ** 2).sum(1), m[np.arange(len(ix)), score.argmax(1)].astype(float)

            for kind, model, ref in zip(["brier", "hit"], loss(a), loss(b), strict=True):
                out.append(
                    dict(
                        kind=kind,
                        scope=name,
                        task="actor",
                        model=a,
                        ref=b,
                        n=len(ix),
                        events=y["actor"][ix].sum(),
                        value=model.mean(),
                        baseline=ref.mean(),
                        **ci(ref - model if kind == "brier" else model - ref),
                    )
                )


def gate(d, t, x, forms, y, p):
    """Forecast no lead violation, then the actor given a clean second."""
    from cedarviewlink16 import conditional

    r = t["r"]
    use = ["direct", "fwd", "swapfwd"]
    # Same training-only chance of a clean lead for all three.
    table = x[:, forms["fwd"]].reshape(len(r), 5, -1)
    group = np.c_[table.mean(1), table.max(1)]
    chance = fit(d, r, group, t["clean"][:, None], dict(full=np.arange(group.shape[1])))["full"][:, 0]
    branch = conditional(d, r.repeat(5), x, forms, y["actor"].reshape(-1, 1), t["clean"].repeat(5), use)
    for key in use:
        p["gate_" + key] = {"actor": chance[:, None] * branch[key].reshape(len(r), 5)}


def map_estimate(d, t):
    """Grid votes for a hypothetical source, from friendly telemetry alone."""
    from scipy.sparse.csgraph import dijkstra
    from scipy.spatial.distance import cdist
    from scipy.special import expit
    from sight16 import TriangleMesh, rtcore_scene

    n = len(t["r"])
    scores = {}
    support = np.zeros((n, 5))
    for name, m in d.iloc[t["r"]].groupby("map").indices.items():
        tree, adj = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        grid = tree.data
        shortest, prev = dijkstra(adj, directed=False, return_predecessors=True)
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        # Remove near duplicates at roughly player scale, without rival data.
        keep = np.unique(np.floor(grid / [128, 128, 96]), axis=0, return_index=True)[1]
        points = grid[keep]
        for start in range(0, len(m), 128):
            idx = m[start : start + 128]
            use = idx[t["signal"][idx]]
            if not len(use):
                continue
            now = t["now"][use]
            pose = t["pos"][use]
            age = t["age"][use]
            report = t["reporters"][use]
            side = np.arange(len(use))

            def gap(pos, points=points):
                return cdist(pos[:, :, :3].reshape(-1, 3), points).reshape(len(pos), 5, -1)

            current = gap(now)
            before = gap(pose[:, :, 12])
            face = heading(now[:, :, 3])
            initial = heading(pose[:, :, 12, 3])

            def alignment(head, points=points, now=now, current=current):
                return sum((points[:, k] - now[:, :, k, None]) * head[:, :, k, None] for k in range(2)) / current.clip(
                    1
                )

            align = alignment(face)
            turn = align - alignment(initial)
            closing = (before - current) / 125
            near = np.exp(-current / 550)
            move = now[:, :, :3] - pose[:, :, 12, :3]
            project = gap(now[:, :, :3] + move)
            change = (current - project) / 125
            # Overall map accessibility, a control for incidental map cues.
            origin = (pose[side, :, 16 - age, :3] + pose[side, :, 15 - age, :3]) / 2
            source = gap(origin)

            def distribution(bits, radius=1100, positive=False, source=source):
                # A noisy binary radius model leaves room for missed or mixed pulses.
                p = 0.04 + 0.92 * expit((radius - source) / 80)
                p = np.where(bits[:, :, None], p, 1.0 if positive else 1 - p)
                w = p.prod(1)
                return w / w.sum(1, keepdims=True)

            def compute(
                tag, w, near=near, align=align, current=current, closing=closing, change=change, turn=turn, use=use
            ):
                def mean(z):
                    return (z * w[:, None]).sum(2)

                reach = mean(near)
                signal = mean(align)
                features = np.stack(
                    [
                        reach,
                        reach**2,
                        mean(current < 500),
                        mean(current < 850),
                        signal,
                        signal * reach,
                        mean(near * align),
                        mean(align > 0.90),
                        mean(near * (align > 0.90)),
                        mean(closing),
                        mean(change),
                        mean(turn),
                        mean(near * closing),
                        mean(near * turn),
                        reach - reach.mean(1, keepdims=True),
                        reach == reach.max(1, keepdims=True),
                    ],
                    2,
                )
                if tag not in scores:
                    scores[tag] = np.zeros((n, 5, features.shape[2]))
                scores[tag][use] = features
                return reach

            w = distribution(report)
            support[use] = compute("map", w)
            compute("positive", distribution(report, positive=True))
            wrong = distribution(np.roll(report, 1, axis=1))
            compute("shift", wrong)
            for tag, mass in [("", w), ("swap", wrong)]:
                parts = route_features(scene, points, mass, now, pose[:, :, 12], tree, shortest, prev)
                for key, block in zip(["nav", "fwd", "rev"], parts, strict=True):
                    key = tag + key
                    if key not in scores:
                        scores[key] = np.zeros((n, 5, block.shape[2]))
                    scores[key][use] = block
            compute("short", distribution(report, 700))
            compute("wide", distribution(report, 1550))
            compute("uniform", np.full_like(w, 1 / w.shape[1]))
            delayed = t["pulse"][use][:, :, 8:][side, :, age]
            compute("old", distribution(delayed))
        del mesh, scene, tri, shortest, prev
    t["near"] = support
    return scores


def design(d, t, pooled):
    base, heard = direct(t, pooled)
    blocks = map_estimate(d, t)
    blocks.update(base=base, heard=heard, mirror=np.roll(blocks["map"], 1, axis=1))
    cols = {}
    offset = 0
    for name, v in blocks.items():
        cols[name] = np.arange(offset, offset + v.shape[2])
        offset += v.shape[2]
    fixed = np.r_[cols["base"], cols["heard"]]
    forms = dict(base=cols["base"], direct=fixed)
    for key in blocks:
        if key not in ("base", "heard"):
            forms[key] = np.r_[fixed, cols[key]]
    for tag in ("", "swap"):
        forms[tag + "nav"] = np.r_[forms["map"], cols[tag + "nav"]]
        for variant in ("fwd", "rev"):
            forms[tag + variant] = np.r_[forms[tag + "nav"], cols[tag + variant]]
    return np.concatenate(list(blocks.values()), 2).reshape(-1, offset) / 2, forms


def score(d, t, y, p):
    out = []
    r = t["r"]
    signal = t["signal"]
    cohort = dict(
        all=r >= 0,
        step=signal,
        shared=t["multi"],
        sole=signal & ~t["multi"],
        t=signal & (t["side"] == 0),
        ct=signal & (t["side"] == 1),
    )
    for scope, mask in cohort.items():
        k = np.flatnonzero(mask)
        ci = bootstrap(d, r[k])
        for task, actual in y.items():
            if task != "actor" and scope not in ["step", "all"]:
                continue
            truth = actual[k].astype(float)
            pred = {a: v[task][k] for a, v in p.items() if task in v}
            for a, b in [
                ("direct", "base"),
                ("map", "direct"),
                ("map", "uniform"),
                ("map", "shift"),
                ("map", "mirror"),
                ("map", "positive"),
                ("map", "old"),
                ("map", "short"),
                ("map", "wide"),
                ("nav", "map"),
                ("nav", "swapnav"),
                ("fwd", "nav"),
                ("fwd", "rev"),
                ("fwd", "swapfwd"),
                ("fwd", "direct"),
                ("rank_fwd", "rank_direct"),
                ("gate_fwd", "fwd"),
                ("gate_fwd", "gate_direct"),
                ("gate_fwd", "gate_swapfwd"),
                ("rank_fwd", "fwd"),
                ("rank_fwd", "rank_swapfwd"),
            ]:
                if a not in pred or b not in pred:
                    continue
                if task != "actor" and b not in ["base", "direct"]:
                    continue
                if scope not in ("all", "step") and b not in ["base", "direct", "shift"]:
                    continue
                for kind in ["brier", "hit"]:

                    def value(v, kind=kind, truth=truth):
                        if kind == "brier":
                            return ((v - truth) ** 2).sum(1)
                        tie = v == v.max(1, keepdims=True)
                        return (tie * truth).sum(1) / tie.sum(1)

                    val, ref = value(pred[a]), value(pred[b])
                    out.append(
                        dict(
                            kind=kind,
                            scope=scope,
                            task=task,
                            model=a,
                            ref=b,
                            n=len(k),
                            events=truth.sum(),
                            value=val.mean(),
                            baseline=ref.mean(),
                            **ci(ref - val if kind == "brier" else val - ref),
                        )
                    )
    return out


def run():
    d, t, y, pooled = sample()
    x, forms = design(d, t, pooled)
    labs = np.stack(list(y.values()), 2)
    print("fit", x.shape, flush=True)
    pred = fit(d, t["r"].repeat(5), x, labs.reshape(-1, len(y)), forms)
    p = {key: dict(zip(y, v.reshape(labs.shape).transpose(2, 0, 1), strict=True)) for key, v in pred.items()}
    rank(d, t, x, forms, y, p)
    gate(d, t, x, forms, y, p)
    out = score(d, t, y, p)
    calls(d, t, y, p, out)
    pd.DataFrame(out).to_csv(OUT / "xyliaview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
