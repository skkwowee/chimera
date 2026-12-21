"""C4 retrieval at carrier death, development only.

Death creates a new decision point. Compare the original marker and
combat features with an approximate projected pickup point, directed
detour and defender lines along a hypothetical retrieval path. Neither
the object nor actual subsequent player paths enter the forecast.
All qualifying drops enter, including short rounds without a pickup.
Fit and evaluate by excluding both teams, event and map together.
Intervals resample series with held predictions fixed. Development folds only.

Clock extends recoverrace combat with the lean-clock deadline, race and
travel-budget proxies at the last living carrier pose. Forward and reverse
markers use 120 units along yaw, clipped five units before a mesh hit.
The estimate is motivated by earlier exploratory recoveraim diagnostics.
Line measures straight player distances, landing uses directed navigation.
Core_line adds count of live CTs with smoke-adjusted lines to projected
torso height at the marker. These are static geometric opportunities, not
perception. Intercept adds a linear half-second C4 sweep and projects
teammate motion. Still uses the same sweep with frozen teammates.
Full adds nav detour, progress, exposure, facing and readiness to landing.
Alerts use first threshold crossing per round. Later2 and later5 include
only pickups after tick 32 as hits, earlier ones remain in the denominator.
Branch separates half-second pickups from later retrievals. The value
model averages over scenario-specific plant and win estimates, with
the recovery category observed only on training drops. No pickup
precludes planting but still permits winning by elimination.
All intervals are exploratory and unadjusted for multiple tests.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from exactbridge16 import partners
from gapradar16 import sites
from history16 import OUT, development, load_forecasts
from pairpaths16 import graph
from recoverrace16 import design, labels
from recovervalue16 import timeline
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from social16 import peer_index
from startcover16 import bootstrap, clouds, obscured


def samples(start, end, path, start_node, pred, points):
    # Traverse the directed predecessor tree, falling back to a straight segment.
    chain = [start]
    if path:
        node = start_node
        for _ in range(len(points)):
            node = pred[node]
            if node < 0:
                break
            chain.append(points[node])
    chain.append(end)
    chain = np.asarray(chain)
    length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(chain, axis=0), axis=1))]
    return length, chain


def at(sample, distances):
    length, chain = sample
    return np.array([np.interp(distances, length, col) for col in chain.T]).T


def intercept(x, mark, target, live):
    # Probe near collisions between teammates and the object over 0.5 s.
    # Constant velocities and a straight segment, never future coordinates.
    t = np.linspace(0.125, 1, 8)
    bomb = mark[:, None, :] + t[None, :, None] * (target - mark)[:, None, :]
    delta = x[:, -1, :5, :3] - x[:, 1, :5, :3]
    delta[x[:, 1, :5, 5] <= 0] = 0
    delta /= np.maximum(1, np.linalg.norm(delta, axis=2, keepdims=True) / 125.0)
    swap = delta[np.arange(len(x))[:, None], peer_index(live)[:, :5]]

    def distances(vel):
        player = x[:, -1, :5, None, :3] + vel[:, :, None, :] * t[None, None, :, None]
        gap = np.linalg.norm(player - bomb[:, None], axis=3)
        gap = np.where(live[:, :5, None], gap, np.inf)
        approach = gap.min((1, 2))
        hold = gap[:, :, -1].min(1)
        return np.c_[np.exp(-approach / 65), np.exp(-hold / 65), np.exp(-hold / 250)]

    return dict(
        intercept=distances(delta), retreat=distances(-delta), still=distances(delta * 0), other=distances(swap)
    )


def project(d, r, live):
    with np.load(OUT / "recovergrid-local.npz") as z:
        who, x, clock = z["who"], z["x"], z["clock"]
    with np.load(OUT / "recoverfield-local.npz") as z:
        visible = (z["wall"] & ~z["smoke"]) & live[:, None, :] & live[:, :, None]
        threat = (visible * np.exp(-z["angle"] / 24))[:, :5, 5:].max(1)
    row = np.arange(len(r))
    p = x[row, -2, who]
    now = x[:, -1]
    pos = now[:, :, :3]
    peer = peer_index(live)
    fog = clouds(d.iloc[r].assign(seconds=clock).reset_index(drop=True))
    root = Path.home() / ".awpy"
    info = json.loads((root / "maps/map-data.json").read_text())
    store = {}
    for name, idx in d.iloc[r].groupby("map").indices.items():
        a = np.arange(len(idx))
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        err, node = tree.query(pos[idx])
        roots = np.concatenate(list(sites(name, tree.data, info["de_" + name])))
        site, exit_pred, source = dijkstra(adj.T, indices=roots, min_only=True, return_predecessors=True)
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        mark = p[idx, :3].copy()
        alive = live[idx]
        eye = pos[idx, 5:].copy()
        eye[:, :, 2] += 64 - 18 * now[idx, 5:, 11]
        for key, sign in [("forward", 1), ("backward", -1), ("origin", 0)]:
            yaw = np.deg2rad(p[idx, 3])
            vec = np.c_[np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)] * (1 if sign >= 0 else -1)
            start = mark.copy()
            start[:, 2] += 42 - 12 * p[idx, 11]
            room = scene.run(start, vec, query="DISTANCE")
            target = mark + vec * np.clip(room[:, None] - 5, 0, 120) * abs(sign)
            gap, end = tree.query(target)
            u, inv = np.unique(end, return_inverse=True)
            nav, pred = dijkstra(adj.T, indices=u, return_predecessors=True)
            cost = nav[inv[:, None], node]
            line = np.linalg.norm(pos[idx] - target[:, None], axis=-1)
            ok = np.isfinite(cost) & (err < 180) & (gap[:, None] < 180)
            route = np.where(ok, np.maximum(line, cost), line)
            near = np.where(alive, route, np.inf)
            helper = near[:, :5].argmin(1)
            retrieve = near[a, helper]
            guard = near[:, 5:].min(1)
            walk = np.linalg.norm(x[idx, 1, :, :3] - target[:, None], axis=-1) - line
            rush = np.where(x[idx, 1, :, 5] > 0, (walk / 125).clip(-1, 1), 0)
            closest = np.exp(-route / 320) * alive
            extra = np.where(np.isfinite(site[end]), site[end], 1800.0)
            direct = site[node[a, helper]]
            detour = np.where(np.isfinite(direct), np.maximum(0, retrieve + extra - direct), retrieve)
            budget = 115 - clock[idx] - 3.2 - (retrieve + extra) / 220
            # Candidate routes are approximations. Missing nav connections use direct lines.
            paths = []
            for t, h in enumerate(helper):
                approach = samples(pos[idx[t], h], target[t], ok[t, h], node[t, h], pred[inv[t]], tree.data)
                begins = at(approach, approach[0][-1] * np.linspace(0, 1, 6))
                home = end[t]
                if source[home] >= 0 and gap[t] < 180:
                    exitpath = samples(target[t], tree.data[source[home]], True, home, exit_pred, tree.data)
                    ends = at(exitpath, [120, 240])
                else:
                    ends = np.repeat(target[t : t + 1], 2, axis=0)
                paths.append(np.concatenate([begins, ends]))
            torso = np.array(paths)
            torso[:, :, 2] += 46
            b, c, t = np.nonzero(np.broadcast_to(alive[:, 5:, None], (len(idx), 5, 8)))
            s = eye[b, c]
            aim = torso[b, t]
            ray = clear(scene, s, aim) & ~obscured(fog, idx[b], s, aim)
            angle = np.rad2deg(np.arctan2(*(aim - s)[:, [1, 0]].T))

            def exposure(slot, idx=idx, b=b, c=c, t=t, angle=angle, ray=ray):
                diff = np.abs((now[idx[b], slot, 3] - angle + 180) % 360 - 180)
                ready = (now[idx[b], slot, 8] > 0) & (now[idx[b], slot, 9] == 0)
                danger = np.zeros((len(idx), 5, 8))
                danger[b, c, t] = ray * (0.25 + 0.75 * np.exp(-diff / 22)) * (0.5 + 0.5 * ready)
                peak = danger.max(1)
                return np.c_[
                    peak[:, 0], peak[:, 1:5].mean(1), peak[:, 5], peak[:, 6:].mean(1), danger[:, :, :6].mean(2).max(1)
                ]

            wall = np.zeros((len(idx), 5, 8))
            wall[b, c, t] = ray
            watch = wall.sum(1)
            # Frozen CTs can contest even if looking elsewhere. Separate those
            # already exposed to a surviving T, plus T sight of the marker.
            sb, sc = np.where(alive[:, :5])
            start = pos[idx[sb], sc].copy()
            start[:, 2] += 64 - 18 * now[idx[sb], sc, 11]
            end_point = torso[sb, 5]
            seen = np.zeros((len(idx), 5))
            seen[sb, sc] = clear(scene, start, end_point) & ~obscured(fog, idx[sb], start, end_point)
            occupied = wall[:, :, 5]
            safe = 1 - threat[idx]
            ct_health = now[idx, 5:, 5] / 100

            def contest(safe, occupied=occupied, wall=wall, ct_health=ct_health):
                unopposed = safe * (0.25 + 0.75 * ct_health)
                return np.c_[(unopposed * occupied).sum(1), (unopposed * wall[:, :, 1:5].mean(2)).sum(1)]

            line_t = np.where(alive[:, :5], line[:, :5], np.inf).min(1)
            line_ct = np.where(alive[:, 5:], line[:, 5:], np.inf).min(1)
            features = dict(
                direct=np.c_[
                    np.exp(-line_t / 180),
                    np.exp(-line_t / 650),
                    np.exp(-line_ct / 320),
                    (np.exp(-line[:, :5] / 320) * alive[:, :5]).sum(1),
                    (np.exp(-line[:, 5:] / 320) * alive[:, 5:]).sum(1),
                ],
                marker=np.c_[watch[:, 5], seen.sum(1), seen[a, helper]],
                tcover=np.c_[seen.sum(1), seen[a, helper]],
                contest=contest(safe),
                oppose=contest(safe[a[:, None], peer[idx, 5:] - 5]),
                budget=np.c_[
                    np.tanh((guard - retrieve) / 600),
                    expit(-budget / 2),
                    np.exp(-(115 - clock[idx]).clip(0) / 30) * ((retrieve + extra) / 3000).clip(0, 2),
                ],
                location=np.c_[
                    np.exp(-retrieve / 180),
                    np.exp(-retrieve / 650),
                    np.exp(-guard / 320),
                    closest[:, :5].sum(1),
                    closest[:, 5:].sum(1),
                ],
                travel=np.c_[
                    np.tanh((guard - retrieve) / 450),
                    np.exp(-detour / 600),
                    expit(budget / 3),
                    rush[a, helper],
                    (rush[:, 5:] * closest[:, 5:]).sum(1),
                ],
                walls=np.c_[watch[:, 0], watch[:, 1:5].mean(1), watch[:, 5], watch[:, 6:].mean(1)],
                focus=exposure(c + 5),
                rotated=exposure(peer[idx[b], c + 5]),
                flags=np.c_[
                    ok[a, helper],
                    watch[:, 5] > 0,
                    watch[:, 1:5].max(1) > 0,
                    retrieve,
                    guard,
                    detour,
                    budget,
                    helper,
                    np.linalg.norm(target - mark, axis=1),
                ],
            )
            if key == "forward":
                features.update(intercept(x[idx], mark, target, alive))
            for label, value in features.items():
                store.setdefault((key, label), np.zeros((len(r), value.shape[1])))[idx] = value
        del mesh, scene, tri
    assert all(np.isfinite(v).all() for v in store.values())
    return store


def predict(features, outcomes, groups):
    # Unit-standardized logistic regression, C=0.04 (same as recoverrace16).
    # Solve the outcome columns together, no sharing of labels or coefficients.
    pred = np.full(outcomes.shape, np.nan)
    for tr, te in groups:
        f = features[tr]
        a = (features - f.mean(0)) / f.std(0).clip(min=1.0e-7)
        a = np.c_[np.ones(len(a)), a]
        inputs = a[tr]
        y = outcomes[tr]
        reg = np.diag([0] + [25.0] * (a.shape[1] - 1))
        coef = np.zeros((a.shape[1], outcomes.shape[1]))
        for _ in range(24):
            prob = expit(inputs @ coef)
            grad = inputs.T @ (prob - y) + reg @ coef
            if abs(grad).max() < 1e-6:
                break
            h = inputs.T @ ((prob * (1 - prob)).T[:, :, None] * inputs[None]) + reg
            coef -= np.linalg.solve(h, grad.T[:, :, None])[:, :, 0].T
        else:
            raise AssertionError("logistic regression failed to converge")
        assert np.isnan(pred[te]).all()
        pred[te] = expit(a[te] @ coef)
    assert np.isfinite(pred).all()
    return pred


def branches(models, preds, targets, groups):
    # Factor out the near-instant pickup before testing contestable retrieval.
    # Only the training mask changes. Retain all negatives including early endings.
    fast = preds["still"][:, list(targets).index("immediate")]
    kept = ~targets["immediate"]
    keys = ["pick2", "pick5", "ever"]
    after = predict(
        models["core_line"], np.column_stack([targets[k] for k in keys]), [(tr & kept, te) for tr, te in groups]
    )
    marginal = (1 - fast[:, None]) * after
    # For downstream averaging the cumulative forecast must be nondecreasing.
    marginal = np.maximum.accumulate(marginal, axis=1)
    result = np.full_like(preds["still"], np.nan)
    for j, k in enumerate(keys):
        result[:, list(targets).index(k)] = fast + marginal[:, j]
        if k != "ever":
            result[:, list(targets).index(k.replace("pick", "later"))] = marginal[:, j]
    return result


def values(models, preds, targets, groups):
    # Estimate the values of four potential outcomes: immediate, 0.5..5s,
    # later than 5s, or no recovery. Learn each link on training drops only.
    def col(name, key):
        return preds[name][:, list(targets).index(key)]

    trues = np.column_stack([targets[k] for k in ["immediate", "later5", "late"]])
    bins = np.c_[trues, ~trues.any(1)]
    assert (bins.sum(1) == 1).all()
    N = len(bins)
    outcome = ["plant20", "plant", "win"]
    y = np.column_stack([targets[k] for k in outcome])
    data = np.c_[np.repeat(models["clock"], 4, axis=0), np.tile(np.eye(4)[:, :3], (N, 1))]
    masks = [(np.repeat(tr, 4) & bins.ravel(), np.repeat(te, 4)) for tr, te in groups]
    scenarios = predict(data, np.repeat(y, 4, axis=0), masks).reshape(N, 4, 3)
    scenarios[:, 3, :2] = 0.0
    result = {}
    for label, base, name in [("via_clock", "clock", "clock"), ("via_drop", "still", "branch")]:
        cum = np.maximum.accumulate(
            np.c_[np.zeros(N), col(base, "immediate"), col(name, "pick5"), col(name, "ever"), np.ones(N)], axis=1
        )
        probs = np.diff(cum, axis=1)
        result[label] = np.full_like(preds["clock"], np.nan)
        result[label][:, [list(targets).index(k) for k in outcome]] = np.einsum("ij,ijk->ik", probs, scenarios)
    return result


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, live, scope, _ = design()
    assert ((np.diff(r) > 0) | ((np.diff(r) == 0) & (np.diff(tick) > 0))).all()
    wait, picker = labels()
    delay, win = timeline(d, r)
    targets = dict(
        later2=(wait > 32) & (wait <= 128),
        immediate=(wait > 0) & (wait <= 32),
        later5=(wait > 32) & (wait <= 320),
        late=(wait > 320),
        pick2=(wait > 0) & (wait <= 128),
        pick5=(wait > 0) & (wait <= 320),
        ever=wait > 0,
        plant20=delay <= 1280,
        plant=np.isfinite(delay),
        win=win,
    )
    y = np.column_stack(list(targets.values())).astype(float)
    groups = list(partners(d, r, n, "both", True))
    f = project(d, r, live)
    base = np.c_[scope["combat"], f["origin", "budget"]]
    forward = f["forward", "location"]
    retrieval = np.c_[base, forward, f["forward", "travel"]]

    def candidate(key, pose="focus"):
        return np.c_[base, f[key, "location"], f[key, "travel"], f[key, "walls"], f[key, pose]]

    models = dict(
        combat=scope["combat"],
        clock=base,
        landing=np.c_[base, forward],
        travel=retrieval,
        walls=np.c_[retrieval, f["forward", "walls"]],
        full=candidate("forward"),
        origin=candidate("origin"),
        reverse=candidate("backward"),
        wrong=candidate("forward", "rotated"),
    )
    line = np.c_[base, f["forward", "direct"]]
    entry = np.c_[base, forward, f["forward", "marker"]]
    path = np.c_[base, forward, f["forward", "walls"], f["forward", "tcover"]]
    models.update(
        line=line,
        entry=entry,
        path=path,
        defend=np.c_[path, f["forward", "contest"]],
        swap=np.c_[path, f["forward", "oppose"]],
        core_ray=np.c_[base, forward, f["forward", "walls"][:, 2]],
        core_line=np.c_[line, f["forward", "walls"][:, 2]],
    )
    for label in ["intercept", "retreat", "still", "other"]:
        models[label] = np.c_[models["core_line"], f["forward", label]]
    models["line_reverse"] = np.c_[base, f["backward", "direct"]]
    models["line_origin"] = np.c_[base, f["origin", "direct"]]
    preds = {name: predict(value, y, groups) for name, value in models.items()}
    preds["branch"] = branches(models, preds, targets, groups)
    preds.update(values(models, preds, targets, groups))
    rows = []
    first = np.zeros(len(r), bool)
    first[np.unique(r, return_index=True)[1]] = True
    allrows = np.ones(len(r), bool)
    flags = f["forward", "flags"]
    for split, m in [("all", allrows), ("core", r < n), ("extra", r >= n), ("first", first)]:
        compare = bootstrap(d.series.to_numpy()[r[m]])
        for model, ref in [
            ("via_drop", "via_clock"),
            ("via_drop", "clock"),
            ("via_drop", "still"),
            ("branch", "still"),
            ("branch", "clock"),
            ("still", "core_line"),
            ("still", "clock"),
            ("intercept", "core_line"),
            ("intercept", "retreat"),
            ("intercept", "still"),
            ("intercept", "other"),
            ("intercept", "clock"),
            ("core_line", "clock"),
            ("line", "line_reverse"),
            ("line", "line_origin"),
            ("line", "clock"),
            ("landing", "line"),
            ("core_line", "line"),
            ("core_ray", "landing"),
            ("entry", "core_ray"),
            ("path", "entry"),
            ("defend", "path"),
            ("defend", "swap"),
            ("clock", "combat"),
            ("landing", "clock"),
            ("travel", "landing"),
            ("walls", "travel"),
            ("full", "walls"),
            ("full", "clock"),
            ("full", "travel"),
            ("full", "origin"),
            ("full", "reverse"),
            ("full", "wrong"),
        ]:
            if split != "all" and (model, ref) not in (
                ("via_drop", "clock"),
                ("branch", "clock"),
                ("intercept", "clock"),
                ("full", "clock"),
                ("core_line", "line"),
                ("core_line", "clock"),
                ("intercept", "core_line"),
                ("intercept", "still"),
            ):
                continue
            for j, key in enumerate(targets):
                if model == "branch" and key not in ("later2", "later5", "pick2", "pick5", "ever"):
                    continue
                if model == "via_drop" and key not in ("plant20", "plant", "win"):
                    continue
                score = preds[model][m, j]
                truth = y[m, j]
                err = (score - truth) ** 2
                diff = (preds[ref][m, j] - truth) ** 2 - err
                rows.append(
                    dict(
                        split=split,
                        target=key,
                        model=model,
                        ref=ref,
                        n=m.sum(),
                        count=int(truth.sum()),
                        mean=score.mean(),
                        brier=err.mean(),
                        **compare(diff),
                    )
                )
    for model in ["clock", "full", "core_line", "intercept", "branch", "still"]:
        for j, key in enumerate(targets):
            if key not in ("pick2", "pick5", "later2", "later5"):
                continue
            for threshold in [0.3, 0.5]:
                mask = preds[model][:, j] >= threshold
                called = np.flatnonzero(mask)
                mask[:] = False
                mask[called[np.unique(r[called], return_index=True)[1]]] = True
                correct = mask & targets[key]
                lag = wait
                if not mask.any():
                    continue
                rows.append(
                    dict(
                        split="alert",
                        target=key,
                        model=model,
                        ref=str(threshold),
                        n=mask.sum(),
                        count=correct.sum(),
                        mean=preds[model][mask, j].mean(),
                        median_lead=np.median(lag[correct]) / 64 if correct.any() else np.nan,
                        lead1=(correct & (lag >= 64)).sum(),
                        lead_half=(correct & (lag > 32)).sum(),
                    )
                )
    for label, m in dict(all=allrows, near=flags[:, 3] < 450, far=flags[:, 3] >= 450).items():
        for guarded in [0, 1]:
            a = m & (flags[:, 1] == guarded)
            rows.append(
                dict(
                    split="coverage",
                    model=label,
                    ref=str(guarded),
                    n=a.sum(),
                    nav=flags[a, 0].sum(),
                    approach=flags[a, 2].sum(),
                    pick5=targets["pick5"][a].mean(),
                    plant=targets["plant"][a].mean(),
                    win=win[a].mean(),
                    helper_correct=(picker[a] == flags[a, 7]).sum(),
                    picked=(picker[a] >= 0).sum(),
                    distance=np.median(flags[a, 3]),
                    detour=np.median(flags[a, 5]),
                    shift=np.median(flags[a, 8]),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "breachdrop.csv", index=False, float_format="%.8f")
    print(
        table.loc[
            (table.split == "all") & table.model.isin(["branch", "via_drop"]),
            ["target", "model", "ref", "brier", "gain", "low", "high"],
        ]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
