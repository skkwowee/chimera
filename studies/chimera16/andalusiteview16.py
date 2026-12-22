"""Andalusite. Can a spectator anticipate an effective reply before it begins?
Development-only injury clock. All living teammates of the victim before
plant. Primary: first personal gun HP dealt before taking any, surviving
to two seconds or earlier round end, with at least 32 ticks before any
personal gunfire or gun HP. Score all candidates including earlier hits,
immediate shots, deaths and round ends. Data from Vesuvianite safe bank.
All/quiet compare team timing to ref, extra compares race contact to ref.
Positive gain means lower Brier except first (observed minus predicted)
and matched (difference in success rates). Injury measures added value
of the predicted counts of delayed successful helpers and gun losses
for round outcome. All inputs are for offline spectators only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from bayberrycue16 import graph
from camelliaview16 import first
from history16 import OUT
from rotateroute16 import bootstrap
from scipy.sparse.csgraph import dijkstra
from scipy.special import softmax
from seleniteview16 import roll
from sight16 import TriangleMesh, rtcore_scene
from startcover16 import clouds
from varisciteview16 import ridge
from vesuvianiteview16 import BANK, matrix, pulses, read, samples
from zirconoliteview16 import sightlines


def probes(nav, x, live):
    # Extend the Bayberry headings out to 340 units while requiring
    # a directed nav path <= 480 and a valid starting neighborhood.
    tree, adj = graph(nav)
    pos = x[live][:, :3]
    error, node = tree.query(pos)
    ids, inv = np.unique(node, return_inverse=True)
    route = dijkstra(adj, indices=ids, limit=480).astype("f")
    theta = np.arange(8) * np.pi / 4
    direction = np.c_[np.cos(theta), np.sin(theta), np.zeros(8)] * 340
    spot = np.repeat(pos[:, None], 9, axis=1)
    for h in range(0, len(pos), 256):
        use = np.arange(h, min(h + 256, len(pos)))
        i, j = np.where((route[inv[use]] + error[use, None] <= 480) & (error[use, None] <= 180))
        delta = tree.data[j] - pos[use[i]]
        loss = (delta**2).sum(1)[:, None] - 2 * (delta @ direction.T)
        best = np.zeros((len(use), 8))
        np.minimum.at(best, i, loss)
        r, v = np.where((loss == best[i]) & (loss < 0))
        spot[use[i[r]], v + 1] = tree.data[j[r]]
    out = np.zeros((*live.shape, 9, 3), "f")
    out[live] = spot
    return out


def horizon(d, t):
    root = Path.home() / ".awpy"
    x = t["x"][:, -1]
    use = np.flatnonzero(t["age"] == 0)
    frame = d.iloc[t["r"][use]].reset_index(drop=True).assign(seconds=t["seconds"][use])
    smoke = clouds(frame)
    keys = ("long", "back", "flat", "free")
    result = {key: np.zeros((len(x), 10, 10, 2), "f") for key in keys}
    for name, rows in frame.groupby("map").indices.items():
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for start in range(0, len(rows), 900):
            m = rows[start : start + 900]
            b = use[m]
            live = t["live"][b]
            spot = probes(root / "navs" / f"de_{name}.json", x[b], live)
            delta = spot - x[b, :, None, :3]
            velocity = x[b, :, :3] - t["x"][b, 1, :, :3]
            mag = np.linalg.norm(delta, axis=3)
            tilt = ((delta * velocity[:, :, None]).sum(3) / mag.clip(1) / 62.5).clip(-1, 1)
            still = 1.5 * (np.arange(9) == 0) - mag / 700
            weights = {
                k: softmax(still + factor * tilt, 2).astype("f") for k, factor in zip(keys, [2, -2, 0, 2], strict=True)
            }
            h, i, j = np.where(live[:, 5:, None] & live[:, None, :5])
            for p in range(0, len(h), 1200):
                q = slice(p, p + 1200)
                s = h[q]
                a = b[s]
                ct = i[q] + 5
                other = j[q]
                rays = sightlines(scene, smoke, m[s], spot[s, ct], spot[s, other], x[a, ct], x[a, other]).astype("f")
                for key, w in weights.items():
                    summary = np.einsum("mabh,ma,mb->mh", rays, w[s, ct], w[s, other])
                    result[key][a, ct, other] = summary[:, [0, 4] if key == "free" else [1, 2]]
                    result[key][a, other, ct] = summary[:, [0, 5] if key == "free" else [1, 3]]
        del mesh, scene, tri
    return result


def inputs(d, t, a, i, base, extra, signals):
    z = horizon(d, t)
    live = t["live"]
    mates = live & (np.arange(10) // 5 == t["v"][:, None] // 5) & (np.arange(10) != t["v"][:, None])
    peer = roll(mates)[a, i]
    v = t["v"][a]
    k = t["k"][a]
    row = np.arange(len(a))
    with np.load(BANK) as f:
        short = f["fresh"]
        here = f["here"]

    def digest(p, slot):
        line = p[a, slot, :, 0]
        aim = p[a, slot, :, 1]
        risk = p[a, :, slot, 1]
        shift = line - short[a, slot, :, 1]
        return (
            np.c_[
                line.max(1),
                line.sum(1) / 2,
                aim.max(1),
                risk.max(1),
                (aim - risk).max(1),
                (risk - aim).max(1),
                line[row, k],
                aim[row, k],
                risk[row, k],
                shift.max(1),
                shift[row, k],
                np.sort(line, axis=1)[:, -2],
            ]
            * 2
        )

    def group(slot):
        z = t["x"][a, -1]
        dist = np.linalg.norm(z[:, :, :3] - z[row, slot, None, :3], axis=2)
        ally = (
            (np.arange(10) // 5 == slot[:, None] // 5)
            & live[a]
            & (np.arange(10) != slot[:, None])
            & (np.arange(10) != v[:, None])
        )
        nearby = ally * np.exp(-dist / 650)

        def support(p):
            w = p[a, :, :, 1]
            aim = p[a, :, :, 2]
            available = (w * ally[:, :, None]).max(1)
            ready = (aim * ally[:, :, None]).max(1)
            return np.c_[
                available.max(1),
                ready.max(1),
                available[row, k],
                ready[row, k],
                (w[row, slot] * available).max(1),
                (aim[row, slot] * ready).max(1),
                (aim[row, v] * w[row, slot]).max(1),
                (aim[row, k, v] * w[row, slot, k]),
            ]

        turn = np.c_[
            np.linalg.norm(z[row, slot, :3] - t["x"][a, 1, slot, :3], axis=1) / 62.5,
            nearby.sum(1),
            nearby.max(1),
            (signals[a, :, :, 0].sum(2) * nearby).sum(1),
        ]
        return np.c_[turn, support(short), support(here)]

    current = np.c_[base, extra["turn"], extra["fresh"]]
    long = digest(z["long"], i)
    ally = group(i)
    all_x = np.c_[current, long, ally]
    # Interactions allow a short window to cancel an apparent late one.
    immediate = np.c_[here[a, i, :, 1].max(1), short[a, i, :, 1].max(1), signals[a, i, :, 0].sum(1).clip(0, 1)]
    duration = (long[:, :4, None] * immediate[:, None, :]).reshape(len(i), -1)
    yield "static", base
    yield "walk", np.c_[base, extra["walk"]]
    yield "short", current
    yield "reach", np.c_[current, long]
    yield "team", all_x
    yield "race", np.c_[all_x, duration]
    for key in ("flat", "back", "free"):
        yield key, np.c_[current, digest(z[key], i), ally]
    yield "peer", np.c_[current, digest(z["long"], peer), group(peer)]
    yield "prior", np.c_[base, extra["prior_turn"], extra["fresh"], long, ally]
    yield "wrong_turn", np.c_[base, extra["other_turn"], extra["fresh"], long, ally]
    yield (
        "no_sound",
        np.c_[base[:, :-20], extra["no_sound_weight"], extra["fresh"], long, ally[:, np.arange(ally.shape[1]) != 3]],
    )


def prepare():
    d, t = read()
    a, i, g, folds, y, times = samples(d, t)
    keep = t["age"][a] == 0
    a, i = a[keep], i[keep]
    y = {k: q[keep] for k, q in y.items()}
    times = {k: q[keep] for k, q in times.items()}
    sound, later = pulses(t)
    base, extra, masks, _ = matrix(t, a, i, sound)
    with np.load(OUT / "rhenitebank-local.npz") as f:
        victim = f["ten_death"][a, t["v"][a]]
    first_move = np.minimum(later[a, i], times["first"])
    y.update(
        guard=y["hit_live"] & (times["deal"] < victim), revenge=y["linked"] & (times["deal"] > victim) & y["hit_live"]
    )
    return d, t, a, i, g, folds, y, times, masks, first_move, inputs(d, t, a, i, base, extra, sound)


def fit(x, y, action, h, g, folds, full):
    # Every prediction is generated on all candidates in the test fold.
    # Conditional targets are fitted on realized training cases only.
    silent = action >= h
    keys = ["hit_live", "deal", "guard", "linked", "revenge", "success", "trade", "loss"]
    event = np.column_stack([y[k] for k in keys]).astype(float)
    joint = silent[:, None] * event
    N = len(keys)
    touch = y["deal"] | y["take"]
    signed = y["hit_live"].astype(float) - y["take"]
    target = np.c_[joint, event, silent, touch, signed * silent]
    ones = np.ones((len(g), 1))
    direct = ridge(x, target, g >= 0, g, folds, 65, True)
    hazard = ridge(x, np.c_[event, touch, signed], silent, g, folds, 65, True)
    ratio = ridge(ones, silent[:, None], y["hit_live"], g, folds, 1, True)
    if full:
        convert = ridge(x, silent[:, None], y["hit_live"], g, folds, 100, True)
        given = ridge(x, np.c_[y["hit_live"], y["deal"]], silent & touch, g, folds, 100, True)
    out = {}
    for split in folds:
        p = direct[split]
        gate = p[:, 2 * N].clip(0.005, 0.999)
        generic = p[:, N : 2 * N].clip(0.0001, 0.999)
        plain = p[:, :N].clip(0.0001, 0.999)
        after = hazard[split][:, :N].clip(0.0001, 0.999)
        value = dict(
            direct=plain,
            proxy=generic,
            timing=gate[:, None] * after,
            scaled=generic[:, 0] * ratio[split][:, 0],
            silence=gate,
            net=p[:, -1].clip(-1, 1),
            net_time=gate * hazard[split][:, -1].clip(-1, 1),
        )
        if full:
            value["delay"] = generic[:, 0] * convert[split][:, 0].clip(0.005, 0.995)
            p_contact = hazard[split][:, N].clip(0.001, 0.999)
            value["contact"] = gate * p_contact * given[split][:, 0].clip(0.005, 0.995)
        out[split] = value
    return out


def train(designs, y, action, g, folds):
    parts = {h: {s: {} for s in folds} for h in (32, 64)}
    for name, x in designs:
        main = name in ("static", "short", "team", "race")
        use = folds if main else {"strict": folds["strict"]}
        for h, results in parts.items():
            p = fit(x, y, action, h, g, use, main)
            for s, val in p.items():
                results[s][name] = val
        if name == "team":
            team_x = x
        print(name, flush=True)
    return parts, team_x


def main():
    d, t, a, i, g, folds, y, times, masks, action, designs = prepare()
    scores, team_x = train(designs, y, action, g[a], folds)
    rows = price(d, t, a, g, folds, y, action, scores, team_x)
    report(d, t, a, i, y, times, masks, action, scores, rows)


def price(d, t, a, g, folds, y, action, scores, team_x):
    # Train a value model with observed training counts. Replace counts
    # by their expectations from the SAME training split at inference.
    u, idx, link = np.unique(a, return_index=True, return_inverse=True)

    def sums(z):
        o = np.zeros((len(u), z.shape[1]))
        np.add.at(o, link, z)
        return o

    won = y["win"][idx].astype(float)
    assert (won[link] == y["win"]).all()
    live = t["live"][u]
    side = np.arange(10) // 5 == t["v"][u, None] // 5
    x = np.c_[np.ones(len(u)), side[:, 0], (live & side).sum(1), (live & ~side).sum(1), sums(team_x[:, 1:]) / 3]
    ci = bootstrap(d, t["r"][u])
    rows = []
    group = g[u]
    direct = ridge(x, won[:, None], u >= 0, group, folds, 65, True)
    for h in scores:
        events = sums(np.c_[y["hit_live"], y["loss"]] * (action >= h)[:, None])
        aug = np.c_[x, 4 * events]
        reg = np.eye(aug.shape[1]) * 65
        reg[0, 0] = 0
        for split, parts in folds.items():
            values = sums(scores[h][split]["team"]["timing"][:, [0, 7]])
            pred = np.zeros(len(u))
            for tr, te in parts:
                fit = tr[group]
                test = te[group]
                X = aug[fit]
                w = np.linalg.solve(X.T @ X + reg, X.T @ won[fit])
                pred[test] = np.c_[x[test], 4 * values[test]] @ w
            pred = pred.clip(0, 1)
            base = (direct[split][:, 0].clip(0, 1) - won) ** 2
            err = (pred - won) ** 2
            rows.append(
                dict(
                    split=split,
                    h=h,
                    scope="injury",
                    target="win",
                    ref="team_direct",
                    n=len(u),
                    brier=err.mean(),
                    base=base.mean(),
                    pred=pred.mean(),
                    rate=won.mean(),
                    **ci(base - err),
                )
            )
    return rows


def report(d, t, a, i, y, times, masks, action, scores, rows):
    keys = ["hit_live", "deal", "guard", "linked", "revenge", "success", "trade", "loss"]
    r = t["r"][a]
    tick = t["tick"][a]

    def fetch(pred, kind, j):
        return pred[kind] if pred[kind].ndim == 1 else pred[kind][:, j]

    def label(name, lead):
        if name == "net":
            return (y["hit_live"].astype(float) - y["take"]) * lead
        if name == "silence":
            return lead
        return y[name] & lead

    for h, parts in scores.items():
        silent = action >= h
        for split, out in parts.items():
            for scope in ("all", "quiet"):
                mask = masks[scope]
                ci = bootstrap(d, r[mask])
                for key in (*keys, "net", "silence"):
                    if key != "hit_live" and (scope != "all" or split != "strict"):
                        continue
                    target = label(key, silent)[mask]
                    j = keys.index(key) if key in keys else 0
                    best = "net_time" if key == "net" else ("silence" if key == "silence" else "timing")
                    p = fetch(out["team"], best, j)[mask]
                    loss = (target - p) ** 2
                    for name, model in out.items():
                        if name != "team" and key != "hit_live" and name not in ("static", "short"):
                            continue
                        if scope == "quiet" and name not in ("static", "short", "team", "race"):
                            continue
                        for kind in model:
                            if name != "team" and kind != best:
                                continue
                            if key == "silence" and kind != "silence":
                                continue
                            if key == "net" and kind not in ("net", "net_time"):
                                continue
                            if key in keys and kind not in ("direct", "timing", "proxy", "scaled", "contact", "delay"):
                                continue
                            if key != "hit_live" and kind not in ("timing", "direct", "net", "silence"):
                                continue
                            q = fetch(model, kind, j)[mask]
                            err = (q - target) ** 2
                            rows.append(
                                dict(
                                    split=split,
                                    h=h,
                                    scope=scope,
                                    target=key,
                                    ref=name + "_" + kind,
                                    n=mask.sum(),
                                    rate=target.mean(),
                                    pred=p.mean(),
                                    base=err.mean(),
                                    brier=loss.mean(),
                                    **ci(err - loss),
                                )
                            )
            for name, kind in (
                ("team", "timing"),
                ("team", "direct"),
                ("team", "proxy"),
                ("team", "scaled"),
                ("team", "contact"),
                ("short", "timing"),
                ("static", "timing"),
                ("race", "timing"),
            ):
                if split != "strict" and (name, kind) != ("team", "timing"):
                    continue
                p = fetch(out[name], kind, 0)
                target = y["hit_live"] & silent
                for cut in (0.08, 0.12, 0.18, 0.25):
                    use = masks["quiet"] & (p >= cut)
                    ids = first(r, tick, p, use)
                    if not len(ids):
                        continue
                    hit = target[ids]
                    wait = times["deal"][ids][hit]
                    rows.append(
                        dict(
                            split=split,
                            h=h,
                            scope="first",
                            target="hit_live",
                            ref=name + "_" + kind,
                            n=len(ids),
                            cut=cut,
                            rate=hit.mean(),
                            pred=p[ids].mean(),
                            hits=hit.sum(),
                            late=(action[ids][hit] >= 64).sum(),
                            lead=np.median(wait) / 64 if len(wait) else np.nan,
                            too_soon=(~silent[ids]).sum(),
                            no_action=(action[ids] > 128).sum(),
                            guard=y["guard"][ids][hit].sum(),
                            linked=y["linked"][ids][hit].sum(),
                            reply=y["revenge"][ids][hit].sum(),
                            kill=y["success"][ids][hit].sum(),
                            trade=y["trade"][ids][hit].sum(),
                            wins=y["win"][ids][hit].sum(),
                            win_rate=y["win"][ids].mean(),
                            **bootstrap(d, r[ids])(hit - p[ids]),
                        )
                    )
                    if split == "strict" and name == "team" and kind == "timing" and cut == 0.12:
                        for m in (hit & y["guard"][ids], hit & y["trade"][ids], ~hit):
                            if m.any():
                                q = ids[m]
                                b = q[p[q].argmax()]
                                j = a[b]
                                v = d.iloc[r[b]]
                                print(
                                    "example",
                                    h,
                                    v.event,
                                    v.pair,
                                    v["map"],
                                    v["round"],
                                    tick[b],
                                    t["v"][j] + 1,
                                    t["k"][j] + 1,
                                    i[b] + 1,
                                    round(p[b], 3),
                                    action[b],
                                    times["deal"][b],
                                    times["take"][b],
                                    times["success"][b],
                                    y["trade"][b],
                                    y["win"][b],
                                )
            bench = out["race"]["contact"]
            truth = y["hit_live"] & silent
            ci = bootstrap(d, r)
            loss = (truth - bench) ** 2
            for name, kind in (
                ("race", "direct"),
                ("race", "timing"),
                ("team", "contact"),
                ("short", "contact"),
                ("static", "contact"),
            ):
                q = fetch(out[name], kind, 0)
                err = (q - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        h=h,
                        scope="extra",
                        target="hit_live",
                        ref=name + "_" + kind,
                        n=len(r),
                        rate=truth.mean(),
                        pred=bench.mean(),
                        base=err.mean(),
                        brier=loss.mean(),
                        **ci(err - loss),
                    )
                )
            # Same-clock, competing candidates only. All policies select
            # from the same injury, chosen without reference to its label.
            allowed = masks["quiet"]
            count = np.bincount(a[allowed], minlength=len(t["r"]))
            use = allowed & (count[a] >= 2)
            for cut in (0, 0.1, 0.15):
                ids = first(r, tick, bench, use & (bench >= cut))
                if not len(ids):
                    continue
                hit = truth[ids]
                for name, kind in (("race", "proxy"), ("race", "direct"), ("team", "timing"), ("static", "contact")):
                    score = fetch(out[name], kind, 0)
                    choice = np.full(len(t["r"]), -1)
                    pool = np.flatnonzero(use)
                    choice[a[pool[np.argsort(score[pool], kind="stable")]]] = pool[
                        np.argsort(score[pool], kind="stable")
                    ]
                    other = choice[a[ids]]
                    assert (other >= 0).all() and np.array_equal(a[other], a[ids])
                    delta = hit.astype(float) - truth[other]
                    rows.append(
                        dict(
                            split=split,
                            h=h,
                            scope="matched",
                            target="hit_live",
                            ref=name + "_" + kind,
                            cut=cut,
                            n=len(ids),
                            pred=bench[ids].mean(),
                            rate=hit.mean(),
                            hits=hit.sum(),
                            other_hits=truth[other].sum(),
                            changed=(ids != other).sum(),
                            **bootstrap(d, r[ids])(delta),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "andalusiteview.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
