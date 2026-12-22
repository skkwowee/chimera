"""Tupelo. Reachable firing opportunities at one to two seconds.

Development only. Fixed primary: strict held Brier for a different living
ally of the victim killing the shooter 64..128 ticks after a preplant
firearm hit. Retain all 13,875 Salal episodes including instant victim
deaths and short rounds. Earlier responses are misses. Compare Route to
Salal Motion with identical direct logistic fits. No later position,
intervening kill, smoke change or future duration enters at inference.

Take every living helper. Connect them to the nearest navigation center
within 180 units in three dimensions. Travel cost is the distance to
that center plus the length of the directed shortest center-path.
For every center reached within 400 distance units, test sight from
that helper's crouch-adjusted eye height to either the attacker's head
or torso, masking ellipsoid smoke along the torso segment. Hold shooter,
stance, aim and smoke fixed. Keep the earliest clear center and discounted
alignment, including the helper's current position. Center costs and
heading choices approximate opportunities. They cannot establish walkable
paths, timing, attention, intent or the causal effect of a peek.

Include first open center distance, presence in three distance bands,
reachable fraction weighted by exp(-distance/225), alignment and the
current movement vector projected onto each candidate direction.
Combine them with readiness and distance to the victim, using peaks
and totals across living helpers. Motion is the Salal baseline including
its clipped short projection. Static omits that projection. Heading is
Salal Trajectory (Motion with heading controls). Stationary adds the
direction-free route probes to Static. Flat adds them to Motion.
Reverse negates movement only in the route probes. Wrong cycles added
route values among living helpers while preserving each one's readiness
and current proximity. This leaves unweighted peaks unchanged. Shortcut
uses direct spatial distance without checking travel feasibility. Wall_free
ignores all shot obstructions but retains directed travel costs.

Survive estimates whether the shooter lives through +63 and the round
reaches +64, then multiplies by conditional delayed kill probability. A
separate Line variant learns an additional intermediate event. Given
survival, can a living helper draw a geometric line at +48 to the shooter?
Use the last sampled pose before +64 to form this label. Fit the final
conditional model on both values and marginalize at prediction time.
The Line task scores the joint intermediate event of that line and
survival. Only observed training branches supply supervision, and all
held rows are scored. These timing comparisons are exploratory.
Logistic models use ridge 80 and training-only feature standardization
clipped at six standard deviations. Calibration error uses 20 bins.

Calls are the first qualifying alert per round, choosing higher scores
on a tied clock. Early includes responses at +1..63. Trade requires
the shooter to kill the victim first. Fatal counts an initial lethal hit.
Lead is measured in seconds on correct calls. Distance rows count the
shortest clear route per injury. Their gain is observed frequency minus
the Motion estimate. The 500-unit sentinel for missing routes means no
tested firing center through 400 units. This estimate does not rule out
an actual shot from another location.

All clocks use one vote each and injuries can overlap. Strict excludes
teams, map and event. Other development panels overlap. Positive gains
lower Brier and uncertainty resamples whole series at fixed predictions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from pairpaths16 import graph
from quincecue16 import odds
from salalcue16 import OUT, events, features, geometry, read
from scipy.sparse.csgraph import dijkstra
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from teakcue16 import stats

LIMIT = 400


def pack(z):
    x = z["x"][:, -1]
    ally = z["ally"]
    smoke = clouds(z["frame"])
    memo = {k: np.zeros((*ally.shape, 7), "f") for k in ("route", "direct", "naive")}
    for k in memo:
        memo[k][:, :, 0] = 500.0
    for name, idx in z["frame"].groupby("map").indices.items():
        root = Path.home() / ".awpy"
        tree, adj = graph(root / "navs" / f"de_{name}.json")
        tri = np.fromfile(root / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        rr, a = np.where(ally[idx])
        row = idx[rr]
        loc = x[row, a, :3]
        gap, node = tree.query(loc)
        unique, inverse = np.unique(node, return_inverse=True)
        cost = dijkstra(adj, indices=unique, limit=LIMIT).astype("f")
        centers = tree.data.astype("f")
        for start in range(0, len(row), 1024):
            sel = np.arange(start, min(start + 1024, len(row)))
            delta = centers[None, :, :] - loc[sel, None, :]
            sq = np.einsum("ijk,ijk->ij", delta, delta)
            # Always include the actual helper location at zero cost.
            h, t = np.where(sq <= LIMIT**2)
            distance = np.r_[np.sqrt(sq[h, t]), np.zeros(len(sel))]
            length = cost[inverse[sel[h]], t] + gap[sel[h]]
            length[gap[sel[h]] > 180] = np.inf
            length = np.r_[length, np.zeros(len(sel))]
            assert (length + 0.01 >= distance).all()
            spot = np.vstack([centers[t], loc[sel]])
            h = np.r_[h, np.arange(len(sel))]
            r = row[sel[h]]
            actor = a[sel[h]]
            threat = z["i"][r]
            pos = spot.copy()
            pos[:, 2] += 64 - 18 * x[r, actor, 11]
            body = z["torso"][r, threat]
            head = z["eye"][r, threat]
            opened = clear(scene, pos, head) | clear(scene, pos, body)
            good = np.flatnonzero(opened)
            if len(good):
                opened[good] &= ~obscured(smoke, r[good], pos[good], body[good])
            bearing = body - pos
            norm = np.linalg.norm(bearing, axis=1).clip(min=1)
            dot = np.einsum("ij,ij->i", bearing, z["aim"][r, actor]) / norm
            aim = np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 16)
            vec = spot - loc[sel[h]]
            movement = np.einsum("ij,ij->i", vec, z["move"][r, actor]) / distance.clip(min=1) / 62.5
            ref = row[sel], a[sel]
            for k, travel, valid in (
                ("route", length, opened),
                ("direct", distance, opened),
                ("naive", length, np.ones_like(opened)),
            ):
                use = np.flatnonzero(valid & (travel <= LIMIT))
                ix = h[use]
                d = travel[use]
                weight = np.exp(-d / 225)
                bias = np.exp(1.3 * (movement[use] - 1))
                anti = np.exp(1.3 * (-movement[use] - 1))
                points = np.zeros((len(sel), 7), "f")
                points[:, 0] = 500.0
                np.minimum.at(points[:, 0], ix, d)
                np.maximum.at(points[:, 1], ix, weight * aim[use])
                np.maximum.at(points[:, 2], ix, weight * bias)
                np.maximum.at(points[:, 3], ix, weight * anti)
                np.maximum.at(points[:, 4], ix, weight * aim[use] * bias)
                np.maximum.at(points[:, 5], ix, weight * aim[use] * anti)
                points[:, 6] = np.bincount(ix, weights=weight, minlength=len(sel)) / np.bincount(
                    h[travel <= LIMIT], minlength=len(sel)
                )
                memo[k][ref] = points
        del mesh, scene, tri, cost
    assert np.all(memo["route"][:, :, 0] + 0.01 >= memo["direct"][:, :, 0])
    z["routes"] = memo


def design(z, raw):
    n = len(z["r"])
    row = np.arange(n)
    helpers = z["ally"]
    x = z["x"][:, -1]
    close = z["ranks"]["close"]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    live = helpers.astype(float)
    peer = np.tile(np.arange(10), (n, 1))
    for count in range(2, 5):
        a, b = np.where(helpers & (helpers.sum(1)[:, None] == count))
        peer[a, b] = np.roll(b.reshape(-1, count), 1, axis=1).ravel()

    def peak(d):
        return (live * d).max(1)

    def bank(key, reverse=False, wrong=False, flat=False):
        info = z["routes"][key]
        d, aim, heading, back, joint, flip, density = np.moveaxis(info, 2, 0)
        if reverse:
            heading, joint = back, flip
        if wrong:
            idx = row[:, None], peer
            d, aim, heading, joint, density = [v[idx] for v in (d, aim, heading, joint, density)]
        reach = (d <= LIMIT) * np.exp(-d / 225)
        near = (d > 0) & (d <= 110)
        middle = (d > 110) & (d <= 275)
        far = (d > 275) & (d <= LIMIT)
        extra = np.c_[
            peak(reach),
            (reach * live).sum(1),
            peak(reach * close),
            peak(reach * ready),
            peak(aim),
            peak(aim * close),
            peak(density),
            peak(density * close),
            peak(near),
            peak(middle),
            peak(far),
            peak(near * close),
            peak(middle * close),
        ]
        if not flat:
            extra = np.c_[extra, peak(heading), peak(heading * close), peak(joint), peak(joint * close)]
        return extra

    base = raw["motion"]
    route = bank("route")
    z["distance_to_line"] = z["routes"]["route"][:, :, 0].min(1)
    return dict(
        motion=base,
        static=raw["static"],
        route=np.c_[base, route],
        shortcut=np.c_[base, bank("direct")],
        wall_free=np.c_[base, bank("naive")],
        wrong=np.c_[base, bank("route", wrong=True)],
        reverse=np.c_[base, bank("route", reverse=True)],
        flat=np.c_[base, bank("route", flat=True)],
        heading=raw["trajectory"],
        stationary=np.c_[raw["static"], bank("route", flat=True)],
    )


def visible_label(z, x):
    # Future targets only. Use exact +48-tick poses on the training
    # survival branch, strictly before earliest qualifying responses.
    frame = z["frame"].copy()
    frame["seconds"] += 0.75
    active = clouds(frame)
    seen = np.zeros(len(x), bool)
    i = z["i"]
    live = x[:, :, 5] > 0
    for name, idx in frame.groupby("map").indices.items():
        path = Path.home() / ".awpy/tris" / f"de_{name}.tri"
        tri = np.fromfile(path, dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        ok = z["ally"][idx] & live[idx] & live[idx, i[idx], None]
        rr, helper = np.where(ok)
        r = idx[rr]
        shooter = i[r]
        eye = x[r, helper, :3].copy()
        eye[:, 2] += 64 - 18 * x[r, helper, 11]
        high = x[r, shooter, :3].copy()
        high[:, 2] += 64 - 18 * x[r, shooter, 11]
        body = x[r, shooter, :3].copy()
        body[:, 2] += 45 - 14 * x[r, shooter, 11]
        yes = clear(scene, eye, high) | clear(scene, eye, body)
        ids = np.flatnonzero(yes)
        yes[ids] &= ~obscured(active, r[ids], eye[ids], body[ids])
        seen[r[yes]] = True
        del mesh, scene, tri
    return seen


def transition(f, a, b, safe, visible, y):
    # Only training outcomes enter model inputs, no held branches
    # beyond the two explicitly hypothetical line values.
    branch = a & safe
    chance = odds(f, branch, b, visible)
    t = f[branch]
    h = f[b]
    observed = visible[branch]
    raw = np.r_[np.c_[t, observed], np.c_[h, np.zeros(len(h))], np.c_[h, np.ones(len(h))]]
    keep = np.arange(len(raw)) < len(t)
    label = np.r_[y[branch], np.zeros(2 * len(h), bool)]
    q = odds(raw, keep, ~keep, label)
    v, w = np.split(q, 2)
    return chance, v * (1 - chance) + w * chance


def calls(rows, z, split, bank, test):
    f = z["frame"]
    y = z["y"]
    g = f.groupby(["series", "demo", "round"], sort=False).ngroup().to_numpy()
    when = z["when"]
    fatal = z["fatal"]

    def first(v, t):
        k = np.flatnonzero(test & (v >= t))
        s = k[np.lexsort((z["j"][k], z["i"][k], -v[k], z["tick"][k], g[k]))]
        return s[np.unique(g[s], return_index=True)[1]]

    use = ["motion", "route", "route_survive", "route_line", "motion_survive"]
    for model in use:
        v = bank[model]
        for t in [0.08, 0.10, 0.15, 0.20, 0.25, 0.30] if split == "strict" else [0.15]:
            ids = first(v, t)
            if not len(ids):
                continue
            hit = ids[y[ids]]
            rows.append(
                dict(
                    task="calls",
                    split=split,
                    scope="first",
                    model=model,
                    threshold=t,
                    n=len(ids),
                    events=len(hit),
                    rate=y[ids].mean(),
                    forecast=v[ids].mean(),
                    early=(when[ids] < 64).sum(),
                    absent=(when[ids] > 128).sum(),
                    trade=z["trade"][ids].sum(),
                    fatal=(fatal[hit] == 0).sum(),
                    lead=np.median(when[hit]) / 64 if len(hit) else np.nan,
                    blocked=(~z["visible"][hit]).sum(),
                )
            )
            if split == "strict" and t == 0.15 and model == "route_survive":
                for q in ids[np.argsort(-v[ids])][:6]:
                    print(
                        "alert",
                        z["r"][q],
                        z["tick"][q],
                        z["i"][q],
                        z["j"][q],
                        round(v[q], 4),
                        round(float(z["distance_to_line"][q]), 1),
                        z["when"][q],
                        z["killer"][q],
                        z["fatal"][q],
                        flush=True,
                    )
        if split == "strict":
            for k in range(7):
                m = (v >= k * 0.05) & test
                if k < 6:
                    m &= v < (k + 1) * 0.05
                if m.any():
                    rows.append(
                        dict(
                            task="calibration",
                            scope="all",
                            split=split,
                            model=model,
                            threshold=k * 0.05,
                            n=m.sum(),
                            events=y[m].sum(),
                            rate=y[m].mean(),
                            forecast=v[m].mean(),
                        )
                    )
    if split != "strict":
        return
    dist = z["distance_to_line"]
    for scope, m in [
        ("current", dist == 0),
        ("short", (dist > 0) & (dist <= 110)),
        ("middle", (dist > 110) & (dist <= 275)),
        ("far", (dist > 275) & (dist <= 400)),
        ("absent", dist > 400),
    ]:
        residual = y[m] - bank["motion"][m]
        rows.append(
            dict(
                task="distance",
                scope=scope,
                split=split,
                model="route_survive",
                ref="motion",
                n=m.sum(),
                events=y[m].sum(),
                rate=y[m].mean(),
                early=(when[m] < 64).sum(),
                trade=z["trade"][m].sum(),
                future_line=(z["visible_label"][m] & z["safe"][m]).sum(),
                forecast=bank["route_survive"][m].mean(),
                ref_forecast=bank["motion"][m].mean(),
                gain=residual.mean(),
                **stats(f.iloc[m], residual),
            )
        )


def outcomes(z):
    # Additional timing labels only. A held prediction never conditions
    # on survival to the start of the delayed window.
    with np.load(OUT / "refugegrid-local.npz") as f:
        x = f["x"][:, np.flatnonzero(f["off"] == 0).item()]
        live = x[..., 5] > 0
        j = f["j"]
        ids = np.arange(10)
        ally = live & (j[:, None] // 5 == ids // 5) & (j[:, None] != ids)
        use = live[np.arange(len(x)), f["i"]] & ally.any(1)
        for k in ("tick", "r", "i", "j"):
            np.testing.assert_array_equal(f[k][use], z[k])
        safe = f["remaining"][use] >= 64
        z["visible_label"] = visible_label(z, f["x"][use, np.flatnonzero(f["off"] == 48).item()])
    with np.load(OUT / "popfire-local.npz") as f:
        t = f["events"]
    t = t[t[:, 5] == 1]
    for q, (r, tick, i) in enumerate(zip(z["r"], z["tick"], z["i"], strict=True)):
        left, right = np.searchsorted(t[:, 0], [r, r + 1])
        deaths = t[left:right]
        when = deaths[deaths[:, 3] == i, 1] - tick
        if ((when > 0) & (when < 64)).any():
            safe[q] = False
    when = z["when"]
    y = (when >= 64) & (when <= 128)
    assert not np.any(y & ~safe)
    z.update(y=y, safe=safe, trade=y & (when > z["fatal"]))
    print("available at 64", safe.sum(), "delayed", y.sum(), "ordered", z["trade"].sum(), flush=True)


def fit(z, x, split):
    train, held = z["folds"][split]
    y = z["y"]
    safe = z["safe"]
    test = held.any(0)
    choices = list(x) if split == "strict" else ["motion", "route", "shortcut", "flat", "wrong"]
    bank = {}
    for name in choices:
        f = x[name]
        q = np.zeros(len(y))
        overlay = name in ("motion", "route")
        use = overlay or (name in ("shortcut", "flat") and split == "strict")
        if overlay:
            estimate = np.zeros_like(q)
            branch = np.zeros_like(q)
        if use:
            s = np.zeros_like(q)
        for a, b in zip(train, held, strict=True):
            if not b.any():
                continue
            q[b] = odds(f, a, b, y)
            if use:
                alive = odds(f, a, b, ~safe)
                late = odds(f, a & safe, b, y)
                s[b] = (1 - alive) * late
                if overlay:
                    c, m = transition(f, a, b, safe, z["visible_label"], y)
                    estimate[b] = (1 - alive) * m
                    branch[b] = (1 - alive) * c
        bank[name] = q
        if use:
            bank[name + "_survive"] = s
            if overlay:
                bank[name + "_line"] = estimate
                bank[name + "_branch"] = branch
    return bank, test


def scores(rows, z, split, bank, test):
    f = z["frame"]
    y = z["y"]

    def report(ref, name, scope, m):
        if not m.any():
            return
        a = bank[ref][m]
        b = bank[name][m]
        actual = y[m]
        base = (a - actual) ** 2
        loss = (b - actual) ** 2

        def ece(q):
            return abs(np.bincount((q * 20).astype(int).clip(max=19), q - actual)).sum() / len(q)

        def log(q):
            return -np.log(np.where(actual, q, 1 - q).clip(min=1e-12)).mean()

        rows.append(
            dict(
                task="late",
                split=split,
                scope=scope,
                model=name,
                ref=ref,
                n=m.sum(),
                events=actual.sum(),
                rate=actual.mean(),
                forecast=b.mean(),
                ref_forecast=a.mean(),
                base=base.mean(),
                score=loss.mean(),
                gain=(base - loss).mean(),
                ref_ece=ece(a),
                ece=ece(b),
                ref_log=log(a),
                log=log(b),
                **stats(f.iloc[m], base - loss),
            )
        )

    for ref in bank:
        if ref == "route" or ref.endswith("_branch"):
            continue
        report(ref, "route", "all", test)
    report("motion_survive", "route_survive", "all", test)
    report("motion", "route_survive", "all", test)
    report("motion_line", "route_line", "all", test)
    report("route_survive", "route_line", "all", test)
    for ref in ("shortcut_survive", "flat_survive"):
        if ref in bank:
            report(ref, "route_survive", "all", test)
    line = z["visible_label"] & z["safe"]
    a = (bank["motion_branch"][test] - line[test]) ** 2
    b = (bank["route_branch"][test] - line[test]) ** 2
    rows.append(
        dict(
            task="line",
            scope="all",
            split=split,
            ref="motion",
            model="route",
            n=test.sum(),
            events=line[test].sum(),
            rate=line[test].mean(),
            forecast=bank["route_branch"][test].mean(),
            base=a.mean(),
            score=b.mean(),
            gain=(a - b).mean(),
            **stats(f.iloc[test], a - b),
        )
    )
    if split == "strict":
        for tag, m in [
            ("quiet", z["quiet"]),
            ("multiple", z["ally"].sum(1) > 1),
            ("blocked", ~z["visible"]),
            ("redbud", z["redbud"]),
            ("near", z["distance"] <= 250),
            ("far", z["distance"] > 250),
            ("fatal", z["died"]),
        ]:
            for ref in ("motion", "shortcut", "wrong"):
                report(ref, "route", tag, test & m)
    t = pd.DataFrame(rows)
    print(
        t[(t.split == split) & (t.scope == "all")][
            ["split", "ref", "model", "n", "events", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(7)
        .to_string(index=False),
        flush=True,
    )


def main():
    z = read()
    events(z)
    outcomes(z)
    geometry(z)
    raw = features(z)
    pack(z)
    x = design(z, raw)
    rows = []
    for split in ("strict", "maps", "teams", "extra"):
        bank, test = fit(z, x, split)
        scores(rows, z, split, bank, test)
        calls(rows, z, split, bank, test)
    pd.DataFrame(rows).to_csv(OUT / "tupelocue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
