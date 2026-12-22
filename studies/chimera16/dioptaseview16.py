"""Dioptase. Can the nearest teammate actually cover the same approach?

Euclase development players on the side which just lost an ally.
Freeze 0.5 s after a kill with original killer alive by public feed,
living listener and ally, no listener gunfire or personal gun HP since,
no estimated opposing screen at kill or update. Keep overlapping clocks.
Predict a personal return kill of that opponent AND staying alive to
1.5 seconds after update or earlier round end. No future eligibility.
Primary: joint angle coverage versus marginal geometry of both players
on this outcome. Secondary: estimated listener openness alone vs Euclase
Focus (friendly and anonymous directional sound controls, movement, and
fallen ally proximity). No unseen enemy positions, IDs or aim.

Landmarks comprise the fallen teammate's earlier pose (0.25s
before death), eight points around it at 160/320 units, and fixed
listener-relative eye-level probes in forward and reverse directions.
These are hypothetical rays, not walkable target locations. For the
same points measure current and earlier visibility from listener and
nearest living teammate. Include frozen current smoke ellipsoids, map
mesh, pitch, FOV, flash, approximate readiness. No-smoke and rotated
probe controls. Earlier poses use current smoke to isolate pose change.
Strict excludes both teams, tournament and map; teams retains shared
maps. Gains reduce Brier versus ref, intervals bootstrap fixed held
errors by development series. Call rows use observed minus predicted.
Given scores are conditional diagnostics on realized exchanges only.
Path multiplies the training-only conditional forecast by predicted exchange
probability. Loss means a death after or coincident with a gun exchange.
Change rows select the first increase over base by at least cut per
round and are diagnostics, not a calibrated policy. Marker occluded
means the earlier open marker line is now blocked by smoke or geometry.
Offscreen means the line is still open but passed out of the FOV proxy
or a flash intervened. Rotated adds at least 45 degrees yaw change.
Marker rows describe shifts in estimated visibility of a fixed teammate
position and residuals against Focus, not actual sightings of enemies.
No claim of intent, actual perception, or causal effect.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from camelliaview16 import first
from dahliaview16 import load
from euclaseview16 import design, outcomes
from exactbridge16 import partners
from history16 import OUT
from monaziteview16 import sample
from rotateroute16 import bootstrap
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from varisciteview16 import ridge
from zirconoliteview16 import align


def eye(x):
    p = x[:, :3].copy()
    p[:, 2] += 64 - 18 * x[:, 11]
    return p


def points(t):
    event, _ = load()
    idx = {(r, tick): j for j, (r, tick) in enumerate(zip(event["r"], event["tick"], strict=True))}
    e = np.array([idx[(r, k - 32)] for r, k in zip(t["r"], t["tick"], strict=True)])
    assert (event["j"][e] // 5 == t["i"] // 5).all()
    marker = event["x"][e, 0, event["j"][e]]
    assert (marker[:, 5] > 0).all()
    center = eye(marker)
    player = t["own"][:, 3]

    def ring(x, yaw, angles, dist):
        theta = np.deg2rad(yaw[:, None] + np.asarray(angles)[None, :])
        steps = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], 2)
        return np.concatenate([x[:, None] + q * steps for q in dist], axis=1)

    around = ring(center, player[:, 3], [0, 90, 180, 270], [160, 320])
    face = ring(eye(player), player[:, 3], [-24, 0, 24], [250, 650, 1100])
    back = ring(eye(player), player[:, 3] + 180, [-24, 0, 24], [250, 650, 1100])
    return np.concatenate([center[:, None], around, face, back], axis=1).astype("f")


def build(d, t, base):
    pts = points(t)
    frame = d.iloc[t["r"]].reset_index(drop=True).assign(seconds=t["seconds"])
    bank = clouds(frame)
    n = len(pts)
    count = pts.shape[1]
    rays = np.zeros((4, n, count, 4), "f")
    own = t["own"][:, 3]
    peer = t["friend"][:, 3]
    for name, ix in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / "tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        for b in range(0, len(ix), 1024):
            rows = ix[b : b + 1024]
            dest = pts[rows]
            end = dest.reshape(-1, 3)
            for j, v in enumerate((own, peer, t["own"][:, 1], t["friend"][:, 1])):
                x = v[rows]
                origin = eye(x)
                start = np.repeat(origin, count, axis=0)
                openray = clear(scene, start, end).reshape(-1, count)
                smoke = obscured(bank, np.repeat(rows, count), start, end).reshape(-1, count)
                enabled = openray & ~smoke
                aim = align(x, dest - origin[:, None])
                rays[j, rows] = np.stack([openray, enabled, aim * enabled, aim * openray], 2)
        del mesh, scene, tri
    a, b, c, f = rays
    ua = pts - eye(own)[:, None]
    ub = pts - eye(peer)[:, None]
    dot = (ua * ub).sum(2) / (np.linalg.norm(ua, axis=2) * np.linalg.norm(ub, axis=2)).clip(min=1)
    apart = np.sqrt((1 - dot**2).clip(0, 1))

    def marginal(ray, ix, ignore=False):
        q = ray[:, ix]
        clear = q[:, :, 0 if ignore else 1]
        aim = q[:, :, 3 if ignore else 2]
        return np.c_[clear.mean(1), aim.mean(1), aim.max(1)]

    def summary(ray, away=False, ignore=False):
        ix = slice(18, 27) if away else slice(9, 18)
        return np.c_[marginal(ray, slice(0, 1), ignore), marginal(ray, slice(1, 9), ignore), marginal(ray, ix, ignore)]

    def joint(first, second, perm=False):
        value = []
        for ix in (slice(0, 9), slice(9, 18)):
            one = first[:, ix, 2]
            two = second[:, ix, 2]
            two_clear = second[:, ix, 1]
            if perm:
                two = np.roll(two, 4, axis=1)
                two_clear = np.roll(two_clear, 4, axis=1)
            both = one * two
            value.extend([both.mean(1), both.max(1), (one * two_clear).mean(1), (both * apart[:, ix]).max(1)])
        return np.column_stack(value)

    # Marginals deliberately omit identity of the most visible point.
    self_view = np.c_[base, summary(a)]
    together = np.c_[self_view, summary(b)]
    previous = np.c_[base, summary(c), summary(f)]
    t["seen"] = a[:, 0, 2] > 0
    t["start_seen"] = c[:, 0, 2] > 0
    t["guard"] = b[:, 0, 2] > 0
    t["covered"] = (a[:, :18, 2] * b[:, :18, 2]).max(1) > 0
    t["mark_open"] = a[:, 0, 1] > 0
    t["mark_smoke"] = (a[:, 0, 0] > 0) & ~t["mark_open"]
    t["open"] = a[:, 9:18, 1].sum(1)
    t["joint"] = (a[:, :18, 2] * b[:, :18, 2]).max(1)
    t["smoke"] = (a[:, :18, 0] > a[:, :18, 1]).any(1)
    return dict(
        base=base,
        self=self_view,
        anchor=np.c_[base, summary(a)[:, :3]],
        spread=np.c_[base, summary(a)[:, 3:]],
        move=np.c_[self_view, summary(c)],
        walls=np.c_[base, a[:, 0, 1], a[:, 1:9, 1].mean(1), a[:, 9:18, 1].mean(1)],
        mesh=np.c_[base, a[:, 0, 0], a[:, 1:9, 0].mean(1), a[:, 9:18, 0].mean(1)],
        marker=np.c_[base, summary(a)[:, :6]],
        front=np.c_[base, summary(a)[:, 6:]],
        reverse=np.c_[base, summary(a, True)],
        unmasked=np.c_[base, summary(a, False, True)],
        prior=np.c_[base, summary(c)],
        marginal=together,
        joint=np.c_[together, joint(a, b)],
        shuffle=np.c_[together, joint(a, b, True)],
        lagged=np.c_[together, joint(a, f)],
        history=np.c_[together, summary(c), summary(f), joint(a, b)],
        past=previous,
    )


def labels(t, y, q):
    return dict(
        trade=q["trade_live"],
        link=y["link"],
        safe=q["safe"],
        support=q["support"],
        partner=q["partner"],
        loss=q["loss"],
        first_hit=y["role"] == 0,
        exchange=y["role"] >= 0,
        late=q["trade_live"] & (y["lag"] >= 64),
        win=y["win"],
    )


def fit(d, t, q, x):
    r = t["r"]
    g = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, ix, b = np.unique(g, return_index=True, return_inverse=True)
    groups = r[ix]
    maps = d["map"].to_numpy()[groups]
    folds = dict(
        strict=list(partners(d, groups, 0, "both", True)),
        teams=list(partners(d, groups, 0, "both", False)),
        maps=[(maps != m, maps == m) for m in np.unique(maps)],
    )
    for sets in folds.values():
        assert (sum(test.astype(int) for _, test in sets) == 1).all()
    out = {s: {} for s in folds}
    target = np.column_stack(list(q.values())).astype(float)
    for key, m in x.items():
        direct = ridge(m, target, r >= 0, b, folds, 90, True)
        given = ridge(m, target, q["exchange"], b, folds, 60, True)
        for split in folds:
            a = direct[split].clip(0, 1)
            c = given[split].clip(0, 1)
            j = list(q).index("exchange")
            out[split][key] = dict(direct=a, given=c, path=c * a[:, j, None])
    return out


def compare(d, t, q, pred, rows):
    r = t["r"]
    for split, model in pred.items():
        for method in ("direct", "given", "path"):
            use = q["exchange"] if method == "given" else r >= 0
            ci = bootstrap(d, r[use])
            for j, (key, truth) in enumerate(q.items()):
                if key in ("exchange", "win") and method != "direct":
                    continue
                if method != "direct" and key not in ("trade", "safe", "loss", "link"):
                    continue
                if split != "strict" and key not in ("trade", "link", "safe", "loss", "partner", "exchange"):
                    continue
                err = {k: (p[method][use, j] - truth[use]) ** 2 for k, p in model.items()}
                tests = [("joint", "marginal"), ("self", "base"), ("marginal", "self"), ("joint", "base")]
                if split == "strict" and method == "direct":
                    tests.extend(
                        [
                            ("joint", "shuffle"),
                            ("joint", "lagged"),
                            ("self", "reverse"),
                            ("self", "marker"),
                            ("self", "front"),
                            ("self", "unmasked"),
                            ("self", "prior"),
                            ("history", "joint"),
                        ]
                    )
                if split == "strict" and method == "direct" and key in ("trade", "link", "exchange", "loss"):
                    tests.extend(
                        [
                            ("self", "anchor"),
                            ("self", "spread"),
                            ("move", "self"),
                            ("self", "walls"),
                            ("walls", "mesh"),
                        ]
                    )
                for key1, key2 in tests:
                    a, b = err[key1], err[key2]
                    rows.append(
                        dict(
                            split=split,
                            method=method,
                            outcome=key,
                            model=key1,
                            ref=key2,
                            n=use.sum(),
                            events=truth[use].sum(),
                            brier=a.mean(),
                            base=b.mean(),
                            **ci(b - a),
                        )
                    )


def data():
    d, t, y = sample()
    q = outcomes(t, y)
    mask = t["eligible"]
    t = {k: v[mask] for k, v in t.items()}
    y = {k: v[mask] for k, v in y.items()}
    q = {k: v[mask] for k, v in q.items()}
    base = design(t)["focus"]
    x = build(d, t, base)
    return d, t, y, labels(t, y, q), x


def alerts(d, t, y, q, pred, rows):
    r = t["r"]
    for name in ["safe", "trade", "loss"]:
        j = list(q).index(name)
        for key in ["base", "self", "joint"]:
            p = pred["strict"][key]["direct"][:, j]
            truth = q[name]
            for cut in [0.04, 0.08, 0.12] if name == "trade" else [0.08, 0.12, 0.16]:
                idx = first(r, t["tick"], p, p >= cut)
                if len(idx) < 10:
                    continue
                hit = idx[truth[idx]]
                rows.append(
                    dict(
                        split="calls",
                        outcome=name,
                        model=key,
                        cut=cut,
                        n=len(idx),
                        possible=len(np.unique(r)),
                        events=len(hit),
                        rate=len(hit) / len(idx),
                        pred=p[idx].mean(),
                        quiet=((y["fire"][hit] >= 64) & (y["lag"][hit] >= 64)).sum(),
                        late=(y["lag"][hit] >= 64).sum(),
                        lead=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                        **bootstrap(d, r[idx])(truth[idx] - p[idx]),
                    )
                )
                if key == "joint" and name in ("trade", "loss") and cut == 0.08:
                    for test in [truth & (y["lag"] >= 64), truth, ~truth]:
                        cand = idx[test[idx]]
                        if not len(cand):
                            continue
                        k = cand[(p[cand] - pred["strict"]["base"]["direct"][cand, j]).argmax()]
                        g = d.iloc[r[k]]
                        print(
                            name,
                            g.pair,
                            g["map"],
                            g["round"],
                            t["tick"][k],
                            t["i"][k] + 1,
                            t["peer"][k] + 1,
                            round(p[k], 3),
                            "base",
                            pred["strict"]["base"]["direct"][k, j],
                            "open",
                            t["open"][k],
                            "cross",
                            t["joint"][k],
                            "smoke",
                            t["smoke"][k],
                            "turn",
                            t["turn"][k],
                            "rival",
                            y["who"][k] + 1,
                            "lead",
                            y["lag"][k],
                            "shot",
                            y["fire"][k],
                            "role",
                            y["role"][k],
                            "hit",
                            truth[k],
                            "win",
                            y["win"][k],
                            flush=True,
                        )


def main():
    d, t, y, q, x = data()
    pred = fit(d, t, q, x)
    rows = []
    compare(d, t, q, pred, rows)
    alerts(d, t, y, q, pred, rows)
    timing(d, t, y, q, pred, rows)
    pd.DataFrame(rows).to_csv(OUT / "dioptaseview.csv", index=False, float_format="%.8f")


def timing(d, t, y, q, pred, rows):
    r = t["r"]
    seen = t["seen"]
    early = t["start_seen"]
    b = t["guard"]
    p = pred["strict"]
    for name, mask in dict(
        new=seen & ~early,
        held=seen & early,
        lost=~seen & early,
        occluded=~seen & early & ~t["mark_open"],
        offscreen=~seen & early & t["mark_open"],
        rotated=~seen & early & t["mark_open"] & (abs(t["turn"]) >= 45),
        backed=seen & ~b & t["covered"],
        isolated=seen & ~b & ~t["covered"],
        blocked=~seen & ~early,
        marked_both=seen & b,
        marked_alone=seen & ~b,
        smoke=t["mark_smoke"],
        uncovered=~t["covered"],
        covered=t["covered"],
    ).items():
        if mask.sum() < 15:
            continue
        if name in ("rotated", "occluded"):
            ids = np.flatnonzero(mask & q["trade"])
            if len(ids):
                i = ids[y["lag"][ids].argmax()]
                g = d.iloc[r[i]]
                print(
                    name,
                    g.pair,
                    g["map"],
                    g["round"],
                    t["tick"][i],
                    t["i"][i] + 1,
                    "turn",
                    t["turn"][i],
                    "guard",
                    b[i],
                    "rival",
                    y["who"][i] + 1,
                    "shot",
                    y["fire"][i],
                    "lead",
                    y["lag"][i],
                    "role",
                    y["role"][i],
                    "won",
                    y["win"][i],
                    flush=True,
                )
        ci = bootstrap(d, r[mask])
        for key in ("trade", "loss", "link", "exchange", "partner", "win"):
            j = list(q).index(key)
            truth = q[key][mask]
            prob = p["base"]["direct"][mask, j]
            rows.append(
                dict(
                    split="marker",
                    method="residual",
                    model=name,
                    outcome=key,
                    ref="base",
                    n=mask.sum(),
                    events=truth.sum(),
                    rate=truth.mean(),
                    pred=prob.mean(),
                    **ci(truth - prob),
                )
            )
    for key in ("trade", "loss", "exchange"):
        j = list(q).index(key)
        p0 = p["base"]["direct"][:, j]
        change = p["self"]["direct"][:, j] - p0
        for level in [0.015, 0.03]:
            chosen = first(r, t["tick"], change, change >= level)
            if len(chosen) < 10:
                continue
            truth = q[key][chosen]
            hit = chosen[truth]
            pred_new = p0[chosen] + change[chosen]
            rows.append(
                dict(
                    split="change",
                    method="direct",
                    model="self",
                    outcome=key,
                    cut=level,
                    n=len(chosen),
                    possible=len(np.unique(r)),
                    events=truth.sum(),
                    pred=pred_new.mean(),
                    base=p0[chosen].mean(),
                    rate=truth.mean(),
                    late=(y["lag"][hit] >= 64).sum(),
                    quiet=((y["lag"][hit] >= 64) & (y["fire"][hit] >= 64)).sum(),
                    lead=np.median(y["lag"][hit]) / 64 if len(hit) else np.nan,
                    **bootstrap(d, r[chosen])(truth - pred_new),
                )
            )
            if key == "trade" and level == 0.015:
                for cases in [hit[y["lag"][hit] >= 64], hit, chosen[~truth]]:
                    if not len(cases):
                        continue
                    i = cases[change[cases].argmax()]
                    g = d.iloc[r[i]]
                    print(
                        "update",
                        g.pair,
                        g["map"],
                        g["round"],
                        t["tick"][i],
                        t["i"][i] + 1,
                        "prev",
                        round(p0[i], 4),
                        "new",
                        round(p0[i] + change[i], 4),
                        "seen",
                        early[i],
                        seen[i],
                        "guard",
                        b[i],
                        "rival",
                        y["who"][i] + 1,
                        "shot",
                        y["fire"][i],
                        "lead",
                        y["lag"][i],
                        "role",
                        y["role"][i],
                        "won",
                        y["win"][i],
                        flush=True,
                    )


if __name__ == "__main__":
    main()
