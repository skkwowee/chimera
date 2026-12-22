"""Akaganeite. When does a projected opening point at a real contact?

Development offline replays only. Repeat Ferberite's +16 study. A quiet
responder without measured enemy sight at impact or 16 ticks before
it has a friendly shooter nearby. A single estimated rival on that
shooter's screen gun-kills them within 32 ticks. At the first four-tick
sample on or after death plus 16 ticks, require an open round with
responder and that rival alive and no sampled sight to that rival by
the responder yet. This is spectator selection, never a live trigger.
Use each responder once per qualifying ally death.

Place eight probes from 96 to 1800 units on the fallen teammate's last
sampled aim. In training only, supervise whether each point falls
within 128 game units of the killer's eye at the reading. Several or
no points can qualify. No killer state or identity is a predictor.
In held games score the predicted occupancy per probe, then separately
predict whether the responder gets a sampled screen to the killer
within the next second (Line). Multi is Ferberite's movement model.
Projected points have geometry and smoke clearance from the fallen
teammate and from the responder's projected eye 16 ticks later,
but not the responder's current eye. Project means at least one such
point. Intended primary comparison is Line in Project. Full cohort,
actual Cover and other tests are exploratory. Cover is a realized
opening in 16 ticks while still open without contact, not available
at forecast time. Occupied means at least one projected point within
128 units at reading. It does not imply an unobstructed sightline.
Ordered requires first gunshot after reading strictly after Line by
up to 32 ticks, both within one second. Safe adds survival. Trade,
survival and hit follow Hausmannite through 96 ticks after ally death
or earlier round end. Win per responder. First uses earliest eligible
death per round. No measured perception, communication or causality.

Model Report is the primary challenger. Range predicts probe occupancy from game geometry and candidate
distance. Trail adds agreement with recent aim of shooter and
responder. Report adds gunshot sector support across four 8-tick bins
in the previous half second (Ramsdellite), from the responder's
perspective. Friendly masking applies to each bin. Stale substitutes
the death checkpoint's report. Wrong takes the nearest other
living ally's sector when possible but applies at the responder.
Reverse shifts reports 180 degrees. Peer adds sectors rendered from
that ally's own position when available. In an exploratory follow-up,
Team appends summed angular support from every other living ally
to Report. Borrow keeps these sectors but treats the responder's
position as their origin. Mirror rotates team sectors 180 degrees.
Shift uses each ally's report at the death checkpoint. Burst keeps
activity alone per bin. Fusion appends pooled team angular support
to Direct without occupancy supervision. These anonymous estimates
are approximate. They do not identify a shooter or establish hearing.
Apply each predicted occupancy field to visibility, exposure and
alignment features along Ferberite paths. Append pooled scores to
Multi. Direct bypasses occupancy supervision, taking pooled angular
support instead. Flat assumes equal probe weights. Compare these
summaries, not specific prescriptions for player movement.

Fits use ridge logistic models. The second fit uses in-sample scores
within training, both fits excluding all outer held games. Strict
excludes both teams, event and map. Teams allows map. Maps excludes
map alone. Positive gain means lower Brier than reference. Probe
Brier averages over points per row. Intervals from 5000 whole-series
draws at fixed predictions, no multiplicity adjustment. Alerts keep
first crossing per round then highest score then row. Median hit
lead is seconds. Examples show one-based team slots and tick offsets
from absolute impact at 64 Hz.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from ferberiteview16 import (
    DIST,
    OUT,
    TriangleMesh,
    angular,
    bootstrap,
    clouds,
    design,
    events,
    eye,
    features,
    first,
    folds,
    geometry,
    history,
    load,
    logits,
    norm,
    paths,
    pose,
    ray,
    read,
    rtcore_scene,
    scale,
    subset,
    visibility,
)
from ramsdelliteview16 import angle, render
from scipy.special import expit

FILE = OUT / "akaganeiteview.csv"
KEYS = (
    "line",
    "early",
    "stable",
    "ordered",
    "hit",
    "trade",
    "safe",
    "survive",
    "win",
    "late_line",
    "advance",
    "cover",
    "contact",
    "occupied",
)
N = len(DIST)


def prepare():
    ds = load()
    d, _, _, raw, _ = ds
    z = read()
    base = design(ds, z)
    bank = history(base, z)
    at = base["clock"] + 16
    own = pose(bank, base, at, base["i"])
    opp = pose(bank, base, at, base["opponent"])
    active = (base["loss"] > at) & (base["foe_loss"] > at) & (base["remaining"] > at) & (base["line"] > at)
    t = subset(dict(base, when=at), active & (own[:, 5] > 0) & (opp[:, 5] > 0))
    del bank
    bank = history(t, z)
    y = events(ds, t)
    x = features(ds, t, z, bank)
    main = geometry(d, t, y, x, bank, z)["multi"]
    at = t["when"]
    n = len(at)
    r = np.arange(n)
    who = t["i"]
    player = pose(bank, t, at, who)
    last = pose(bank, t, at - 12, who)
    origin = eye(player)
    velocity = (origin - eye(last)) * 64 / 12
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    point = eye(ally)[:, None] + ray(ally)[:, None] * DIST[None, :, None]
    sponsor = eye(ally)
    f = d.iloc[t["r"]].reset_index(drop=True)
    f["seconds"] = z["sec"][t["u"]] + at / 64
    smoke = clouds(f)
    clear = np.zeros((n, N), bool)
    available = np.zeros((n, 7, N), bool)
    angularity = np.zeros_like(available, dtype=float)
    for name, ix in f.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        pos = paths(scene, origin[ix], velocity[ix])
        path = np.concatenate([origin[ix, None], pos], axis=1)
        clear[ix] = visibility(scene, smoke, ix, point[ix], sponsor[ix, None])[:, 0]
        available[ix] = visibility(scene, smoke, ix, point[ix], path) & clear[ix, None]
        angularity[ix] = angular(point[ix], path, ray(player[ix])[:, None])
        del mesh, scene, tri
    new = available[:, 2] & ~available[:, 0]
    assert np.array_equal(t["project"], new.any(1))
    sharp = np.exp(9 * (angularity - 1))
    track = sharp * available
    fields = np.stack(
        [clear, available[:, 0], new, available[:, 1:].any(1), track[:, 0], sharp[:, 2] * new, track[:, 1:].max(1)],
        axis=2,
    )
    # Spectator-only labels. Never use the rival's location to build predictors.
    truth = norm(point - eye(pose(bank, t, at, t["opponent"]))[:, None]) <= 128
    y["occupied"] = (truth & new).any(1)
    t["near"] = truth.any(1)
    guns = raw[(raw[:, 2] >= 0) & (raw[:, 4] == 1) & (raw[:, 5] == 2)]
    live = bank["x"][r, bank["off"].searchsorted(at)]
    space = norm(live[:, :, :3] - player[:, None, :3])
    space[(np.arange(10)[None] // 5 != t["side"][:, None]) | (live[:, :, 5] <= 0)] = np.inf
    space[r, who] = np.inf
    can = space.min(1) < np.inf
    other = np.where(can, space.argmin(1), who)
    t["switch"] = can
    _, own = render(bank, guns, t, at, who, False)
    _, old = render(bank, guns, t, t["clock"], who, False)
    _, peer = render(bank, guns, t, at, other, False)
    assert np.array_equal(own["all"][0].any(1), t["gun"])

    def signal(reports, listener, shift=0):
        on, az = reports["all"]
        theta = angle(point - listener[:, None])
        cosine = np.cos(np.deg2rad(theta[:, :, None] - az[:, None, :] - shift))
        val = on[:, None, :] * np.exp(12 * (cosine - 1))
        return np.stack([val[:, :, :2].max(2), val[:, :, 2:].max(2), val.mean(2)], axis=2)

    def alignment(a):
        vec = point - eye(a)[:, None]
        v = (ray(a)[:, None] * vec).sum(2) / norm(vec).clip(1)
        return np.exp(40 * (v.clip(-1, 1) - 1))

    grid = np.broadcast_to(DIST, (n, N))
    far = (grid * clear).max(1)[:, None]
    context = np.stack(
        [
            np.log(grid),
            grid / 1800,
            clear,
            grid == far,
            (grid - far).clip(-600, 600) / 600,
            np.abs(point[:, :, 2] - sponsor[:, None, 2]).clip(max=128) / 128,
        ],
        axis=2,
    )
    trail = np.stack(
        [alignment(pose(bank, t, off, t["j"])) for off in (np.zeros(n, int), np.full(n, -16))]
        + [alignment(player), alignment(last)],
        axis=2,
    )
    current = signal(own, origin)
    before = signal(old, eye(pose(bank, t, t["clock"], who)))
    neighbor = signal(peer, eye(pose(bank, t, at, other))) * can[:, None, None]
    team = np.zeros_like(current)
    shift = np.zeros_like(current)
    borrow = np.zeros_like(current)
    mirror = np.zeros_like(current)
    burst = np.zeros_like(current)
    order = np.argsort(space, axis=1)
    # One ally has died, so a maximum of three other living listeners.
    assert np.isinf(space[r, order[:, 3]]).all()
    for idx in range(3):
        ok = np.isfinite(space[r, order[:, idx]])
        player_id = np.where(ok, order[:, idx], who)
        assert (player_id // 5 == t["side"]).all()
        _, report = render(bank, guns, t, at, player_id, False)
        _, prev = render(bank, guns, t, t["clock"], player_id, False)
        now_pos = eye(pose(bank, t, at, player_id))
        weight = ok[:, None, None]
        team += signal(report, now_pos) * weight
        mirror += signal(report, now_pos, 180) * weight
        borrow += signal(report, origin) * weight
        shift += signal(prev, eye(pose(bank, t, t["clock"], player_id))) * weight
        active = report["all"][0]
        pulse = np.c_[active[:, :2].max(1), active[:, 2:].max(1), active.mean(1)]
        burst += pulse[:, None] * weight
        if idx == 0:
            np.testing.assert_allclose(team, neighbor)
    context2 = np.concatenate([context, trail], axis=2)
    forms = {"range": context, "trail": context2}
    for name, s in dict(
        report=current,
        reverse=signal(own, origin, 180),
        wrong=signal(peer, origin),
        stale=before,
        peer=np.concatenate([current, neighbor], axis=2),
    ).items():
        forms[name] = np.concatenate([context2, s], axis=2)
    for key, cue in dict(team=team, borrow=borrow, mirror=mirror, burst=burst, shift=shift).items():
        forms[key] = np.concatenate([context2, current, cue], axis=2)
    direct = np.column_stack([pool(fields, v) for v in (trail.mean(2), current.max(2))])
    direct = (direct, np.c_[direct, pool(fields, team.max(2))])
    print(
        "data",
        n,
        "rounds",
        len(np.unique(t["r"])),
        "project",
        new.any(1).sum(),
        "near",
        truth.any(1).sum(),
        "occupied",
        y["occupied"].sum(),
        flush=True,
    )
    return d, t, y, main, forms, truth, fields, direct


def pool(fields, v):
    w = fields * v[:, :, None]
    return np.c_[w.max(1), w.mean(1)]


def fit(d, t, y, main, forms, truth, fields, direct):
    group, splits = folds(d, t["r"])
    outcomes = np.column_stack([y[k] for k in KEYS]).astype(float)
    predictions = {}
    for split, cv in splits.items():
        probes = {}
        scores = {}
        for a, b in cv:
            tr, te = a[group], b[group]
            assert not (tr & te).any()

            def predict(name, extras, scores=scores, te=te, tr=tr):
                z = main if extras is None else np.c_[main, extras]
                v, w = scale(z, tr, te)
                q = expit(w @ logits(v, outcomes[tr], steps=22))
                scores.setdefault(name, np.full_like(outcomes, np.nan))[te] = q

            predict("multi", None)
            predict("flat", pool(fields, np.ones_like(truth)))
            predict("direct", direct[0])
            predict("fusion", direct[1])
            for name, f in forms.items():
                if name in ("reverse", "wrong", "stale", "mirror", "borrow", "burst", "shift") and split != "strict":
                    continue
                # Conditional occupancy fit shares its parameters over candidates.
                x = f.reshape(-1, f.shape[2])
                mask = np.repeat(tr, N)
                avg = x[mask].mean(0)
                sig = x[mask].std(0).clip(0.05)
                design = np.c_[np.ones(len(mask)), 2 * ((x - avg) / sig).clip(-5, 5)]
                beta = logits(design[mask], truth[tr].reshape(-1, 1).astype(float), steps=16)
                p = expit(design @ beta).reshape(-1, N)
                probes.setdefault(name, np.full(truth.shape, np.nan))[te] = p[te]
                predict(name, pool(fields, p))
        assert all(np.isfinite(u).all() for u in [*probes.values(), *scores.values()])
        predictions[split] = probes, scores
        project = t["project"]
        print(
            split,
            "line in project",
            {k: round(np.mean((v[project, 0] - outcomes[project, 0]) ** 2), 5) for k, v in scores.items()},
            flush=True,
        )
    return predictions


def summaries(d, t, y, forms, truth, fields, rows):
    r = t["r"]
    project = t["project"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    for scope, m in dict(
        all=r >= 0,
        first=fst,
        project=project,
        gun=t["gun"],
        quiet=~t["gun"],
        swap=t["switch"],
        ct=t["side"] == 1,
        t=t["side"] == 0,
        cover=y["cover"],
        open_hit=project & y["occupied"],
        open_miss=project & ~y["occupied"],
        gun_project=t["gun"] & project,
        same=t["same_forward"],
        exact=t["same_forward"] & y["occupied"],
        reached_empty=t["same_forward"] & ~y["occupied"],
        reached_late=y["cover"] & y["line"],
    ).items():
        meta = dict(scope=scope, n=m.sum(), rounds=len(np.unique(r[m])))
        rows.append(
            dict(
                kind="counts",
                **meta,
                **{k: v[m].sum() for k, v in y.items()},
                near=t["near"][m].sum(),
                project=project[m].sum(),
            )
        )
        if m.sum() < 65 or scope in ("open_hit", "open_miss"):
            continue
        ci = bootstrap(d, r[m])
        for split, (probes, scores) in forms.items():
            if split != "strict" and scope not in ("all", "first", "project"):
                continue
            for model, ref in (
                ("report", "multi"),
                ("report", "flat"),
                ("report", "direct"),
                ("range", "multi"),
                ("trail", "range"),
                ("report", "trail"),
                ("peer", "report"),
                ("report", "reverse"),
                ("report", "wrong"),
                ("report", "stale"),
                ("peer", "multi"),
                ("team", "multi"),
                ("team", "peer"),
                ("team", "report"),
                ("team", "trail"),
                ("team", "fusion"),
                ("team", "borrow"),
                ("team", "mirror"),
                ("team", "burst"),
                ("team", "shift"),
            ):
                if ref not in scores:
                    continue
                spec = dict(**meta, split=split, model=model, ref=ref)
                if model in probes and ref in probes:
                    p = probes[model][m]
                    target = truth[m].astype(float)
                    loss = (p - target) ** 2
                    base = (probes[ref][m] - target) ** 2
                    rows.append(
                        dict(
                            kind="probe",
                            target="point",
                            **spec,
                            score=loss.mean(),
                            base=base.mean(),
                            pred=p.mean(),
                            observed=target.mean(),
                            hits=target[np.arange(len(p)), p.argmax(1)].sum(),
                            **ci((base - loss).mean(1)),
                        )
                    )
                keep = ("line", "occupied", "late_line")
                if (
                    scope in ("all", "project")
                    and ref in ("multi", "trail", "direct", "fusion")
                    and model in ("report", "peer", "team")
                ):
                    keep = KEYS
                for k in keep:
                    j = KEYS.index(k)
                    target = y[k][m].astype(float)
                    p = scores[model][m, j]
                    loss = (p - target) ** 2
                    base = (scores[ref][m, j] - target) ** 2
                    rows.append(
                        dict(
                            kind="brier",
                            target=k,
                            **spec,
                            score=loss.mean(),
                            base=base.mean(),
                            hits=target.sum(),
                            pred=p.mean(),
                            observed=target.mean(),
                            **ci(base - loss),
                        )
                    )
    # Ranking only projected points. Empty = no such point near this rival.
    for model, p in forms["strict"][0].items():
        score = (fields[:, :, 2] * p).max(1)
        for lo, hi in pairwise([0, 0.05, 0.10, 0.2, 0.3, 0.5, 1.01]):
            m = project & (score >= lo) & (score < hi)
            if m.any():
                rows.append(
                    dict(
                        kind="rank",
                        scope="project",
                        model=model,
                        cut=lo,
                        n=m.sum(),
                        pred=score[m].mean(),
                        **{k: v[m].sum() for k, v in y.items()},
                    )
                )


def alerts(d, t, y, forms, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    _, scores = forms["strict"]
    for scope, m in dict(all=r >= 0, project=t["project"]).items():
        for k in ("line", "occupied", "ordered"):
            if k == "occupied" and scope == "all":
                continue
            for model in ("multi", "report", "peer", "team"):
                p = scores[model][:, KEYS.index(k)]
                meta = dict(scope=scope, target=k, model=model, rounds=len(np.unique(r[m])))
                for lo, hi in pairwise([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.7, 1.01]):
                    use = m & (p >= lo) & (p < hi)
                    if use.any():
                        rows.append(
                            dict(kind="bin", **meta, cut=lo, n=use.sum(), pred=p[use].mean(), observed=y[k][use].mean())
                        )
                for cut in (0.1, 0.2, 0.3, 0.4, 0.5):
                    idx = first(r, clock, p, m & (p >= cut))
                    if not len(idx):
                        continue
                    hits = idx[y[k][idx]]
                    lead = np.nan
                    if k != "occupied" and len(hits):
                        lag = t["line" if k == "line" else "answer"][hits] - t["when"][hits]
                        lead = np.median(lag) / 64
                    rows.append(
                        dict(
                            kind="call",
                            **meta,
                            cut=cut,
                            n=len(idx),
                            miss=len(idx) - len(hits),
                            hits=len(hits),
                            pred=p[idx].mean(),
                            observed=len(hits) / len(idx),
                            lead=lead,
                            trade=y["trade"][idx].sum(),
                            occupied=y["occupied"][idx].sum(),
                            ordered=y["ordered"][idx].sum(),
                            win=y["win"][idx].sum(),
                        )
                    )
                    if (scope, k, cut) != ("project", "line", 0.3) or model not in ("report", "team"):
                        continue
                    for desc, good in dict(
                        clear_trade=t["same_forward"] & y["line"] & y["trade"],
                        trade=y["trade"] & y["line"] & y["occupied"],
                        miss=~y["line"] & ~y["occupied"],
                        again=y["line"] & y["ordered"],
                        empty=y["line"] & ~y["occupied"],
                        blocked=~y["line"] & y["occupied"],
                    ).items():
                        sub = idx[good[idx]]
                        if not len(sub):
                            continue
                        a = sub[np.argmax(p[sub])]
                        ex = d.iloc[r[a]]
                        print(
                            "example",
                            model,
                            desc,
                            ex.pair,
                            ex["map"],
                            ex["round"],
                            int(t["tick"][a]),
                            "CT" if t["side"][a] else "T",
                            t["j"][a] % 5 + 1,
                            t["i"][a] % 5 + 1,
                            "line predicted",
                            round(p[a], 4),
                            "multi",
                            round(scores["multi"][a, 0], 4),
                            {
                                q: int(t[q][a])
                                for q in ("death", "when", "gun", "line", "answer", "foe_loss", "loss", "same_forward")
                            },
                            {q: int(y[q][a]) for q in ("occupied", "cover", "trade", "safe", "win")},
                            flush=True,
                        )


def main():
    d, t, y, main, forms, truth, fields, direct = prepare()
    predictions = fit(d, t, y, main, forms, truth, fields, direct)
    rows = []
    summaries(d, t, y, predictions, truth, fields, rows)
    alerts(d, t, y, predictions, rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "target", "model", "ref", "split", "cut"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("scope in ('project','all') and model=='report' and split=='strict' and target in ('point','line')")[
            ["scope", "target", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
