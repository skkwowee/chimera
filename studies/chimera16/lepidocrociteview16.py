"""Lepidocrocite. Is the probe still occupied when a responder gets there?

Development spectator analysis only. Repeat Akaganeite's sample and
friendly forecasts. A quiet responder within 750 units of a friendly
shooter lacks an estimated enemy screen at impact and 16 ticks earlier.
The single estimated rival in the shooter's view gun-kills that ally
within 32 ticks. Read 16 ticks after the first regular four-tick sample
on or after death. Require open round, both living and no measured
same-rival onset yet. One row per responder and death. Cohort selection
uses spectator labels and cannot be a live trigger. The forecasts use
friendly states, public counts, static geometry with frozen smoke, and
anonymous angular estimates of gunfire. No rival state or identity is a
predictor. Hearing, player attention, communication and causal benefits
are unknown.

Use eight fixed points on the deceased teammate's last sampled aim.
Occupancy means a living rival eye within 128 units of a probe by
Euclidean distance regardless of intervening cover. Score the same
killer at the reading and each quarter second through one second.
Closed round or dead rival counts as absent. Responder death does not
stop rival occupancy labels. Living is a descriptive sensitivity among
rivals still alive at that horizon in an open round. No future filters
enter the main score. Transitions disaggregate moving away from death
or round closure. Occupancy can overlap adjacent probes. Project uses
at least one previously blocked probe shared at 16 ticks by projected
velocity in frozen geometry. Passage uses a new projected probe at any
quarter second. Intercept requires co-occurrence with estimated rival
occupancy then. Available requires occupancy at the +16 opening. Events
use forecast paths, never claim literal arrival or visibility. First
retains the first qualifying death per round. Cover and Same use held
actual movement and are for descriptive counts only.

Primary test compares Flow to Calibrated on mean per-point Brier
over four horizons, using paired series draws. Frozen uses the
current Akaganeite Team occupancy probabilities without change.
Calibrated learns each horizon's probability as a logistic function
of the static logit alone, correcting for general decay. Flow learns
each horizon's occupancy directly with the same friendly inputs.
Pressure adds current friendly proximity, heading and changes in
aim, using all living friendlies. In a follow-up after seeing gains
for Pressure, Adjusted calibrates Pressure's current occupancy logit
to each horizon. Spacing drops all aim terms added in Pressure.
Pose uses current pressure alone. Turned rotates all additional
facing estimates by 180 degrees in yaw. Solo uses only responder
pressure. These are probe model controls, not perception tests.
Radius rows vary the occupancy tolerance without retraining.
Quiet omits anonymous gunfire in
the occupancy fit. Borrow and Shift preserve responder reports but
misplace other listeners or use earlier reports. Reversed reverses
only the time order of Flow predictions. Every model uses Tantalite
ridge logistic fits except unpenalized two-parameter calibration.

Multi and Team repeat Akaganeite's direct model and static probe
augmentation respectively. Path models append max and mean exposure
features across projected camera and wall states weighted by the
corresponding time-specific probe scores. Each path summary uses the
same geometry, changing only occupancy forecasts. Fusion directly
uses angular features, without occupancy supervision. In-sample
auxiliary scores train the next stage inside each fold. All held rows
are excluded from every fit. Strict excludes both teams, event and
map. Teams permits map. Maps excludes just map. Positive Brier gain
favors model over reference, pointwise 5000 series-resample intervals
with predictions fixed. All tests beyond primary are exploratory.

Line denotes measured same-rival screen within a second. Late_line
needs first such screen after 16 ticks and by 64. Ordered additionally
requires first responder shot after reading strictly after Line by
no more than 32 ticks and by the deadline. Hit, trade and survival
through 96 ticks after ally death or earlier end. Win per responder.
Alerts use first crossing per round, highest score then row. Median
hit lead is seconds. Examples use absolute impact tick, offsets in
ticks at 64 Hz and one-based side slots.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
from akaganeiteview16 import (
    DIST,
    OUT,
    TriangleMesh,
    angular,
    bootstrap,
    clouds,
    eye,
    first,
    folds,
    logits,
    norm,
    paths,
    pool,
    pose,
    prepare,
    ray,
    rtcore_scene,
    scale,
    visibility,
)
from scipy.special import expit

FILE = OUT / "lepidocrociteview.csv"
STEPS = (16, 32, 48, 64)
KEYS = (
    "intercept",
    "available",
    "line",
    "early",
    "late_line",
    "ordered",
    "safe",
    "hit",
    "trade",
    "survive",
    "win",
    "cover",
)
N = len(DIST)


def data():
    d, t, y, main, forms, static, fields, direct = prepare()
    with np.load(OUT / "yarrowbaygrid-local.npz") as f:
        bank = dict(x=f["x"][t["grid"]], off=f["off"])
    at = t["when"]
    n = len(at)
    assert main.shape[0] == n and at.min() >= 16 and at.max() + 64 <= 128
    actor = pose(bank, t, at, t["i"])
    previous = pose(bank, t, at - 12, t["i"])
    start = eye(actor)
    velocity = (start - eye(previous)) * 64 / 12
    ally = pose(bank, t, t["clock"] - 4, t["j"])
    sponsor = eye(ally)
    points = sponsor[:, None] + ray(ally)[:, None] * DIST[None, :, None]
    # Seconds is the fifth public feature in Hausmannite.
    matches = d.iloc[t["r"]].reset_index(drop=True)
    matches["seconds"] = main[:, 4]
    smoke = clouds(matches)
    visible = np.zeros((n, 5, N), bool)
    cosine = np.zeros_like(visible, dtype=float)
    for name, ix in matches.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy/tris" / f"de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        path = paths(scene, start[ix], velocity[ix])[:, [1, 3, 4, 5]]
        all_pos = np.concatenate([start[ix, None], path], axis=1)
        eligible = visibility(scene, smoke, ix, points[ix], sponsor[ix, None])
        visible[ix] = visibility(scene, smoke, ix, points[ix], all_pos) & eligible
        cosine[ix] = angular(points[ix], all_pos, ray(actor[ix])[:, None])
        del mesh, scene, tri
    fresh = visible[:, 1:] & ~visible[:, 0:1]
    np.testing.assert_array_equal(fresh[:, 0], fields[:, :, 2])
    np.testing.assert_array_equal(visible[:, 0], fields[:, :, 1])
    t["passage"] = fresh.any((1, 2))
    # Friendly pressure. Every friendly listener still alive was alive at the earlier sample.
    row = np.arange(n)
    now = bank["x"][row, bank["off"].searchsorted(at)].astype(float)
    prior = bank["x"][row, bank["off"].searchsorted(at - 16)].astype(float)
    friends = (np.arange(10)[None] // 5 == t["side"][:, None]) & (now[:, :, 5] > 0)

    def measures(state, reverse=False, solo=False):
        view = ray(state.reshape(n * 10, -1)).reshape(n, 10, 3)
        if reverse:
            view[:, :, :2] *= -1
        vec = points[:, None] - eye(state)[:, :, None]
        distance = norm(vec).clip(1)
        dot = (vec * view[:, :, None]).sum(3) / distance
        weight = friends[:, :, None] * np.exp(-distance / 900)
        if solo:
            weight *= (np.arange(10)[None] == t["i"][:, None])[:, :, None]
        aim = weight * np.exp(16 * (dot.clip(-1, 1) - 1))
        return np.stack([weight.max(1), weight.sum(1), aim.max(1), aim.sum(1)], axis=2)

    current = measures(now)
    past = measures(prior)
    pressure = np.concatenate([forms["team"], current, current - past], axis=2)
    controls = {}
    controls["spacing"] = np.concatenate([forms["team"], current[:, :, :2], (current - past)[:, :, :2]], axis=2)
    controls["pose"] = np.concatenate([forms["team"], current], axis=2)
    for key in ("turned", "solo"):
        now_score = measures(now, reverse=key == "turned", solo=key == "solo")
        prev_score = measures(prior, reverse=key == "turned", solo=key == "solo")
        controls[key] = np.concatenate([forms["team"], now_score, now_score - prev_score], axis=2)
    # Labels. Only projected geometry, not any future position, is available to each held fit.
    truth = []
    separation = []
    live = []
    for lag in (0, *STEPS):
        check = at + lag
        other = pose(bank, t, check, t["opponent"])
        open_round = (t["remaining"] >= check) & (t["foe_loss"] > check)
        missing = open_round & (other[:, 5] <= 0)
        assert not missing.any(), (lag, int(missing.sum()))
        distance = norm(points - eye(other)[:, None])
        separation.append(np.where(open_round[:, None], distance, np.inf))
        truth.append((distance <= 128) & open_round[:, None])
        live.append(open_round)
    np.testing.assert_array_equal(truth[0], static)
    truth = np.stack(truth, axis=2)
    t["separation"] = np.stack(separation, axis=2)
    live = np.stack(live, axis=1)
    actual = (truth[:, :, 1:].transpose(0, 2, 1) & fresh).any(2)
    y["available"] = actual[:, 0]
    y["intercept"] = actual.any(1)
    t["arrival"] = np.where(actual, np.array(STEPS), 999).min(1)
    t["static_pass"] = (static[:, None] & fresh).any((1, 2))
    t["at_open"] = y["occupied"]
    t["still_alive"] = live[:, 1]
    assert (y["intercept"] <= t["passage"]).all()
    sharp = np.exp(9 * (cosine[:, 1:] - 1))
    path = np.stack(
        [
            visible[:, 1:],
            fresh,
            sharp * visible[:, 1:],
            sharp * fresh,
            visible[:, 1:] & (cosine[:, 1:] > 0.70),
            fresh & (cosine[:, 1:] > 0.70),
        ],
        axis=3,
    ).transpose(0, 2, 1, 3)
    inputs = dict(
        flow=forms["team"],
        pressure=pressure,
        quiet=forms["trail"],
        borrow=forms["borrow"],
        shift=forms["shift"],
        **controls,
    )
    print("labels", y["intercept"].sum(), y["available"].sum(), t["passage"].sum(), live.sum(0), flush=True)
    return d, t, y, main, inputs, truth, live, path, fields, direct[1]


def expose(path, p):
    w = path * p[:, :, :, None]
    return np.c_[w.max((1, 2)), w.mean((1, 2)), w[:, :, :2, 1].max((1, 2)), w[:, :, :2, 2].max((1, 2))]


def recalibrate(logit, truth, tr):
    # Intercept and slope by horizon. Single, monotone score if fitted slope is positive.
    v = np.c_[np.ones(len(logit)), logit]
    x = v[tr]
    coef = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    y = truth[tr].astype(float)
    for _ in range(6):
        mu = expit(x @ coef)
        var = mu * (1 - mu)
        H = np.einsum("ni,nj,nk->kij", x, x, var) + 1e-8 * np.eye(2)
        grad = (x.T @ (mu - y)).T
        coef -= np.linalg.solve(H, grad[:, :, None])[:, :, 0].T
    assert (coef[1] > 0).all()
    return expit(v @ coef)


def fit(d, t, y, main, inputs, truth, path, fields, direct):
    group, cv = folds(d, t["r"])
    outcomes = np.column_stack([y[k] for k in KEYS]).astype(float)
    label = truth.reshape(-1, len(STEPS) + 1)
    result = {}
    for split, parts in cv.items():
        prob = {}
        scores = {}
        for a, b in parts:
            tr, te = a[group], b[group]
            mask = np.repeat(tr, N)
            assert not (tr & te).any()

            def predict(name, extra, tr=tr, te=te, scores=scores):
                features = main if extra is None else np.c_[main, extra]
                v, w = scale(features, tr, te)
                value = expit(w @ logits(v, outcomes[tr], steps=22))
                scores.setdefault(name, np.full_like(outcomes, np.nan))[te] = value

            predict("multi", None)
            predict("fusion", direct)
            estimates = {}
            for name, tensor in inputs.items():
                if split != "strict" and name in ("borrow", "shift", "turned", "solo", "pose", "spacing"):
                    continue
                f = tensor.reshape(len(mask), -1)
                mu = f[mask].mean(0)
                sd = f[mask].std(0).clip(0.05)
                z = np.c_[np.ones(len(f)), 2 * ((f - mu) / sd).clip(-5, 5)]
                x = z[mask]
                beta = logits(x, label[mask, 1:].astype(float), steps=16)
                estimates[name] = expit(z @ beta)
                if name == "pressure":
                    raw = z @ logits(x, label[mask, :1].astype(float), steps=16)
                    estimates["adjusted"] = recalibrate(raw[:, 0], label[:, 1:], mask)
                if name == "flow":
                    base = z @ logits(x, label[mask, :1].astype(float), steps=16)
                    estimates["frozen"] = np.repeat(expit(base), 4, axis=1)
                    estimates["calibrated"] = recalibrate(base[:, 0], label[:, 1:], mask)
                    estimates["reversed"] = estimates[name][:, ::-1]
                    predict("team", pool(fields, expit(base).reshape(-1, N)))
            for name, v in estimates.items():
                p = v.reshape(-1, N, 4)
                prob.setdefault(name, np.full_like(p, np.nan))[te] = p[te]
                predict(name, expose(path, p))
        assert all(np.isfinite(p).all() for p in [*prob.values(), *scores.values()])
        m = t["project"]
        print(
            split,
            "probe",
            {k: round(float(np.mean((p - truth[:, :, 1:]) ** 2)), 6) for k, p in prob.items()},
            flush=True,
        )
        print(
            "available",
            {k: round(float(np.mean((p[m, 1] - outcomes[m, 1]) ** 2)), 6) for k, p in scores.items()},
            flush=True,
        )
        result[split] = prob, scores
    return result


def score(rows, meta, ci, observed, p, ref):
    b = (p - observed) ** 2
    a = (ref - observed) ** 2
    rows.append(
        dict(
            **meta,
            score=b.mean(),
            base=a.mean(),
            pred=p.mean(),
            observed=observed.mean(),
            **ci((a - b).reshape(len(a), -1).mean(1)),
        )
    )


def probe_results(d, t, truth, live, path, result, rows):
    now = truth[:, :, 0]
    project = t["project"]
    comparisons = (
        ("flow", "calibrated"),
        ("flow", "frozen"),
        ("calibrated", "frozen"),
        ("flow", "reversed"),
        ("pressure", "flow"),
        ("pressure", "adjusted"),
        ("adjusted", "calibrated"),
        ("pressure", "turned"),
        ("pressure", "solo"),
        ("pressure", "pose"),
        ("pressure", "spacing"),
        ("spacing", "flow"),
        ("pressure", "calibrated"),
        ("flow", "quiet"),
        ("flow", "shift"),
        ("flow", "borrow"),
    )
    for h, lag in enumerate(STEPS, start=1):
        for k in (64, 96, 128, 192):
            start = t["separation"][:, :, 0] <= k
            end = t["separation"][:, :, h] <= k
            for scope, keep in dict(grid=np.ones_like(start), new=path[:, :, h - 1, 1] > 0).items():
                rows.append(
                    dict(
                        kind="radius",
                        scope=scope,
                        cut=k,
                        horizon=lag,
                        n=keep.sum(),
                        start=(keep & start).sum(),
                        end=(keep & end).sum(),
                        stay=(keep & start & end).sum(),
                        enter=(keep & ~start & end).sum(),
                        exit=(keep & start & ~end & live[:, h, None]).sum(),
                        closed=(keep & start & ~live[:, h, None]).sum(),
                    )
                )
    for h, lag in enumerate((0, *STEPS)):
        if lag:
            dest = truth[:, :, h]
            gone = ~live[:, h, None]
            for name, m in dict(all=t["r"] >= 0, project=project).items():
                for mode, points in dict(grid=np.ones_like(now), new=path[:, :, h - 1, 1] > 0).items():
                    keep = points & m[:, None]
                    rows.append(
                        dict(
                            kind="transition",
                            scope=name,
                            target=mode,
                            horizon=lag,
                            n=keep.sum(),
                            start=(keep & now).sum(),
                            end=(keep & dest).sum(),
                            stay=(keep & now & dest).sum(),
                            enter=(keep & ~now & dest).sum(),
                            exit=(keep & now & ~dest & ~gone).sum(),
                            closed=(keep & now & gone).sum(),
                        )
                    )
        target = truth[:, :, h : h + 1] if lag else truth[:, :, 1:]
        for scope, m in dict(all=t["r"] >= 0, living=live[:, h], project=project).items():
            if scope == "living" and not lag:
                continue
            ci = bootstrap(d, t["r"][m])
            for split, (models, _) in result.items():
                if split != "strict" and (scope != "all" or lag not in (0, 32, 64)):
                    continue
                for model, ref in comparisons:
                    if model not in models or ref not in models:
                        continue
                    idx = slice(h - 1, h) if lag else slice(None)
                    info = dict(
                        kind="probe",
                        target="point",
                        scope=scope,
                        horizon=lag,
                        n=m.sum(),
                        model=model,
                        ref=ref,
                        split=split,
                    )
                    score(rows, info, ci, target[m], models[model][m, :, idx], models[ref][m, :, idx])


def summaries(d, t, y, result, rows):
    r = t["r"]
    idx = first(r, t["tick"] + t["when"], np.zeros(len(r)), r >= 0)
    fst = np.isin(10 * r + t["j"], 10 * r[idx] + t["j"][idx])
    conditions = dict(
        all=r >= 0,
        first=fst,
        passage=t["passage"],
        project=t["project"],
        ct=t["side"] == 1,
        t=t["side"] == 0,
        cover=y["cover"],
        same=t["same_forward"],
        gun=t["gun"],
        quiet=~t["gun"],
        static=t["static_pass"],
        projected_stay=y["available"] & t["at_open"],
        projected_new=y["available"] & ~t["at_open"],
        projected_left=t["at_open"] & ~y["available"] & t["still_alive"],
        projected_closed=t["at_open"] & ~t["still_alive"],
        projected_neither=t["project"] & ~(y["available"] | t["at_open"]),
        intercept=y["intercept"],
        entered=y["intercept"] & ~t["static_pass"],
        left=~y["intercept"] & t["static_pass"],
        empty=t["passage"] & ~y["intercept"],
    )
    for scope, m in conditions.items():
        meta = dict(scope=scope, n=m.sum(), rounds=len(np.unique(r[m])))
        rows.append(
            dict(
                kind="counts",
                **meta,
                **{k: v[m].sum() for k, v in y.items()},
                passage=t["passage"][m].sum(),
                project=t["project"][m].sum(),
                static=t["static_pass"][m].sum(),
                same=t["same_forward"][m].sum(),
            )
        )
        if scope not in ("all", "first", "passage", "project", "ct", "t", "quiet", "gun"):
            continue
        ci = bootstrap(d, r[m])
        for split, (_, scores) in result.items():
            if split != "strict" and scope not in ("all", "project", "passage"):
                continue
            for model, ref in (
                ("flow", "calibrated"),
                ("flow", "frozen"),
                ("pressure", "flow"),
                ("pressure", "team"),
                ("pressure", "adjusted"),
                ("adjusted", "team"),
                ("flow", "team"),
                ("flow", "multi"),
                ("flow", "fusion"),
                ("flow", "reversed"),
                ("flow", "quiet"),
                ("flow", "shift"),
                ("flow", "borrow"),
                ("team", "multi"),
            ):
                if ref not in scores:
                    continue
                keys = ("intercept", "line", "late_line")
                if scope in ("project", "all"):
                    keys = keys + ("available",)
                if (
                    scope in ("project", "passage", "all")
                    and ref in ("team", "calibrated", "frozen", "multi", "adjusted")
                    and model != "team"
                ):
                    keys = KEYS
                if scope not in ("project", "passage", "all") and ref not in ("calibrated", "team", "frozen"):
                    continue
                for k in keys:
                    j = KEYS.index(k)
                    info = dict(kind="brier", target=k, **meta, model=model, ref=ref, split=split)
                    score(rows, info, ci, y[k][m], scores[model][m, j], scores[ref][m, j])


def alerts(d, t, y, pred, rows):
    r = t["r"]
    clock = t["tick"] + t["when"]
    for k in ("intercept", "available", "line", "ordered"):
        mask = t["project"] if k == "available" else t["passage"]
        scope = "project" if k == "available" else "passage"
        for model in ("team", "flow", "pressure", "calibrated"):
            j = KEYS.index(k)
            p = pred[model][:, j]
            info = dict(target=k, model=model, scope=scope, rounds=len(np.unique(r[mask])))
            for lo, hi in pairwise([0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.01]):
                use = mask & (p >= lo) & (p < hi)
                if use.any():
                    rows.append(
                        dict(kind="bin", **info, n=use.sum(), cut=lo, pred=p[use].mean(), observed=y[k][use].mean())
                    )
            for cut in (0.15, 0.25, 0.35, 0.5, 0.6):
                idx = first(r, clock, p, mask & (p >= cut))
                if not len(idx):
                    continue
                hits = idx[y[k][idx]]
                if k == "available":
                    delay = np.full(len(idx), 16)
                elif k == "intercept":
                    delay = t["arrival"][idx]
                else:
                    delay = t["line" if k == "line" else "answer"][idx] - t["when"][idx]
                rows.append(
                    dict(
                        kind="call",
                        **info,
                        cut=cut,
                        n=len(idx),
                        hits=len(hits),
                        miss=len(idx) - len(hits),
                        pred=p[idx].mean(),
                        observed=y[k][idx].mean(),
                        lead=np.median(delay[y[k][idx]]) / 64 if len(hits) else np.nan,
                        trade=y["trade"][idx].sum(),
                        line=y["line"][idx].sum(),
                        ordered=y["ordered"][idx].sum(),
                        intercept=y["intercept"][idx].sum(),
                        survive=y["survive"][idx].sum(),
                        win=y["win"][idx].sum(),
                    )
                )
                if model != "flow" or k != "intercept" or cut != 0.35:
                    continue
                for label, ok in dict(
                    new=y[k] & ~t["static_pass"],
                    departure=~y[k] & t["static_pass"],
                    clear=y[k] & y["ordered"] & y["trade"],
                    miss=~y[k] & ~y["line"],
                    failed=y[k] & ~y["line"],
                ).items():
                    candidates = idx[ok[idx]]
                    if not len(candidates):
                        continue
                    a = candidates[np.argmax(p[candidates])]
                    e = d.iloc[r[a]]
                    print(
                        "example",
                        label,
                        e.pair,
                        e["map"],
                        e["round"],
                        int(t["tick"][a]),
                        "CT" if t["side"][a] else "T",
                        t["j"][a] % 5 + 1,
                        t["i"][a] % 5 + 1,
                        {name: round(float(pred[name][a, j]), 4) for name in ("team", "calibrated", "flow")},
                        {
                            name: int(t[name][a])
                            for name in (
                                "death",
                                "when",
                                "arrival",
                                "static_pass",
                                "line",
                                "answer",
                                "foe_loss",
                                "loss",
                            )
                        },
                        {name: int(y[name][a]) for name in ("available", "cover", "trade", "win", "survive")},
                        flush=True,
                    )


def main():
    d, t, y, main, inputs, truth, live, path, fields, direct = data()
    result = fit(d, t, y, main, inputs, truth, path, fields, direct)
    rows = []
    probe_results(d, t, truth, live, path, result, rows)
    summaries(d, t, y, result, rows)
    alerts(d, t, y, result["strict"][1], rows)
    f = pd.DataFrame(rows)
    assert not f.duplicated(["kind", "scope", "target", "model", "ref", "split", "cut", "horizon"]).any()
    f.to_csv(FILE, index=False, float_format="%.9f")
    print(
        f.query("kind=='probe' and scope=='all' and horizon==0")[
            ["split", "model", "ref", "score", "base", "gain", "low", "high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
