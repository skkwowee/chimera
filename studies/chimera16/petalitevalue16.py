"""Petalite. Can an attacker open a lane before the target gets help?

First eligible quiet-pair read after an opposing kill, spectator development.
Primary T-win Brier comparison: Window versus Sinhalite Arrival. Keep the
latter's roster, objective, aim, pricing of no-plant and plant victories,
proximity and training masks. Update only the probability of planting.
Retain Pressure after plant. Dual also updates T-win given no plant.

Use the archived Benitoite projections at 0, 16, 32, 48, 64 and 96 ticks.
Estimate opening time with the first available unblocked projected ray,
angular error divided by 300 degrees/second, 0.35s if lacking clip or
reloading and 0.75s if currently flashed. Each later ray pays only any
remaining readiness delay. When no projected ray exists, use a remote
fallback (1.5 seconds plus current range/550, capped at five seconds).
These proxies ignore weapon-specific recovery, acceleration and perception.
No future action or measured line is used. Compare the aggressor's
estimate to the target and earliest ally facing that same aggressor.
Aggregate the strongest such opening per potential victim and per side.
Distance removes all ray information, Exposed omits help, Freeze keeps
only the current ray. Wrong reassigns the aggressor for helper checks,
not the initial race. Drop removes current utility blockage for this term.

Exploratory Reprice adds no terms to the plant model. A training-only
ridge slope converts incremental expected net clean gun kills to a
T win probability change, clipped to probability bounds. Clean requires
killer survival through the same horizon or earlier round end. Fit
linear least squares on the risk and score residuals after partialling
out the Arrival covariates with ridge. Reprice adds the fixed Window
and Exposed scores relative to Freeze. Remap substitutes Wrong, Solo
uses Exposed alone and Mirror reverses the incremental change.
The casualty and value slopes are predictive associations only.
Score changes use whole training folds exclusively. No model selection
correction. Residual endpoints refer to T minus CT clean kills.

Separate fixed ranking test: on each first read name the opposing gun
kill direction with greatest Window, scored if that exact edge occurs
by tick 192 (or round end). Safe also requires killer survival and
Delayed requires ticks 32..192, scoring earlier events as misses.
Open_pair requires a projection opening a previously unavailable ray
on the Window nomination. Comparisons keep those same reads. Scores
and gains for these tasks are hit rates with every read in denominator.
Retrospective clear32 excludes any death in the first 32 ticks only
for stratified win scoring. Series resampling conditions on fixed fits.
Overlapping transfers, no confirmation or causal evidence.
"""

import numpy as np
import pandas as pd
from benitoiterays16 import TIMES
from sinhalitevalue16 import (
    OUT,
    RAYS,
    SPLIT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    lanes,
    logistic,
    prepare,
    probe,
    report,
    rotate,
    saved,
    scale,
    stats,
    targets,
    update,
)


def threat(z, u, data):
    now, _, live, c4, *_ = data
    n = len(u)
    row = np.arange(n)
    slot = np.arange(10)
    rival = slot[:, None] // 5 != slot // 5
    valid = live[:, :, None] & live[:, None, :] & rival
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][u], z["tick"][u])
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[row[:, None], z["order"][u, ::5] // 5]
    raw = np.zeros((n, 10, 10, len(TIMES), 3), "f")
    raw[:, :5, 5:] = q[:, 0]
    raw[:, 5:, :5] = q[:, 1]
    light, smoke, aim = np.moveaxis(raw, -1, 0)
    sec = np.asarray(TIMES, dtype="f") / 64
    ready = np.where((now[:, :, 8] > 0) & (now[:, :, 9] == 0), 0.0, 0.35).astype("f")
    blind = (now[:, :, 14] > 0).astype("f") * 0.75
    dist = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=-1)
    far = np.minimum(5, 1.5 + dist / 550)

    def delay(mode):
        if mode == "distance":
            return np.where(valid, dist / 550, 99.0)
        ok = (light > 0) & ((smoke == 0) | (mode == "drop"))
        if mode == "freeze":
            ok[..., 1:] = False
        wait = np.maximum(ready, blind if mode != "drop" else 0)
        turn = (-18 * np.log(aim.clip(1e-5, 1))).clip(0, 180) / 300
        eta = np.maximum(sec, np.maximum(turn, wait[:, :, None, None]))
        best = np.where(ok, eta, 99.0).min(3)
        return np.where(valid, np.where(best < 99, best, far), 99.0)

    shifted = rotate(live)

    def edge(t, mode):
        # Row i attacking column j. Each k other than j can return on i.
        counter = t.swapaxes(1, 2)
        best = counter.argmin(2)
        first, second = np.partition(counter, 1, axis=2)[:, :, :2].transpose(2, 0, 1)
        support = np.where(best[:, :, None] == slot, second[:, :, None], first[:, :, None])
        if mode == "wrong":
            support = support[row[:, None], shifted]
        if mode == "exposed":
            support = np.full_like(support, 99)
        head = np.exp(-t / 1.15) * expit((counter - t) / 0.34)
        late = expit((support - t - 0.20) / 0.4)
        return head * (0.20 + 0.80 * late) * valid

    blocks = {}
    edges = {}
    time = delay("window")
    for mode in ("window", "exposed", "wrong", "distance", "drop", "freeze"):
        e = edge(time if mode in ("window", "exposed", "wrong") else delay(mode), mode)
        edges[mode] = e
        risk = e.max(1).reshape(n, 2, 5)
        blocks[mode] = np.c_[risk.max(2), risk.sum(2), (risk.reshape(n, 10) * c4).sum(1)]
    return blocks, edges, ((light[..., 0] == 0) | (smoke[..., 0] > 0)) & (time < 1.5)


def secure_target(z, u):
    dead = z["dead"][u]
    source = z["killer"][u]
    alive = dead[np.arange(len(u))[:, None], source.clip(max=9)] > 192
    return ((source < 10) * alive * np.where(source < 5, 1.0, -1.0)).sum(1).astype(float)


def update_value(x, t, v, blocks, net, target):
    # Residualize auxiliary and tactical covariates jointly per outer fold.
    extra = np.c_[blocks["freeze"], blocks["window"], blocks["exposed"], blocks["wrong"]]
    q = intercept(scale(np.c_[x[:, 1:], blocks["freeze"]], t))
    r = scale(extra[:, 5:], t)
    a = q[t]
    b = np.c_[target[t], net[t], r[t]]
    ridge = 180 * np.eye(q.shape[1])
    ridge[0, 0] = 0
    beta = np.linalg.solve(a.T @ a + ridge, a.T @ b)
    remainder = b - a @ beta
    y, h = remainder[:, :2].T
    slope = h @ y / (h @ h + 100)
    diffs = {}
    for key, k in [("reprice", np.arange(10)), ("remap", np.arange(5, 15)), ("solo", np.arange(5, 10))]:
        add = remainder[:, 2 + k]
        wt = np.linalg.solve(add.T @ add + 400 * np.eye(len(k)), add.T @ h)
        projected = r[v][:, k] - q[v] @ beta[:, 2 + k]
        diffs[key] = slope * (projected @ wt)
    diffs["mirror"] = -diffs["reprice"]
    return diffs


def run(z, d, u, s, prepared, paths, plant, other, coarse, blocks):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    keys = ["pressure", "anchor", "arrival", "dual", *blocks]
    out = {k: np.full(len(r), np.nan) for k in keys}
    race = {k: np.full((len(r), 3), np.nan) for k in keys if k != "pressure"}
    null = np.zeros(len(r))
    net = secure_target(z, u)
    corrections = {k: np.zeros(len(r)) for k in ("reprice", "remap", "solo", "mirror")}
    for train, test in zip(*z[s], strict=True):
        fitset, held = train[u], test[u]
        legal = np.isin(demos, np.unique(demos[r[fitset]]))
        assert not legal[r[held]].any()
        prior = update(reg, here, legal, y, 100)
        x = intercept(scale(base, fitset))
        direct = logistic(x, fitset, held, target, 300, prior)
        for a in out.values():
            a[held] = direct
        t = fitset & ~post
        v = held & ~post
        yes = t & plant
        no = t & ~plant
        raw = intercept(scale(np.c_[base, paths[:, 0], paths[:, 1]], t))
        alternate = logistic(raw, yes, v, other, 100, null)
        gap = paths[:, 0] - paths[:, 1]
        gap = (gap / gap[yes].std(0).clip(0.05)).clip(-5, 5)
        priced = np.c_[raw[yes], gap[yes] * (1.0 - 2.0 * other[yes, None])]
        beta = fit(priced, target[yes], 300, prior[yes])
        a = prior[v] + raw[v] @ beta[: raw.shape[1]]
        b = gap[v] @ beta[raw.shape[1] :]
        converted = expit(a + b) * (1 - alternate) + expit(a - b) * alternate
        x = intercept(scale(base, t))
        pb = logistic(x, t, v, plant, 125, null)
        nb = logistic(x, no, v, target, 300, prior)
        q = np.c_[x, scale(coarse, t)]
        pairs = dict(anchor=(pb, nb), arrival=(logistic(q, t, v, plant, 125, null), nb))
        for key, delta in update_value(q, t, v, blocks, net, target).items():
            corrections[key][v] = delta
        for key, block in blocks.items():
            rich = np.c_[q, scale(block, t)]
            prob = logistic(rich, t, v, plant, 125, null)
            pairs[key] = (prob, nb)
            if key == "window":
                pairs["dual"] = (prob, logistic(rich, no, v, target, 300, prior))
        for key, (prob, terminal) in pairs.items():
            race[key][v] = np.c_[prob, (1 - prob) * terminal, (1 - prob) * (1 - terminal)]
            out[key][v] = prob * converted + (1 - prob) * terminal
    for key, delta in corrections.items():
        out[key] = (out["arrival"] + delta).clip(0, 1)
    assert np.isfinite(list(out.values())).all()
    return out, race


def audit(z, u, edges, first, fr, rows, opened):
    ids = np.flatnonzero(first)
    dead = z["dead"][u]
    killer = z["killer"][u]
    calls = {}
    for name, e in edges.items():
        i, j = np.divmod(e.reshape(len(u), -1).argmax(1), 10)
        assert (e[ids, i[ids], j[ids]] > 0).all()
        if name == "window":
            open_pair = opened[ids, i[ids], j[ids]]
            picks = (i, j)
        hit = killer[ids, j[ids]] == i[ids]
        late = dead[ids, j[ids]] >= 32
        safe = dead[ids, i[ids]] > 192
        calls[name] = dict(kill=hit, delayed=hit & late, safe=hit & safe)
    i, j = picks
    h = ids[open_pair & calls["window"]["delayed"]]
    if len(h):
        k = h[edges["window"][h, i[h], j[h]].argmax()]
        print(
            "opened",
            len(h),
            fr.iloc[k][["series", "demo", "round"]].to_dict(),
            z["tick"][u[k]],
            i[k],
            j[k],
            dead[k, j[k]],
            dead[k, i[k]],
            flush=True,
        )
    for name in calls:
        if name == "window":
            continue
        for task, a in calls["window"].items():
            b = calls[name][task]
            delta = a.astype(float) - b
            for prefix, g in [("", np.ones(len(a), bool)), ("open_pair_", open_pair)]:
                rows.append(
                    dict(
                        split="fixed",
                        scope=prefix + task,
                        model="window",
                        ref=name,
                        n=int(g.sum()),
                        score=a[g].mean(),
                        base=b[g].mean(),
                        gain=delta[g].mean(),
                        **stats(fr.iloc[ids[g]], delta[g]),
                    )
                )


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = prepared[4]["first"]
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, delay = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    blocks, edges, opened = threat(z, u, data)
    truth = np.c_[plant, ~plant & (y == 1), ~plant & (y == 0)]
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        nine=first & (prepared[4]["count"].sum(1) == 9),
    )
    rows = []
    audit(z, u, edges, first, fr, rows, opened)
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks)
        print(s, {k: round(float(((b[first] - y[first]) ** 2).mean()), 7) for k, b in p.items()}, flush=True)
        for tag, sel in groups.items():
            if s != "strict" and tag not in ("first", "all"):
                continue
            for ref in ["arrival", "solo", "mirror", "remap"]:
                report(rows, s, tag, sel, "reprice", ref, p, y, fr)
            for ref in p:
                if ref != "window" and ref in law:
                    report(rows, s, tag, sel, "window", ref, p, y, fr)
            if tag in ("first", "all"):
                for ref in ["arrival", "exposed", "wrong", "freeze"]:
                    k = sel & ~post
                    l1 = ((law["window"][k] - truth[k]) ** 2).sum(1)
                    l0 = ((law[ref][k] - truth[k]) ** 2).sum(1)
                    rows.append(
                        dict(
                            scope="race_" + tag,
                            n=k.sum(),
                            split=s,
                            model="window",
                            ref=ref,
                            score=l1.mean(),
                            base=l0.mean(),
                            gain=(l0 - l1).mean(),
                            **stats(fr[k], l0 - l1),
                        )
                    )
                    for j, task in enumerate(["plant", "sweep", "denial"]):
                        fc = {key: a[:, j] for key, a in law.items()}
                        report(rows, s, task + "_" + tag, k, "window", ref, fc, truth[:, j], fr)
        if s == "strict":
            assert abs(((y[first] - p["arrival"][first]) ** 2).mean() - 0.179949922) < 1.0e-8
            for direction in [1, -1]:
                i = np.argmax(np.where(first & ~post & (lag > 32), direction * (p["window"] - p["arrival"]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    delay[i],
                    data[0][i, :, 5],
                    {j: round(float(p[j][i]), 3) for j in ["arrival", "window", "wrong", "exposed"]},
                    np.round(law["arrival"][i], 3),
                    np.round(law["window"][i], 3),
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "petalitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
