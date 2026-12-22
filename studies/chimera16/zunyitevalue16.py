"""Zunyite. What is a casualty advantage worth when the C4 is loose?

Development-only retrospective spectator study. At a quiet-team read
32 ticks after a qualifying gun death, use the last unclaimed C4 drop
at that death, no recorded live carrier then and no pickup through the
read. Use only drops with Gentian's historical geometry. Claims about
C4 position are estimates from the dropper's body at release, not item
tracking, perception, intent or causal effects. Events after the read
are targets only. A reported pickup within five seconds counts even if
the new carrier later dies, and a plant can follow a later pickup.

Primary: Bridge minus Sequence in eligible reads, equally weighting
rounds. Refit inside legal development folds. Three five-second net
loss scenarios are T ahead, CT ahead or balanced. Each uses its own
chance of a pickup by five seconds and subsequent chance of an eventual
plant given that pickup indicator. Given each scenario use the same
prices for plant and no plant in both versions. Blend half the change
due to adding actual drop geometry into Chrysoberyl's spectator T odds.
At inference integrate over all scenarios using held Lazulite Pool
probabilities. No archived prediction enters a fit. Postplant and
unmatched clocks retain Sequence. Horizons truncate at earlier round end.

Brief uses only proximity. Static removes the half-second motion terms.
Mirror reflects the release through the surviving centroid at the kill.
Simple predicts plant directly given net. Pickup changes only recovery
risk, not the conditional plant model. Direct prices round wins without
an intermediate objective. NoNet removes the forecast casualty scenarios
from the models. Series bootstrap with predictions fixed. Folds and
control comparisons overlap. No reserve data.

After the primary run, audit the stronger direct shift with all geometry
controls, refitted and paired across identical rounds. Also count first
per-round spectator alarms above 60% recovery, retaining short followup.
Pickup timing is a label only. Correct1 needs at least 64 ticks lead.
"""

import numpy as np
import pandas as pd
from chrysoberylvalue16 import (
    OUT,
    SPLIT,
    danger,
    development,
    expit,
    features,
    fit,
    intercept,
    labels,
    lanes,
    lanescores,
    load,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    scale,
    stages,
    targets,
)


def locations(z, u, data, post):
    x, old, live, carrier, *_ = data
    keys = list(zip(z["r"][u], z["tick"][u] - 32, z["initiator"][u], z["fallen"][u], strict=True))
    with np.load(OUT / "gentianvalue-events-local.npz") as f:
        index = {tuple(v): i for i, v in enumerate(f["kills"])}
        ids = np.array([index[a] for a in keys])
        rec = f["record"][ids]
        wait = f["wait"][ids]
    with np.load(OUT / "gentianvalue-grid-local.npz") as f:
        index = {tuple(v): i for i, v in enumerate(f["kills"])}
        route = np.array([index.get(a, -1) for a in keys])
        eligible = ~post & ~carrier.any(1) & (rec[:, 0] == 1) & (wait > 32) & (route >= 0)
        r = np.flatnonzero(eligible)
        a = f["a"][route[r]]
        b = f["b"][route[r]]
        home = rec[r, 5:]
        np.testing.assert_allclose(home, f["home"][route[r]])
    n = len(r)
    assert np.all(rec[r, 1] <= z["tick"][u[r]] - 32)
    x = x[r]
    old = old[r]
    live = live[r]
    orig = old[:, :, 5] > 0
    centroid = (old[:, :, :3] * orig[:, :, None]).sum(1) / orig.sum(1, keepdims=True)
    mirror = 2 * centroid - home
    age = rec[r, 2] + 0.5
    died = rec[r, 3] > 0
    left = (115 - z["time"][u[r]]).clip(0)
    urgent = np.exp(-left / 18)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    hp = x[:, :, 5] / 100

    def group(v):
        return v.reshape(n, 2, 5)

    def count(v):
        return group(v * live).sum(2)

    def best(v):
        return group(v * live).max(2)

    def info(point, bank):
        delta = point[:, None] - x[:, :, :3]
        now = np.linalg.norm(delta, axis=2)
        last = np.linalg.norm(old[:, :, :3] - point[:, None], axis=2)
        np.testing.assert_allclose(last[live], bank[:, :10][live], atol=0.1)
        approach = ((last - now) / 125).clip(-1, 1)
        # Carry forward kill-time excess navigation distance for half a second.
        route = now + (bank[:, 10:20] - last).clip(0)
        eta = route / 225.0
        nearest = np.sort(group(np.where(live, eta, 30)), axis=2)
        soon = nearest[:, :, 0]
        second = nearest[:, :, 1]
        pace = np.tanh((soon[:, 1] - soon[:, 0]) / 2)
        zero = soon[:, 0]
        zone = bank[:, 32:34]
        deadline = left - zero - zone.min(1) / 225 - 3.2
        tight = expit(-deadline / 2)
        reach = np.exp(-eta / 2.0)
        body = np.exp(-now / 500)
        fast = expit((5 - eta) / 0.55)
        near = count(fast)
        yaw = np.deg2rad(x[:, :, 3])
        face = (delta[:, :, 0] * np.cos(yaw) + delta[:, :, 1] * np.sin(yaw)) / np.linalg.norm(
            delta[:, :, :2], axis=2
        ).clip(1)
        sight = bank[:, 20:30]
        watch = sight * ready * (face > 0.6)
        mass = best(watch)
        gap = mass[:, 1] - mass[:, 0]
        basic = np.c_[count(body), best(body), count(body * hp), best(np.exp(-now / 140))]
        fixed = np.c_[
            basic,
            soon.clip(0, 12),
            pace,
            near,
            second.clip(0, 12),
            tight,
            urgent * pace,
            pace * tight,
            best(fast),
            count(reach * hp),
            mass,
            gap,
            near[:, 0] * mass[:, 1],
            np.exp(-zone.min(1) / 1000),
            count(reach * face),
            best(fast * ready),
        ]
        motion = np.c_[
            count(fast * approach),
            best(reach * approach),
            count(reach * approach * ready),
            best(body * approach),
            best(fast * approach * face),
            best(approach * body * hp),
        ]
        return basic, fixed, np.c_[fixed, motion]

    basic, fixed, full = info(home, a)
    false = info(mirror, b)[-1]
    controls = np.c_[np.log1p(age), died, rec[r, 4], age == 0.5, left, urgent, count(ready), count(hp)]
    label = (wait[r] <= 352).astype(float)
    print("eligible,death,pick", n, died.sum(), label.sum(), flush=True)
    return r, dict(bridge=full, brief=basic, static=fixed, mirror=false), controls, label, died, age, left, wait[r] - 32


def price(z, u, s, prepared, coarse, plant, g, extras, p, y, fr, rows, first):
    r, blocks, controls, picked, died, age, left, wait = extras
    post = prepared[-1]
    m = prepared[4]
    key = z["r"][u[r]]
    idx = np.searchsorted(np.flatnonzero(~post), r)
    net = g["gap"][idx]
    tag = np.c_[net > 0, net < 0].astype(float)
    prob = load(f"lazulitepool-{s}-pool", u[~post])["pred"][idx, :2].astype(float) / 65535
    assert prob.sum(1).max() < 1.001
    prob /= prob.sum(1, keepdims=True).clip(1)
    mass = np.c_[prob, 1 - prob.sum(1)]
    count = m["count"][r]
    lead = count[:, 0] - count[:, 1]
    state = np.c_[m["material"][r], m["aim"][r, :7], m["access"][r, 20:27], coarse[r], controls]
    objective = plant[r].astype(float)
    win = y[r]
    ctx = np.c_[np.ones(len(r)), lead, count == 1, np.exp(-left / 20)]
    shift = {
        k: np.zeros(len(r))
        for k in [*blocks, "direct", "direct_mirror", "direct_static", "direct_brief", "simple", "pickup", "nonet"]
    }
    pickup = {k: np.full(len(r), np.nan) for k in ["base", *blocks, "nonet"]}
    future = {k: np.full(len(r), np.nan) for k in [*pickup, "simple", "pickup"]}
    for train, test in zip(*z[s], strict=True):
        tr = train[u[r]]
        v = test[u[r]]
        base = intercept(scale(state, tr))
        x = base[tr]
        h = base[v]
        # One common conditional plant price at each net value.
        netctx = (ctx[:, :, None] * tag[:, None, :]).reshape(len(r), -1)
        raised = np.c_[ctx, tag]
        fit_price = np.c_[x, netctx[tr] * 2, raised[tr] * objective[tr, None] * 2]
        beta = fit(fit_price, win[tr], 100)
        opt = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
        scenarios = np.broadcast_to(opt, (v.sum(), 3, 2))
        values = np.concatenate(
            [
                np.repeat(h[:, None, :], 3, axis=1),
                (ctx[v, None, :, None] * scenarios[:, :, None, :]).reshape(v.sum(), 3, -1) * 2,
            ],
            axis=2,
        )
        raw = values @ beta[: values.shape[2]]
        mod = np.concatenate([np.repeat(ctx[v, None, :], 3, axis=1), scenarios], axis=2) * 2
        gap = expit(raw + mod @ beta[values.shape[2] :]) - expit(raw)
        weights = mass[v]
        use = picked[tr]

        def law(a, b, tagtr=tag[tr], dest=scenarios, obs=objective[tr], use=use):
            c = np.c_[a, 4 * tagtr]
            frame = np.concatenate([np.repeat(b[:, None, :], 3, axis=1), dest * 4], axis=2)
            if not use.any():
                return None, expit(frame @ fit(c, obs, 150)), None
            pick = expit(frame @ fit(c, use, 150))
            coef = fit(np.c_[c, use * 4], obs, 150)
            offset = frame @ coef[:-1]
            low = expit(offset)
            jump = expit(offset + 4 * coef[-1]) - low
            return pick, low + jump * pick, jump

        ref, old, jump = law(x, h)
        pickup["base"][v] = (weights * ref).sum(1)
        future["base"][v] = (weights * old).sum(1)
        prior = expit(h @ fit(x, win[tr], 220))
        for k, feat in blocks.items():
            extra = scale(feat, tr)
            a = np.c_[x, extra[tr]]
            b = np.c_[h, extra[v]]
            grab, odds, _ = law(a, b)
            shift[k][v] = (weights * gap * (odds - old)).sum(1)
            pickup[k][v] = (weights * grab).sum(1)
            future[k][v] = (weights * odds).sum(1)
            shift["direct" if k == "bridge" else "direct_" + k][v] = expit(b @ fit(a, win[tr], 220)) - prior
            if k == "bridge":
                simple = law(a, b, use=np.zeros(tr.sum()))[1]
                plain = law(x, h, use=np.zeros(tr.sum()))[1]
                shift["simple"][v] = (weights * gap * (simple - plain)).sum(1)
                future["simple"][v] = (weights * simple).sum(1)
                change = (grab - ref) * jump
                shift["pickup"][v] = (weights * gap * change).sum(1)
                future["pickup"][v] = (weights * (old + change)).sum(1)
                empty = np.zeros_like(tag[tr])
                blank = np.zeros_like(scenarios)
                pa, pu, _ = law(a, b, empty, blank)
                prev = law(x, h, empty, blank)[1]
                pickup["nonet"][v] = pa[:, 0]
                future["nonet"][v] = pu[:, 0]
                shift["nonet"][v] = ((pu - prev) * gap * weights).sum(1)
    for k, delta in shift.items():
        p[k] = p["sequence"].copy()
        p[k][r] = (p[k][r] + 0.5 * delta).clip(0, 1)
    clocks = fr.iloc[r]
    first_seen = np.zeros(len(r), bool)
    first_seen[np.unique(key, return_index=True)[1]] = True
    scopes = dict(
        loose=np.ones(len(r), bool), initial=first_seen, death=died, placed=~died, late=left <= 25, first=first[r]
    )
    for what, mask in scopes.items():
        if s != "strict" and what not in ("loose", "initial", "death"):
            continue
        for name, est, truth in [("recover", pickup, picked), ("plant", future, objective)]:
            for k in est:
                if k != "base":
                    report(rows, s, name + "_" + what, mask, k, "base", est, truth, clocks)
        use = {k: v[r] for k, v in p.items() if k in shift or k == "sequence"}
        for k in shift:
            report(rows, s, "win_" + what, mask, k, "sequence", use, win, clocks)
            if what == "loose":
                rounds(rows, s, mask, "win_round", use, k, "sequence", win, clocks, key)
                if k == "bridge":
                    print(s, rows[-1], flush=True)
        if what == "loose":
            for k in ["static", "brief", "mirror", "nonet"]:
                report(rows, s, "recover_match", mask, "bridge", k, pickup, picked, clocks)
                if k != "nonet":
                    rounds(rows, s, mask, "win_round", use, "direct", "direct_" + k, win, clocks, key)
            for k in ["static", "brief", "mirror", "direct", "nonet", "simple", "pickup"]:
                rounds(rows, s, mask, "win_round", use, "bridge", k, win, clocks, key)
    for name in ["bridge", "static", "brief"]:
        chosen = np.flatnonzero(pickup[name] >= 0.6)
        assert (np.diff(z["tick"][u[r]])[np.diff(key) == 0] > 0).all()
        use = chosen[np.unique(key[chosen], return_index=True)[1]]
        yes = use[picked[use] > 0]
        rows.append(
            dict(
                split=s,
                scope="call60",
                model=name,
                n=len(use),
                forecast=pickup[name][use].mean(),
                observed=picked[use].mean(),
                correct=len(yes),
                correct1=(wait[yes] >= 64).sum(),
                lead=np.median(wait[yes]) / 64,
                plants=objective[yes].sum(),
            )
        )
    if s == "strict":
        for sign in [1, -1]:
            j = np.argmax(shift["bridge"] * sign)
            print(
                clocks.iloc[j][["series", "demo", "round"]].to_dict(),
                z["tick"][u[r[j]]],
                age[j],
                died[j],
                left[j],
                pickup["bridge"][j],
                picked[j],
                future["base"][j],
                future["bridge"][j],
                objective[j],
                p["sequence"][r[j]],
                p["bridge"][r[j]],
                p["direct"][r[j]],
                win[j],
                net[j],
                wait[j],
                flush=True,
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
    post = prepared[-1]
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    cover = lanescores(z, u, data)["screen"]
    stage, _, _ = labels(z, u)
    r = z["r"][u]
    g = load("lazulitebank-labels", u[~post])
    np.testing.assert_array_equal(g["win_t"], y[~post])
    b = load("cassiteriteflow-events", u[~post])
    truth = np.zeros((len(u), 2, 6))
    truth[~post] = stages(np.concatenate([g["y"][..., :1], b["y"]], axis=2).astype(float))
    assert truth.min() == 0 and truth.max() == 1
    np.testing.assert_array_equal(truth[~post].sum((1, 2)), g["a"] < 10)
    np.testing.assert_array_equal(truth[~post, :, 1].sum(1), (g["a"] == b["who"]) & (g["a"] < 10))
    np.testing.assert_array_equal(truth[~post, 0].sum(1), g["a"] < 5)
    np.testing.assert_array_equal(
        truth[~post, :, 3].sum(1), (b["gone"] == g["a"]) & (b["who"] < 10) & (b["who"] == g["reply"])
    )
    print("counts", truth.sum((0, 1)), flush=True)
    rows = []
    extras = locations(z, u, data, post)
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        price(z, u, s, prepared, coarse, plant, g, extras, p, y, fr, rows, first)
        for tag, k in dict(first_all=first, later_all=~first, all=np.ones(len(y), bool)).items():
            report(rows, s, tag, k, "direct", "sequence", p, y, fr)
            report(rows, s, tag, k, "bridge", "sequence", p, y, fr)
            if tag != "first_all":
                rounds(rows, s, k, tag + "_round", p, "bridge", "sequence", y, fr, r)
                rounds(rows, s, k, tag + "_round", p, "direct", "sequence", y, fr, r)
    pd.DataFrame(rows).to_csv(OUT / "zunyitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
