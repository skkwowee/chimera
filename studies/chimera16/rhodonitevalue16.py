"""Rhodonite. Price a trade jointly with the five-second casualty balance and C4.

Development spectator forecasts at all 7,997 preplant reads. Recompute
Chrysoberyl Sequence on identical folds. Primary: Cascade against Sequence
on equally weighted rounds with later eligible preplant reads. Also score
first eligible preplant reads, all reads, transfer panels and controls.
Bootstrap whole series at fixed predictions. Panels and clocks overlap.

Break the next unique opposing gun death through five seconds into no
unique event, T or CT killer surviving another 96 ticks or falling (nearly
all such deaths are trades). A round ending first is terminal. Net balance
through the five seconds uses all deaths, not just gun kills. The two
labels can overlap without implying a particular causal ordering.
Use current carrier, C4 selection and bomb-zone flags from Cobaltite,
plus role exposure and readiness. Train a joint reference distribution
by ridge Brier on outcome indicators. For held reads use separate
Lazulite Team and Pool forecasts for the two marginals, combined
by iterative proportional fitting to a smoothed training association.
No held probabilities enter fitting.

A plant head and two conditional win prices integrate over these
15 scenarios. Cascade adds half the difference between this mixture
and the one with the CPU distribution to Sequence. Uncoupled ignores
association. Opening and Balance replace only the corresponding marginal
while keeping the other CPU marginal and fitting the same association.
Uniform pools the
trade/fall rate by side from training folds. StrictTrade matches the
opposing gun reply by a distinct surviving teammate instead of all
shooter deaths. Prices are retained for that approximate label control.
Branch skips plant conditioning. Deployable probabilities use no future
events, outcomes or estimates fitted on held forecasts.

Exploratory after the primary: Couple changes only the association.
Side uses the Team opening marginal with pooled fall rates. Center
isolates the change from Couple to Opening. Fall isolates Side to
Opening. Quarter reduces the size of the full correction. Replace
uses Arrival instead of Sequence as the anchor. Oracle is a diagnostic
of headroom, applying the realized path to the trained prices. It is
never used for the other predictions. DirectKit adds all exact inventory
and carrier role terms to the matched direct-state feature block.
Combined adds this update to Cascade. Conditional is the unadjusted
mixture alone. PlantOnly changes only the plant contribution.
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
from garnetcue16 import stats


def inventory(z, u, post, data):
    v = u[~post]
    kit = load("cobaltiteroster-kit", v)["kit"]
    x = data[0][~post]
    live = x[:, :, 5] > 0
    pick = kit[:, 2, :, 0]
    n = len(v)
    np.testing.assert_array_equal(kit[:, 0, :, 0] & live, data[3][~post])
    row = np.arange(n)
    slot = pick.argmax(1)
    held = pick.any(1)
    xyz = x[:, :, :3]
    diff = xyz - xyz[row, slot, None]
    gap = np.linalg.norm(diff, axis=2)
    power = (0.5 + 0.5 * x[:, :, 5] / 100) * (0.5 + 0.5 * ((x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)))
    time = z["time"][v]
    urgency = np.exp(-np.maximum(115 - time, 0) / 18)
    state = []
    for k in [2, 0]:
        hand, drawn, zone, kitct = np.moveaxis(kit[:, k] & live[:, :, None], -1, 0)
        yes = hand.any(1)
        much = (drawn & hand).any(1)
        inside = (zone & hand).any(1)
        state.append(
            np.c_[
                yes,
                much,
                inside,
                much & inside,
                much * urgency,
                inside * urgency,
                zone[:, :5].sum(1),
                zone[:, 5:].sum(1),
                kitct.sum(1),
                kitct.any(1),
            ]
        )
    pressure = np.exp(-gap / 500) * power * live * (~pick)
    exposure = pressure[:, 5:].sum(1)
    escort = pressure[:, :5].sum(1)
    current = (
        held[:, None]
        * np.c_[
            exposure,
            escort,
            exposure - escort,
            exposure * urgency,
            exposure / (1 + escort),
            power[row, slot],
            x[row, slot, 5] / 100,
            x[row, slot, 14] > 0,
        ]
    )
    entered = (pick & kit[:, 2, :, 2] & ~kit[:, 0, :, 2]).any(1)
    began = (pick & kit[:, 2, :, 1] & ~kit[:, 0, :, 1]).any(1)
    return np.c_[state[0], current, entered, began], held, urgency, (kit[:, 2, :, 1] & pick).any(1)


def marginals(z, u, s, post, g):
    v = u[~post]
    p = load(f"lazulitenet-{s}-team", v)["pred"].astype(float) / 65535
    x = np.zeros((*g["possible"].shape, 3))
    x[g["possible"]] = p[:, :3]
    total = x.reshape(len(v), 2, 25, 3).sum(2)
    total /= total[:, :, 0].sum(1).clip(1)[:, None, None]
    chance, live, trade = total.transpose(2, 0, 1)
    death = (chance - live).clip(0)

    def first(fall):
        return np.c_[1 - chance.sum(1), chance - fall, fall].clip(0)

    net = load(f"lazulitepool-{s}-pool", v)["pred"][:, :2].astype(float) / 65535
    net /= net.sum(1, keepdims=True).clip(1)
    return first(death), first(np.minimum(chance, trade)), np.c_[1 - net.sum(1), net].clip(0)


def joint(a, b, association):
    p = a[:, :, None] * b[:, None, :] * association
    for _ in range(60):
        p *= a[:, :, None] / p.sum(2, keepdims=True).clip(1e-12)
        p *= b[:, None, :] / p.sum(1, keepdims=True).clip(1e-12)
    np.testing.assert_allclose(p.sum(2), a, atol=2e-4)
    return p


def scenario(g):
    active = g["a"] < 10
    alive = g["y"][:, :, 1].any(1)
    case = np.where(active, 1 + g["a"] // 5 + 2 * (~alive), 0)
    balance = np.where(g["gap"] > 0, 1, np.where(g["gap"] < 0, 2, 0))
    return case * 3 + balance


def matrix(a, columns):
    return (a[:, :, None] * columns[:, None, :]).reshape(len(a), -1)


def apply(z, u, s, prepared, plant, coarse, cover, g, p, y, fr, rows, items):
    post = prepared[-1]
    v = u[~post]
    m = prepared[4]
    n = len(v)
    a, trade, b = marginals(z, u, s, post, g)
    inv, held, urgency, drawn = items
    clock = fr.iloc[np.flatnonzero(~post)]
    key = z["r"][v]
    win = y[~post]
    goal = plant[~post].astype(float)
    case = scenario(g)
    actual = np.eye(15)[case]
    first = m["first"][~post]
    state = np.c_[m["material"][~post], m["aim"][~post], m["access"][~post, 8:27], coarse[~post], cover[~post], inv]
    count = m["count"][~post]
    ctx = np.c_[np.ones(n), count[:, 0] - count[:, 1], count == 1, held, urgency]
    stage = actual.reshape(n, 5, 3)
    effect = np.c_[stage.sum(2)[:, 1:], stage.sum(1)[:, 1:]]
    events = np.c_[matrix(effect, ctx), actual[:, 1:]]
    cost = np.c_[ctx, effect]
    cases = np.arange(15)
    flags = np.c_[np.eye(5)[cases // 3, 1:], np.eye(3)[cases % 3, 1:]]
    keys = ["base", "cascade", "uncoupled", "opening", "balance", "uniform", "strict_trade", "couple", "side"]
    preds = {k: np.zeros(n) for k in keys}
    plants = {k: np.zeros(n) for k in keys}
    paths = {k: np.zeros((n, 15)) for k in keys}
    shift = {k: np.zeros(n) for k in ["branch", "plant_only", "direct_kit", "oracle"]}
    for train, test in zip(*z[s], strict=True):
        t = train[v]
        h = test[v]
        x = intercept(scale(state, t))
        reg = np.eye(x.shape[1]) * 350
        reg[0, 0] = 0
        ridge = np.linalg.solve(x[t].T @ x[t] + reg, x[t].T @ actual[t])
        projected = x[h] @ ridge
        prior = stage[t].mean(0)
        independent = prior.sum(0)[None, :] * prior.sum(1)[:, None]
        association = (0.90 * prior + 0.10 * independent) / independent.clip(1e-8)
        # Project the ridge estimate onto the probability simplex.
        ordered = np.sort(projected, axis=1)[:, ::-1]
        cut = ((ordered.cumsum(1) - 1) / np.arange(1, 16)).max(1)
        base = (projected - cut[:, None]).clip(0).reshape(-1, 5, 3)
        ah = a[h]
        bh = b[h]
        fall = prior.sum(1)[3:] / (prior.sum(1)[1:3] + prior.sum(1)[3:])
        team = ah[:, 1:3] + ah[:, 3:]
        pooled = np.c_[ah[:, 0], team * (1 - fall), team * fall]
        laws = dict(
            base=base,
            cascade=joint(ah, bh, association),
            uncoupled=ah[:, :, None] * bh[:, None, :],
            opening=joint(ah, base.sum(1), association),
            balance=joint(base.sum(2), bh, association),
            couple=joint(base.sum(2), base.sum(1), association),
            side=joint(pooled, base.sum(1), association),
            uniform=joint(pooled, bh, association),
            strict_trade=joint(trade[h], bh, association),
        )
        design = np.c_[x[t], events[t] * 2]
        scenario_effect = (
            np.concatenate(
                [
                    (flags[None, :, :, None] * ctx[h, None, None, :]).reshape(h.sum(), 15, -1),
                    np.broadcast_to(np.eye(15)[:, 1:], (h.sum(), 15, 14)),
                ],
                axis=2,
            )
            * 2
        )

        def logits(coef, xh=x[h], terms=scenario_effect):
            width = xh.shape[1]
            return (xh @ coef[:width])[:, None] + terms @ coef[width:]

        chance = expit(logits(fit(design, goal[t], 220)))
        raw = expit(logits(fit(design, win[t], 220)))
        beta = fit(np.c_[design, goal[t, None] * cost[t] * 2], win[t], 220)
        off = logits(beta[: design.shape[1]])
        coeff = beta[design.shape[1] :] * 2
        extra = (ctx[h] @ coeff[: ctx.shape[1]])[:, None] + (flags @ coeff[ctx.shape[1] :])[None, :]
        without = expit(off)
        priced = without + chance * (expit(off + extra) - without)
        for k, law in laws.items():
            prob = law.reshape(h.sum(), -1)
            np.testing.assert_allclose(prob.sum(1), 1, atol=0.0002)
            paths[k][h] = prob
            preds[k][h] = (prob * priced).sum(1)
            plants[k][h] = (prob * chance).sum(1)
        change = paths["cascade"][h] - paths["base"][h]
        shift["oracle"][h] = ((actual[h] - paths["base"][h]) * priced).sum(1)
        shift["branch"][h] = (change * raw).sum(1)
        shift["plant_only"][h] = (change * chance * (expit(off + extra) - without)).sum(1)
        baseline = x[:, : -inv.shape[1]]
        shift["direct_kit"][h] = expit(x[h] @ fit(x[t], win[t], 250)) - expit(
            baseline[h] @ fit(baseline[t], win[t], 250)
        )
    anchor = p["sequence"][~post]
    final = {k: (anchor + 0.5 * (val - preds["base"])).clip(0, 1) for k, val in preds.items()}
    final.update({k: (anchor + 0.5 * val).clip(0, 1) for k, val in shift.items()})
    final["combined"] = (final["cascade"] + 0.5 * shift["direct_kit"]).clip(0, 1)
    final["quarter"] = (anchor + 0.25 * (preds["cascade"] - preds["base"])).clip(0, 1)
    final["replace"] = (p["arrival"][~post] + 0.5 * (preds["cascade"] - preds["base"])).clip(0, 1)
    final["center"] = (anchor + 0.5 * (preds["opening"] - preds["couple"])).clip(0, 1)
    final["fall"] = (anchor + 0.5 * (preds["opening"] - preds["side"])).clip(0, 1)
    final["conditional"] = preds["cascade"]
    final["opposite"] = (2 * anchor - final["cascade"]).clip(0, 1)
    for tag, k in dict(all=np.ones(n, bool), first=first, later=~first, held=held, loose=~held, drawn=drawn).items():
        if s != "strict" and tag not in ("all", "first", "later"):
            continue
        pairs = (
            [(key, "base") for key in final if key != "base"]
            + [("cascade", key) for key in ["uncoupled", "balance", "uniform", "branch", "strict_trade"]]
            + [("opening", "side"), ("opening", "couple")]
        )
        for name, ref in pairs:
            if tag == "later" and ref != "base" and s != "strict":
                continue
            if tag in ("held", "loose", "drawn") and (name != "cascade" or ref != "base"):
                continue
            report(rows, s, "win_" + tag, k, name, ref, final, win, clock)
            if tag in ("all", "later"):
                rounds(rows, s, k, "win_" + tag + "_round", final, name, ref, win, clock, key)
                if tag == "later" and name == "cascade" and ref == "base":
                    print(rows[-1], flush=True)
        for name in ("cascade", "uncoupled", "balance", "uniform", "opening", "side"):
            report(rows, s, "plant_" + tag, k, name, "base", plants, goal, clock)
            loss = ((paths[name][k] - actual[k]) ** 2).sum(1)
            raw = ((paths["base"][k] - actual[k]) ** 2).sum(1)
            rows.append(
                dict(
                    split=s,
                    scope="law_" + tag,
                    model=name,
                    ref="base",
                    n=k.sum(),
                    score=loss.mean(),
                    base=raw.mean(),
                    gain=(raw - loss).mean(),
                    **stats(clock[k], raw - loss),
                )
            )
    if s == "strict":
        for sign in [1, -1]:
            j = np.argmax((final["cascade"] - anchor) * (win - 0.5) * sign)
            print(
                clock.iloc[j][["series", "demo", "round"]].to_dict(),
                z["tick"][v[j]],
                held[j],
                drawn[j],
                case[j],
                goal[j],
                a[j],
                b[j],
                plants["cascade"][j],
                anchor[j],
                final["cascade"][j],
                win[j],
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
    items = inventory(z, u, post, data)
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        apply(z, u, s, prepared, plant, coarse, cover, g, p, y, fr, rows, items)
    pd.DataFrame(rows).to_csv(OUT / "rhodonitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
