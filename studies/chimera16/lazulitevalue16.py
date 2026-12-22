"""Lazulite. Project the cost remaining after conditioning on the next gun kill.

Primary comparison: Reserve versus Scheelite Direction on the later eligible
decisions in each development round, weighting rounds equally. Match the
first-decision and Apatite Split controls. Preplant corrections only.
No future event is a predictor at inference. As in Scheelite, estimate
three lead branches (no unique next gun kill through three seconds, T gets
it, CT gets it). Training labels are actual lead branches. At inference,
mix all three with probabilities from the screened Direction models.

Estimate signed T advantage in total new deaths, CT minus T, and HP lost
by players who remain alive (units of 100). Clip damage to HP available
at the read. Include every cause. Earlier round end terminates the horizon.
Adjust win price with the difference between two conditional estimates
of these residual costs: both use the roster, objective and coarse proximity,
one adds projected threats, aim, counter-coverage and simultaneous attacks.
Use linear ridge for the conditional expectations and a separately fitted
training-only logit conversion curve given observed lead and costs. Clip
changes to the unit probability interval when adding to Direction.

Body drops the nonfatal term, Wound prices only survivor damage, Static
substitutes current rays, Minimal omits simultaneous pressure, Mirror inverts
the added update. Plain omits the first-kill branch entirely and adjusts
Arrival directly. Damage scoring is a forecast of future survivor HP loss
over the original population, never restricted to future survivors.
Exploratory controls after primary: Decisive updates only the branches
with a unique gun kill. Contest further excludes predicted kills of the
last living enemy, where a follow-up may be impossible. Quiet updates
only the complementary no-unique-kill branch. Blend averages Reserve
and Split, and Policy applies Static first and Blend thereafter. The
latter choices are exploratory, selected after viewing development fits.
FixedHP keeps the exact Reserve conversion coefficients and the
projected casualty update but holds the nonfatal forecast at the coarse
estimate. ReverseHP reverses just that contribution, with no refit.
These tests distinguish conditional price changes from the forecast
of nonfatal trauma itself. Net and Hurt scores are mean squared errors
in signed losses and hundreds of HP, not probability losses.
Later decisions share rounds and can share labels. Bootstrap intervals are
paired over series, conditional on development fits. No claim about intent
or the causal effect of a player's choices. All inputs are spectator only.
"""

import numpy as np
import pandas as pd
from apatitevalue16 import (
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
    logistic,
    overlap,
    prepare,
    probe,
    report,
    rounds,
    saved,
    scale,
    targets,
    update,
)


def damage(z, u, now):
    with np.load(OUT / "popfire-local.npz") as f:
        raw = f["events"]
    raw = raw[(raw[:, 5] == 0) & (raw[:, 6] > 0) & (raw[:, 3] >= 0)]
    assert np.all(np.diff(raw[:, 0]) >= 0)
    r = z["r"][u]
    lo, hi = np.searchsorted(raw[:, 0], [r, r + 1])
    hurt = np.zeros((len(u), 10))
    for j, (a, b, tick) in enumerate(zip(lo, hi, z["tick"][u], strict=True)):
        e = raw[a:b]
        within = (e[:, 1] > tick) & (e[:, 1] <= tick + 192)
        hurt[j] = np.bincount(e[within, 3], weights=e[within, 6], minlength=10)
    dead = z["dead"][u] <= 192
    hp = now[:, :, 5]
    assert not np.any(dead & (hp <= 0))
    lost = np.minimum(hp, hurt) * (~dead) / 100
    sign = np.where(np.arange(10) < 5, -1.0, 1.0)
    return np.c_[dead @ sign, lost @ sign]


def reserve(x, t, v, extra, y, prior, lead, weights, cost, direction, count):
    # Linear forecasts per branch. No branch is selected with held labels.
    def expected(q, train):
        xt = q[train]
        ridge = 300 * np.eye(q.shape[1])
        ridge[0, 0] = 0
        beta = np.linalg.solve(xt.T @ xt + ridge, xt.T @ cost[train])
        return (q[v] @ beta).clip(-3, 3)

    q = {k: np.c_[x, scale(extra[k], t)] for k in ("static", "screen")}
    q.update(base=x, full=np.c_[q["screen"], scale(extra["split"], t)])
    pred = {}
    probs = {}
    for path in (True, False):
        w = weights if path else np.ones((v.sum(), 1))
        arms = range(w.shape[1])
        train = [t & (lead == j) if path else t for j in arms]
        forecasts = {
            k: np.stack([expected(f, a) for a in train], axis=1) for k, f in q.items() if path or k in ("base", "full")
        }
        if path:
            for k, b in forecasts.items():
                probs[k] = (b * w[..., None]).sum(1)
        for label, columns in [("reserve", [0, 1]), ("body", [0]), ("wound", [1])]:
            if not path and label != "reserve":
                continue
            obs = cost[:, columns]
            indicator = np.eye(len(w[0]))[lead] if path else np.ones((len(y), 1))
            # One common price plus a separate intercept and slopes per lead.
            side = indicator[:, 1:]
            priced = np.c_[x, side, obs, (obs[:, None, :] * side[:, :, None]).reshape(len(y), -1)]
            coef = fit(priced[t], y[t], 100, prior[t])
            n = x.shape[1]
            h = n + side.shape[1]
            logit = (prior[v] + x[v] @ coef[:n])[:, None] + np.r_[0, coef[n:h]]
            slope = coef[h : h + len(columns)] + np.vstack(
                [np.zeros((1, len(columns))), coef[h + len(columns) :].reshape(-1, len(columns))]
            )

            def marginal(k, logit=logit, forecasts=forecasts, columns=columns, slope=slope, w=w):
                return (expit(logit + (forecasts[k][:, :, columns] * slope).sum(2)) * w).sum(1)

            diff = marginal("full") - marginal("base")
            if path:
                pred[label] = direction + diff
                if label == "reserve":
                    step = (
                        expit(logit + (forecasts["full"] * slope).sum(2))
                        - expit(logit + (forecasts["base"] * slope).sum(2))
                    ) * w
                    np.testing.assert_allclose(step.sum(1), diff, atol=1e-12)
                    pred["decisive"] = direction + step[:, 1:].sum(1)
                    pred["contest"] = direction + (step[:, 1:] * (count[v, ::-1] > 1)).sum(1)
                    pred["quiet"] = direction + step[:, 0]
                    hybrid = forecasts["full"].copy()
                    hybrid[:, :, 1] = forecasts["base"][:, :, 1]
                    fixed = (expit(logit + (hybrid * slope).sum(2)) * w).sum(1) - marginal("base")
                    pred["fixed_hp"] = direction + fixed
                    pred["reverse_hp"] = direction + 2 * fixed - diff
                    pred["mirror"] = direction - diff
                    pred["static"] = direction + marginal("static") - marginal("base")
                    pred["minimal"] = direction + marginal("screen") - marginal("base")
            else:
                pred["plain"] = diff
    return pred, probs


def revisions(x, t, v, extra, stage, y, prior, count, assets):
    values = np.eye(5)[stage]
    gap = count[:, 0] - count[:, 1]
    context = np.c_[np.ones(len(y)), gap, count == 1, count.min(1) / 3]
    interaction = values[:, 1:, None] * context[:, None, :]
    priced = np.c_[x[t], interaction[t].reshape(t.sum(), -1)]
    coef = fit(priced, y[t], 140, prior[t])
    common = prior[v] + x[v] @ coef[: x.shape[1]]
    offsets = context[v] @ coef[x.shape[1] :].reshape(4, -1).T
    price = expit(common[:, None] + np.c_[np.zeros(v.sum()), offsets])
    screen = np.c_[x, scale(extra["screen"], t)]
    hit = stage > 0
    tside = stage % 2 == 1
    keeps = hit & (stage <= 2)
    falls = stage > 2

    def head(raw, train, label):
        return logistic(raw, t & train, v, label.astype(float), 300, np.zeros(len(stage)))

    meet = head(screen, t, hit)
    chance = head(screen, hit, keeps)
    a = head(x, hit & tside, keeps)
    b = head(x, hit & ~tside, keeps)
    value_t = a * price[:, 1] + (1 - a) * price[:, 3]
    value_ct = b * price[:, 2] + (1 - b) * price[:, 4]
    change = meet * (value_t - value_ct)
    first = head(x, hit, tside)
    pred = {}
    probs = {}
    pred["direction"] = change * (head(screen, hit, tside) - first)
    amount = meet * chance * (price[:, 1] - price[:, 2])
    cost = meet * (1 - chance) * (price[:, 3] - price[:, 4])

    def read(f):
        return head(f, keeps, tside), head(f, falls, tside)

    good, bad = read(x)

    full = np.c_[screen, scale(extra["split"], t)]
    keep, fall = read(full)
    pred["split"] = amount * (keep - good) + cost * (fall - bad)
    lead = np.where(hit, 2 - tside.astype(int), 0)
    p = head(screen, hit, tside)
    weights = np.c_[1 - meet, meet * p, meet * (1 - p)]
    added, probs = reserve(x, t, v, extra, y, prior, lead, weights, assets, pred["direction"], count)
    pred.update(added)
    return pred, probs


def run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    keys = [
        "arrival",
        "direction",
        "split",
        "reserve",
        "body",
        "wound",
        "mirror",
        "static",
        "minimal",
        "plain",
        "decisive",
        "contest",
        "quiet",
        "fixed_hp",
        "reverse_hp",
    ]
    out = {k: np.full(len(r), np.nan) for k in keys}
    law = {k: np.full((len(r), 2), np.nan) for k in ["base", "static", "screen", "full"]}
    null = np.zeros(len(r))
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
        nb = logistic(x, no, v, target, 300, prior)
        q = np.c_[x, scale(coarse, t)]
        prob = logistic(q, t, v, plant, 125, null)
        arrival = prob * converted + (1 - prob) * nb
        out["arrival"][v] = arrival
        correction, predict = revisions(q, t, v, blocks, stage, target, prior, p["count"], net)
        for name, b in correction.items():
            out[name][v] = (arrival + b).clip(0, 1)
        for name, b in predict.items():
            law[name][v] = b
    out["blend"] = (out["reserve"] + out["split"]) / 2
    out["policy"] = np.where(p["first"], out["static"], out["blend"])
    assert np.isfinite(list(out.values())).all()
    return out, law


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
    blocks = overlap(z, u, data)
    blocks.update(lanescores(z, u, data))
    stage, lag, shooter = labels(z, u)
    net = damage(z, u, data[0])
    groups = dict(first=first, all=np.ones(len(u), bool), later=~first)
    rows = []
    r = z["r"][u]
    print("sizes", len(u), first.sum(), (~first & ~post).sum(), (net[:, 1] != 0).sum(), flush=True)
    for s in SPLIT:
        p, law = run(z, d, u, s, prepared, paths, plant, other, coarse, blocks, stage, net)
        if s == "strict":
            assert abs(((y[first] - p["arrival"][first]) ** 2).mean() - 0.179949922) < 1e-8
            assert abs(((y[first] - p["direction"][first]) ** 2).mean() - 0.179802576) < 1e-8
            assert abs(((y[~first] - p["split"][~first]) ** 2).mean() - 0.115019994) < 1e-8
        for tag, mask in groups.items():
            if tag in ("later", "first"):
                print(
                    s,
                    tag,
                    {key: round(float(((a[mask] - y[mask]) ** 2).mean()), 7) for key, a in p.items()},
                    flush=True,
                )
            pairs = [("direction", "arrival"), ("body", "direction"), ("wound", "direction"), ("plain", "direction")]
            pairs.extend([("reserve", k) for k in p if k != "reserve"])
            for key in ("contest", "quiet", "decisive", "blend", "policy"):
                pairs.extend([(key, "direction"), (key, "split")])
            pairs.append(("policy", "arrival"))
            for key, ref in pairs:
                report(rows, s, tag, mask, key, ref, p, y, fr)
                if tag != "first":
                    rounds(rows, s, mask, "round_" + tag, p, key, ref, y, fr, r)
            if tag == "all":
                continue
            for j, kind in enumerate(["net", "hurt"]):
                vals = {k: b[:, j] for k, b in law.items()}
                for ref in ("base", "screen", "static"):
                    report(rows, s, kind + "_" + tag, mask & ~post, "full", ref, vals, net[:, j], fr)
        if s == "strict":
            for sign in (1, -1):
                k = np.argmax(np.where(~first & ~post & (lag > 32), sign * (p["reserve"] - p["direction"]), -1))
                print(
                    fr.iloc[k][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[k]],
                    lag[k],
                    shooter[k],
                    stage[k],
                    y[k],
                    net[k],
                    {j: round(float(p[j][k]), 4) for j in ["arrival", "direction", "split", "reserve"]},
                    {j: np.round(law[j][k], 3).tolist() for j in ["base", "full"]},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "lazulitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
