"""Chrysoberyl: what is a second gun kill worth beyond the first?

Rebuild Lazulite net_mix (Apatite and five-second net change) on the
9,020 development reads. Primary: add half the conditional sequence
correction, strict later reads with equal weight per round. No new GPU
training. All held archive predictions enter only evaluation, never a
fit. Keep already planted reads unchanged.

For each hypothetical first gun kill side forecast one of six mutually
exclusive outcomes through five seconds: no unique second gun death,
repeat by the same killer, allied followup, quick trade, other revenge,
or split fights (opposing kill elsewhere). A trade requires a distinct
teammate to kill the killer within 96 ticks and survive that tick. Split
refers to distinct participants, not established independent fights.
Unknown or tied first opposing gun kills do not enter the correction.
Sum the held Cassiterite pair probabilities by first killer side. Its
answer heads are indexed by the SECOND killer, hence reversed. Train
the reference law within each fold via ridge on observed continuations
given that side. Fit a separate T-win price per path with roster count
interactions. Shift only the conditional distribution of continuations,
holding the first gun kill law fixed throughout. All teams and maps use
their own refits. Post-read casualties and outcomes are only labels.

Coarse changes only single, same-side and opposite-side mass. Detail
redistributes that mass across individual subtypes. Tempo changes only
the incidence of a second kill. Blank, still and blind substitute held
controls while preserving Chain's opening side law. Mirror reverses the
update. Forecast intervals resample whole series with fits fixed. No
causal interpretation. Refit panels overlap.

Exploratory decomposition of Detail: Repeat swaps only repeated killer
versus ally; Revenge changes who died on the response, holding the
rapid-trade fraction fixed; Speed changes rapid trade vs slower or
nonqualifying kill of that first attacker. Return means both. The
Detail increment before clipping equals the sum of all three. Pooled
uses a shrinkage reference from training transitions by side and number
alive instead of the linear reference. Orthogonal uses prices refit
controlling for actual net loss direction in training only; at inference
the net-shift logit term is zero in every branch. Diagnostic only. The
path score includes the unresolved first-event class, whose predicted
mass is common in both models. Class diagnostics sum across both sides.
"""

import numpy as np
import pandas as pd
from garnetcue16 import stats
from lazulitevalue16 import (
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
    prepare,
    probe,
    report,
    rounds,
    saved,
    scale,
    targets,
    update,
)


def load(name, u):
    with np.load(OUT / f"{name}-local.npz") as f:
        np.testing.assert_array_equal(f["u"], u)
        return dict(f)


def roles(first, same, back, repeat, fall, trade):
    return np.stack([first - same - back, repeat, same - repeat, trade, fall - trade, back - fall], -1)


def stages(a):
    # Rows identify the SECOND killer except for 'first'.
    n = len(a)
    edge = a.reshape(n, 2, 25, -1).sum(2)
    first, _, trade, same, back, fall, repeat = np.moveaxis(edge[..., :7], 2, 0)
    return roles(first, same, back[:, ::-1], repeat, fall[:, ::-1], trade[:, ::-1])


def forecast(u, g, s):
    possible = g["possible"]

    def side(name):
        packed = load(name, u)["pred"].astype(float) / 65535
        out = np.zeros((*possible.shape, packed.shape[1]))
        out[possible] = packed
        return out

    net = load(f"lazulitepool-{s}-pool", u)["pred"][:, :2].astype(float) / 65535
    cross = side(f"apatitenet-{s}-cross")[..., 0].reshape(len(u), 2, 25).sum(2)
    law = {}
    for key in ("chain", "blank", "direct", *(("blind", "still", "wrong", "silent") if s == "strict" else ())):
        arr = side(f"cassiteritenext-{s}-{key}")
        packed = stages(arr[..., 9:] if key == "direct" else arr)
        if key != "direct":
            assert packed.min() > -0.002
        # Quantization can give small negatives. The independent direct heads
        # are not constrained to be coherent, clip and renormalize per side.
        if key == "chain":
            mass = packed.sum(2).clip(0, 1)
            assert mass.sum(1).max() < 1.002
            mass /= mass.sum(1, keepdims=True).clip(1.0)
        prob = packed.clip(0)
        den = prob.sum(2, keepdims=True)
        law[key] = np.where(den > 0, prob / den.clip(1e-12), np.full_like(prob, 1 / 6))
    return net, cross, mass, law


def simplex(p):
    a = np.sort(p, axis=1)[:, ::-1]
    cut = ((a.cumsum(1) - 1) / np.arange(1, 7)).max(1)
    return (p - cut[:, None]).clip(0)


def condprice(x, t, v, y, prior, ctx, truth, contrast, count):
    side = truth.sum(2)
    realized = truth.reshape(len(y), 12)
    interaction = (realized[:, :, None] * ctx[:, None, :]).reshape(len(y), -1)
    n = x.shape[1]
    coef = fit(np.c_[x[t], interaction[t]], y[t], 140, prior[t])
    common = prior[v] + x[v] @ coef[:n]
    slopes = ctx[v] @ coef[n:].reshape(12, -1).T
    price = expit(common[:, None] + slopes).reshape(-1, 2, 6)
    adj = fit(np.c_[x[t], interaction[t], contrast[t]], y[t], 140, prior[t])
    value = prior[v] + x[v] @ adj[:n]
    net_price = expit(value[:, None] + ctx[v] @ adj[n : n + interaction.shape[1]].reshape(12, -1).T).reshape(-1, 2, 6)
    base = []
    stable = []
    bucket = count[:, 0].astype(int) * 6 + count[:, 1].astype(int)
    for j in range(2):
        k = t & (side[:, j] > 0)
        xt = x[k]
        reg = np.eye(n) * 400
        reg[0, 0] = 0
        beta = np.linalg.solve(xt.T @ xt + reg, xt.T @ truth[k, j])
        base.append(simplex(x[v] @ beta))
        pooled = np.zeros((36, 6))
        np.add.at(pooled, bucket[k], truth[k, j])
        pooled += 40 * truth[k, j].mean(0)
        stable.append((pooled / pooled.sum(1, keepdims=True))[bucket[v]])
    return price, np.stack(base, 1), net_price, np.stack(stable, 1)


def condition(a, ref, groups):
    ans = np.zeros_like(a)
    for group in groups:
        b = ref[:, :, group]
        den = b.sum(2, keepdims=True)
        target = a[:, :, group].sum(2, keepdims=True)
        ans[:, :, group] = target * np.where(den > 1e-9, b / den.clip(1e-9), 1 / len(group))
    np.testing.assert_allclose(ans.sum(2), 1.0, atol=1e-7)
    return ans


def given(x):
    return x[:, 0] / x.sum(1).clip(1e-9)


def run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth):
    reg, here, _, _, p, post = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    current = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], current, current * p["first"][:, None]]
    net, cross, mass, law = forecast(u[~post], g, s)
    keys = [
        "repeat",
        "revenge",
        "speed",
        "return",
        "orthogonal",
        "pooled",
        "pool_detail",
        "arrival",
        "apatite",
        "net_mix",
        "coarse",
        "detail",
        "tempo",
        "mirror",
        "full",
        "solo",
        "sequence",
        *law,
    ]
    out = {k: np.full(len(u), np.nan) for k in keys}
    gain = np.zeros((len(u), 2))
    gain[~post, 0] = g["gap"] > 0
    gain[~post, 1] = g["gap"] < 0
    active = gain.sum(1) > 0
    is_t = stage % 2 == 1
    hit = stage > 0
    count = p["count"]
    ctx = np.c_[np.ones(len(u)), count[:, 0] - count[:, 1], count == 1, count.min(1) / 3]
    detail = (np.eye(5)[stage, 1:, None] * ctx[:, None, :]).reshape(len(u), -1)
    contrast = (gain[:, :, None] * ctx[:, None, :]).reshape(len(u), -1)
    ref = np.zeros_like(truth)
    marginal = np.zeros_like(truth)
    seen = np.zeros(len(u), int)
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
        seen[v] += 1
        h = held[~post]
        extended = np.c_[q, scale(cover, t)]
        coef = fit(np.c_[q[t], detail[t]], target[t], 140, prior[t])
        offset = prior[v] + q[v] @ coef[: q.shape[1]]
        diff = ctx[v] @ coef[q.shape[1] :].reshape(4, -1).T
        price = expit(offset[:, None] + np.c_[np.zeros(v.sum()), diff])

        def model(a, m, b, v=v):
            return logistic(a, m, v, b.astype(float), 300, np.zeros(len(u)))

        inc = model(extended, t, hit)
        start = model(q, t & hit, is_t)
        end = model(extended, t & hit, is_t)
        live_t = model(q, t & is_t, stage <= 2)
        live_c = model(q, t & hit & ~is_t, stage <= 2)
        margin = price[:, 1] * live_t + price[:, 3] * (1 - live_t) - (price[:, 2] * live_c + price[:, 4] * (1 - live_c))
        mix = 0.5 * inc * (end + given(cross[h]) - 2 * start) * margin
        out["apatite"][v] = (arrival + mix).clip(0, 1)
        beta = fit(np.c_[q[t], contrast[t]], target[t], 140, prior[t])
        common = prior[v] + q[v] @ beta[: q.shape[1]]
        prices = expit(common[:, None] + ctx[v] @ beta[q.shape[1] :].reshape(2, -1).T)
        occurs = model(extended, t, active)
        rate = model(q, t & active, gain[:, 0])
        change = occurs * (given(net[h]) - rate) * (prices[:, 0] - prices[:, 1])
        anchor = (arrival + 0.5 * (change + mix)).clip(0, 1)
        out["net_mix"][v] = anchor
        # The CPU law and all prices are fit before using held conditional predictions.
        win, control, orth, pooled = condprice(extended, t, v, target, prior, ctx, truth, contrast, count)
        px = mass[h, :, None]
        new = law["chain"][h]
        ref[v] = px * control
        marginal[v] = px * new
        broad = condition(new, control, [[0], [1, 2], [3, 4, 5]])
        tempo = condition(new, control, [[0], [1, 2, 3, 4, 5]])
        victim = condition(new, control, [[0], [1], [2], [3, 4], [5]])
        double = (win[:, :, :3] * (new[:, :, :3] - broad[:, :, :3]) * px).sum((1, 2))
        revenge = (win[:, :, 3:] * (victim[:, :, 3:] - broad[:, :, 3:]) * px).sum((1, 2))
        speed = (win[:, :, 3:] * (new[:, :, 3:] - victim[:, :, 3:]) * px).sum((1, 2))
        np.testing.assert_allclose(double + revenge + speed, (win * (new - broad) * px).sum((1, 2)), atol=1e-8)
        broad_pool = condition(new, pooled, [[0], [1, 2], [3, 4, 5]])
        for name, increment in dict(
            repeat=double,
            revenge=revenge,
            speed=speed,
            **{"return": revenge + speed},
            orthogonal=(orth * (new - control) * px).sum((1, 2)),
            pooled=(win * (new - pooled) * px).sum((1, 2)),
            pool_detail=(win * (new - broad_pool) * px).sum((1, 2)),
        ).items():
            out[name][v] = (anchor + 0.5 * increment).clip(0, 1)
        shift = (win * (new - control) * px).sum((1, 2))
        out["full"][v] = (anchor + shift).clip(0, 1)
        out["solo"][v] = (arrival + shift).clip(0, 1)
        out["mirror"][v] = (anchor - 0.5 * shift).clip(0, 1)
        out["sequence"][v] = (anchor + 0.5 * shift).clip(0, 1)
        out["detail"][v] = (anchor + 0.5 * (win * (new - broad) * px).sum((1, 2))).clip(0, 1)
        for name, b in {**{k: arr[h] for k, arr in law.items()}, "coarse": broad, "tempo": tempo}.items():
            out[name][v] = (anchor + 0.5 * (win * (b - control) * px).sum((1, 2))).clip(0, 1)
    assert np.isfinite(list(out.values())).all()
    np.testing.assert_array_equal(seen, ~post)
    return out, ref, marginal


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
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        for tag, k in dict(first=first, later=~first, all=np.ones(len(y), bool)).items():
            if tag != "all":
                print(s, tag, {key: round(float(((v[k] - y[k]) ** 2).mean()), 8) for key, v in p.items()}, flush=True)
            pairs = [(key, "net_mix") for key in p if key not in ("arrival", "apatite", "net_mix", "chain")]
            pairs.extend(
                ("sequence", key)
                for key in (
                    "arrival",
                    "apatite",
                    "coarse",
                    "tempo",
                    "blank",
                    "direct",
                    "blind",
                    "wrong",
                    "still",
                    "silent",
                )
                if key in p
            )
            for key, base in pairs:
                report(rows, s, tag, k, key, base, p, y, fr)
                if tag != "first":
                    rounds(rows, s, k, tag + "_round", p, key, base, y, fr, r)
            if tag != "all":
                mask = k & ~post
                loss = ((law[mask] - truth[mask]) ** 2).sum((1, 2))
                original = ((ref[mask] - truth[mask]) ** 2).sum((1, 2))
                null = (truth[mask].sum((1, 2)) - ref[mask].sum((1, 2))) ** 2
                loss += null
                original += null
                if s == "strict":
                    for j, name in enumerate(["single", "double", "ally", "trade", "revenge", "split"]):
                        report(
                            rows,
                            s,
                            name + "_" + tag,
                            mask,
                            "chain",
                            "cpu",
                            {"chain": law[:, :, j].sum(1), "cpu": ref[:, :, j].sum(1)},
                            truth[:, :, j].sum(1),
                            fr,
                        )
                rows.append(
                    dict(
                        split=s,
                        scope="path_" + tag,
                        model="chain",
                        ref="cpu",
                        n=mask.sum(),
                        score=loss.mean(),
                        base=original.mean(),
                        gain=(original - loss).mean(),
                        **stats(fr[mask], original - loss),
                    )
                )
        if s == "strict":
            for sign in (1, -1):
                i = np.argmax(np.where(~first & ~post, sign * (p["sequence"] - p["net_mix"]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    np.round(ref[i], 3),
                    np.round(law[i], 3),
                    truth[i],
                    p["sequence"][i],
                    p["net_mix"][i],
                    y[i],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "chrysoberylvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
