"""Cerussite. Can route forecasts update the chance of winning?

Reproduce Lazulite. Substitute route-aware predicted manpower changes
at the same conditional odds and prices. Hold the probability of a
change fixed in the main comparison. Separately adjust for encounter
frequency, with a third model replacing both terms. Also try updating
only the part of the predicted change attributable to the route block
relative to straight lines. Compare road_mix and air_mix on strict
later decisions weighted equally by round. No fitting on held
forecasts. Postplant predictions unchanged. Spectator development.
"""

import numpy as np
import pandas as pd
from apatitescore16 import FILE, given, parts, read
from cerussitecheck16 import pooled as routes
from lazulitebank16 import FILE as LABEL
from lazulitecheck16 import pooled
from scheelitevalue16 import (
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
    saved,
    scale,
    stats,
    targets,
    update,
)
from sinhalitevalue16 import run


def setup():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    reg, here, _, _, p, post = prepared
    data = probe(z, u, post)
    paths = lanes(data, features(data))["live"]
    plant, other, _ = targets(z, u, data, post, d)
    coarse = danger(z, u, data)["coarse"]
    cover = lanescores(z, u, data)["screen"]
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    aim = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], aim, aim * p["first"][:, None]]
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["u"], u[~post])
    stage, lag, _ = labels(z, u)
    hit = stage > 0
    is_t = stage % 2 == 1
    np.testing.assert_array_equal(is_t[~post], b["a"] < 5)
    np.testing.assert_array_equal(hit[~post], b["a"] < 10)
    count = p["count"]
    context = np.c_[np.ones(len(u)), count[:, 0] - count[:, 1], count == 1, count.min(1) / 3]
    interactions = (np.eye(5)[stage, 1:, None] * context[:, None, :]).reshape(len(u), -1)

    with np.load(LABEL) as f:
        g = dict(f)
    np.testing.assert_array_equal(b["u"], g["u"])
    gain = np.zeros((len(u), 2))
    gain[~post, 0] = g["gap"] > 0
    gain[~post, 1] = g["gap"] < 0
    active = gain.sum(1) > 0
    contrast = (gain[..., None] * context[:, None, :]).reshape(len(u), -1)

    def panel(s):
        q = pooled(g, s, "pool")
        road = routes(g, s, "road")
        air = routes(g, s, "air")
        law5 = dict(
            net=q[:, :2],
            road=road[:, :2],
            air=air[:, :2],
            park=routes(g, s, "park")[:, :2],
            direct=road[:, 2:4],
            retained=road[:, 8:10],
            first=road[:, 4:6],
        )
        law = {}
        law["cross"] = parts(read(b, s, "cross")[..., 0])[2]
        keys = ("coarse", "spread", "last", "pocket", "pair") if s != "strict" else ("coarse",)
        anchor = run(z, d, u, s, prepared, paths, plant, other, dict.fromkeys(keys, coarse), {})[0]["arrival"]
        out = dict(arrival=anchor)
        for train, test in zip(*z[s], strict=True):
            fitset, held = train[u], test[u]
            legal = np.isin(demos, np.unique(demos[r[fitset]]))
            assert not legal[r[held]].any()
            prior = update(reg, here, legal, y, 100)
            t = fitset & ~post
            v = held & ~post
            x = np.c_[intercept(scale(base, t)), scale(coarse, t)]
            extended = np.c_[x, scale(cover, t)]
            coef = fit(np.c_[x[t], interactions[t]], target[t], 140, prior[t])
            offset = prior[v] + x[v] @ coef[: x.shape[1]]
            diff = context[v] @ coef[x.shape[1] :].reshape(4, -1).T
            price = expit(offset[:, None] + np.c_[np.zeros(v.sum()), diff])

            def model(a, ix, label, v=v):
                return logistic(a, ix, v, label.astype(float), 300, np.zeros(len(u)))

            inc = model(extended, t, hit)
            start = model(x, t & hit, is_t)
            end = model(extended, t & hit, is_t)
            live_t = model(x, t & is_t, stage <= 2)
            live_c = model(x, t & hit & ~is_t, stage <= 2)
            t_price = price[:, 1] * live_t + price[:, 3] * (1 - live_t)
            c_price = price[:, 2] * live_c + price[:, 4] * (1 - live_c)
            margin = t_price - c_price

            def set_price(name, adj, v=v):
                out.setdefault(name, anchor.copy())[v] = (anchor[v] + adj).clip(0, 1)

            delta = inc * (end - start) * margin
            set_price("direction", delta)
            cross = given(law["cross"][held[~post]])
            mix = 0.5 * (delta + inc * (cross - start) * margin)
            set_price("apatite", mix)
            beta = fit(np.c_[x[t], contrast[t]], target[t], 140, prior[t])
            common = prior[v] + x[v] @ beta[: x.shape[1]]
            paths5 = context[v] @ beta[x.shape[1] :].reshape(2, -1).T
            prices = expit(common[:, None] + paths5)
            value = prices[:, 0] - prices[:, 1]
            occurs = model(extended, t, active)
            rate = model(x, t & active, gain[:, 0])
            geo = model(extended, t & active, gain[:, 0])
            set_price("geometry", occurs * (geo - rate) * value)
            for name, arr in law5.items():
                a = arr[held[~post]]
                adj = occurs * (given(a) - rate) * value
                set_price(name, adj)
                set_price(name + "_mix", 0.5 * (adj + mix))
                if name in ("road", "air", "net"):
                    team = given(a)
                    gap = prices[:, 0] * team + prices[:, 1] * (1 - team) - expit(common)
                    shift = (a.sum(1) - occurs) * gap
                    set_price(name + "_joint", 0.5 * (adj + mix + shift))
                    set_price(name + "_incidence", 0.5 * (adj + mix) + shift)
            idx = held[~post]
            change = given(road[idx, :2]) - given(air[idx, :2])
            control = given(q[idx, :2])
            set_price("route_only", 0.5 * (mix + occurs * (control - rate + change) * value))
            set_price("blend", 0.5 * mix + 0.5 * occurs * (0.5 * (control + given(road[idx, :2])) - rate) * value)
        if s == "strict":
            ix = p["first"]
            np.testing.assert_allclose(((anchor[ix] - target[ix]) ** 2).mean(), 0.179949922, atol=1.0e-8)
            np.testing.assert_allclose(((out["direction"][ix] - target[ix]) ** 2).mean(), 0.179802576, atol=1.0e-8)
            np.testing.assert_allclose(((out["apatite"][ix] - target[ix]) ** 2).mean(), 0.179802022, atol=1.0e-8)
            np.testing.assert_allclose(((out["net_mix"][ix] - target[ix]) ** 2).mean(), 0.179584932, atol=1.0e-8)
        return out

    return fr, r, p["first"], target, panel


def main():
    fr, r, first, y, panel = setup()
    rows = []
    for s in SPLIT:
        out = panel(s)
        print(s, flush=True)
        for label, ix in dict(first=first, all=np.ones(len(y), bool), later=~first).items():
            sq = pd.DataFrame({k: (a[ix] - y[ix]) ** 2 for k, a in out.items()})
            sq["series"] = fr.series.to_numpy()[ix]
            summary = sq.groupby(r[ix]).agg({**dict.fromkeys(out, "mean"), "series": "first"})
            pairs = [(k, "net_mix") for k in out if k != "net_mix"]
            pairs.extend(("road_mix", k) for k in ("arrival", "apatite", "air_mix", "park_mix", "direct_mix"))
            pairs.extend([("road_joint", "air_joint"), ("road_joint", "road_mix")])
            for k, ref in pairs:
                for tag, f in [("", sq), ("_round", summary)]:
                    if label == "first" and tag:
                        continue
                    a = f[k].to_numpy()
                    base = f[ref].to_numpy()
                    rows.append(
                        dict(
                            split=s,
                            scope=label + tag,
                            model=k,
                            ref=ref,
                            n=len(f),
                            score=a.mean(),
                            base=base.mean(),
                            gain=(base - a).mean(),
                            **stats(f, base - a),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cerussiteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='later_round' and model=='road_mix' and ref=='air_mix'").to_string(index=False))


if __name__ == "__main__":
    main()
