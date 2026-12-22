"""Apatite. Does the neural killer-side forecast improve Direction?

Hold the encounter and side-conditional survival odds in Scheelite
Direction fixed. Replace only the killer-side probability with a 50-50
blend of Direction and Apatite. Price the difference from the baseline
conditional forecast at the same fold-specific outcome prices. No
training on held predictions. Primary strict later T victory Brier with
one weight per round. Includes postplant at unchanged prices.
Secondary all-neural, simpler cover, movement controls, direct pair
head, and incidence substitutions. Development only.
"""

import numpy as np
import pandas as pd
from apatitescore16 import FILE, given, parts, read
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

    def panel(s):
        law = {}
        for name in ("cross", "blank", "cycle", "still"):
            q = read(b, s, name)
            law[name] = parts(q[..., 0])[2]
            if name == "cross":
                law["direct"] = parts(q[..., 6])[2]
                law["live"] = parts(q[..., 1])[2]
                law["damage"] = parts(q[..., 5])[2]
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
            for name, q in law.items():
                proba = q[held[~post]]
                team = given(proba)
                change = inc * (team - start) * margin
                set_price(name, change)
                set_price("mix" if name == "cross" else name + "_mix", 0.5 * (delta + change))
                if name == "cross":
                    set_price("pace", proba.sum(1) * (team - start) * margin)
                    set_price("only_motion", delta + inc * (team - given(law["still"][held[~post]])) * margin)
        if s == "strict":
            ix = p["first"]
            np.testing.assert_allclose(((anchor[ix] - target[ix]) ** 2).mean(), 0.179949922, atol=1.0e-8)
            np.testing.assert_allclose(((out["direction"][ix] - target[ix]) ** 2).mean(), 0.179802576, atol=1.0e-8)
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
            for k in out:
                ref = "direction" if k != "direction" else "arrival"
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
    df.to_csv(OUT / "apatiteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='later_round' and model=='mix'").to_string(index=False))


if __name__ == "__main__":
    main()
