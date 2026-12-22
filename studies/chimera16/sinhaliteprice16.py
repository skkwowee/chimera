"""Sinhalite. Does a forecast of the return kill add to Coarse?

Learn a return probability on Coarse inputs in each outer training
fold. Estimate the difference of conditional logit win prices with
vs without the return. Multiply by the gap between the ten-player
forecast and that baseline and add the result to the Coarse estimate.
No held forecasts enter training. Actual responses on held clocks are
hindsight diagnostics. Strict first development T-win Brier primary.
"""

import numpy as np
import pandas as pd
from danburitevalue16 import (
    OUT,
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
    saved,
    scale,
    stats,
    targets,
    update,
)
from sinhalitescore16 import FILE, read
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
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    aim = p["aim"][:, :7]
    base = np.c_[p["material"], p["access"], p["dynamic"][:, 7:], aim, aim * p["first"][:, None]]
    with np.load(FILE) as f:
        b = dict(f)
    np.testing.assert_array_equal(b["u"], u[~post])

    def expand(values):
        tmp = np.zeros(len(u))
        tmp[~post] = values
        return tmp

    eligible = expand(b["eligible"].any(1)) > 0
    sign = expand(np.where(b["k"] < 5, -1.0, 1.0))

    def panel(s):
        full = read(b["u"], s, "answer")
        blank = read(b["u"], s, "blank")

        def predict(v):
            return dict(kill=expand(v[..., 6].sum(1).clip(0, 1)), safe=expand(1 - (1 - v[..., 12]).prod(1)))

        odds = predict(full)
        ref = predict(blank)
        observed = dict(kill=expand(b["y"][..., 6].any(1)), safe=expand(b["y"][..., 7].any(1)))
        null = np.zeros(len(r))
        blocks = dict.fromkeys(("coarse", "spread", "last", "pocket", "pair"), coarse)
        anchor = run(z, d, u, s, prepared, paths, plant, other, blocks, {})[0]["coarse"]
        out = dict(coarse=anchor)
        for train, test in zip(*z[s], strict=True):
            fitset, held = train[u], test[u]
            legal = np.isin(demos, np.unique(demos[r[fitset]]))
            assert not legal[r[held]].any()
            prior = update(reg, here, legal, y, 100)
            t = fitset & ~post
            q = np.c_[intercept(scale(base, t)), scale(coarse, t)]
            fitrow = t & eligible
            active = held & eligible
            local = np.c_[q, sign, q[:, 1:] * sign[:, None]]
            for task, event in observed.items():
                prior_event = logistic(local, fitrow, active, event, 300, null)
                effects = np.c_[sign, event * 3, event * sign * 3]
                x = np.c_[q, effects]
                beta = fit(x[fitrow], target[fitrow], 300, prior[fitrow])
                base_log = prior[active] + x[active, :-2] @ beta[:-2]
                gain = expit(base_log + 3 * (beta[-2] + sign[active] * beta[-1])) - expit(base_log)
                for label, forecast in [("", odds[task]), ("_blank", ref[task]), ("_seen", event)]:
                    pred = out.setdefault(task + label, anchor.copy())
                    pred[active] = np.clip(anchor[active] + gain * (forecast[active] - prior_event), 0, 1)
                out.setdefault(task + "_base", np.zeros(len(u)))[active] = prior_event
        if s == "strict":
            ix = p["first"]
            np.testing.assert_allclose(((anchor[ix] - target[ix]) ** 2).mean(), 0.180128098, atol=1e-8)
        return out, observed, odds

    return fr, p["first"], eligible, target, panel


def main():
    fr, first, eligible, y, panel = setup()
    rows = []
    for s in SPLIT:
        out, obs, odds = panel(s)
        for label, ix in dict(
            first=first, all=np.ones(len(y), bool), active=eligible, opening=eligible & first
        ).items():
            for k, a in out.items():
                if k == "coarse":
                    continue
                if k.endswith("_base"):
                    if label not in ("active", "opening"):
                        continue
                    event = k.split("_")[0]
                    score = (odds[event][ix] - obs[event][ix]) ** 2
                    base = (a[ix] - obs[event][ix]) ** 2
                else:
                    score = (a[ix] - y[ix]) ** 2
                    base = (out["coarse"][ix] - y[ix]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=label,
                        model=k,
                        n=ix.sum(),
                        score=score.mean(),
                        base=base.mean(),
                        gain=(base - score).mean(),
                        **stats(fr[ix], base - score),
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sinhaliteprice.csv", index=False, float_format="%.10f")
    print(df.query("scope=='first' and model=='kill'").to_string(index=False))


if __name__ == "__main__":
    main()
