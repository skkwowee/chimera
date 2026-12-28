"""Isolate the two movers on identical +64 survivors. Development only."""

from functools import partial

import numpy as np
from scipy.special import expit
from worldreplystate16 import aux, compare, response, run, turns


def isolate(rows, calls, d, r, q, use, split, train, fold, model, win, t, ix, k, f, y, first, masks):
    event = y.sum(1)
    u = np.repeat(q, 4)
    bank = designs(t, ix, k, f, q, (32, 64))
    scores = {}
    forecasts = {}
    for name, (age, design, _) in bank.items():
        beta = model(design, y.ravel(), u)
        rate = np.exp((design * beta[fold[u]]).sum(1)).reshape(-1, 4)
        p = rate / (1 + rate.sum(1, keepdims=True))
        prob = p.sum(1)
        forecasts[name] = prob
        err = (prob - event) ** 2
        quiet = ((p - y) * masks[:, :, 0]).sum(1) ** 2
        scores[name] = np.c_[err + ((p - y) ** 2).sum(1), err, event * ((p / prob[:, None] - y) ** 2).sum(1), quiet]
        best = p.argmax(1)
        for threshold in [0.25, 0.5]:
            take = use & (p.max(1) >= threshold)
            ok = take & (y[q, best] == 1)
            lead = first + 64 - age
            calls.append(
                dict(
                    split=split,
                    model=name,
                    age=age,
                    threshold=threshold,
                    reads=use.sum(),
                    events=event[use].sum(),
                    expected=prob[use].sum(),
                    calls=take.sum(),
                    correct=ok.sum(),
                    ranked=((y[q, best] == 1) & use).sum(),
                    false=(take & ~ok).sum(),
                    forecast=p.max(1)[take].sum(),
                    half=(ok & (lead >= 32)).sum(),
                    one=(ok & (lead >= 64)).sum(),
                )
            )
    tests = [("both", n) for n in ["static", "shooter", "opener", "separate", "reverse", "peer", "early"]] + [
        ("combined", "separate"),
        ("combined", "both"),
        ("shooter", "opener"),
        ("shooter", "static"),
        ("opener", "static"),
        ("now96", "early96"),
        ("early", "early_static"),
        ("early96", "early_static"),
    ]
    compare(rows, d, r, use, 64, "motion", split, scores, tests, ["identity", "event", "conditional_mass", "quiet"])
    context = bank["both"][2]
    target = 0.998 * win + 0.001
    co = model(np.c_[context, event], target, q)[fold]
    raw = (context * co[:, :-1]).sum(1)

    def loss(p):
        return ((p - win) ** 2)[:, None]

    winners = dict(direct=loss(expit((context * model(context, target, q)[fold]).sum(1))))
    for name in ["both", "static"]:
        winners[name] = loss(expit(raw) + (expit(raw + co[:, -1]) - expit(raw)) * forecasts[name])
    for name, p in zip(["neural", "aux", "sham"], aux(context, win, event, train, fold, use)[:, :, 0].T, strict=True):
        winners[name] = loss(p)
    compare(
        rows,
        d,
        r,
        use,
        64,
        "value",
        split,
        winners,
        [("both", "direct"), ("both", "static"), ("aux", "neural"), ("aux", "sham"), ("aux", "direct")],
        ["winner"],
    )
    print(split, event[use].sum(), flush=True)


def designs(t, ix, k, f, q, ages):
    u = np.repeat(q, 4)
    edge = np.full(t["wall"].shape, -1)
    edge[t["e"], t["i"], t["j"]] = np.arange(len(t["e"]))
    bank = {}

    def make(age):
        ids = np.flatnonzero(t["age"] == age)
        h = ids[np.searchsorted(t["g"][ids], t["g"][ix])]
        for key in ("g", "r", "tick", "k", "v"):
            np.testing.assert_array_equal(t[key][h], t[key][ix])
        x = t["now"][h]
        a = (q[:, None], f)
        b = (q[:, None], k[:, None])
        assert (x[a][:, :, 5] > 0).all()
        own = np.where(np.arange(10) // 5 == k[:, None] // 5, 1, -1)
        resources = (x[:, :, [5, 6, 7]] * own[:, :, None] * (x[:, :, 5:6] > 0)).sum(1) / [100, 100, 4500]
        base = np.c_[np.ones(len(q)), k < 5, t["clock"][h] / 100, x[q, k, 5] / 100, x[q, k, 7] / 4500, resources]
        distance = np.linalg.norm(x[a][:, :, :3] - x[b][:, :, :3], axis=2)
        cue = np.log1p(t["cues"][h].sum(1))
        clear = t["wall"][h] & ~t["smoke"][h] & (x[:, :, 14, None] < 0.1)
        angle = np.exp(-t["angle"][h] / 16)
        src = (q[:, None], f, k[:, None])
        dst = (q[:, None], k[:, None], f)
        z = np.stack(
            [
                np.exp(-distance / 600),
                clear[src],
                clear[dst],
                angle[src],
                angle[src] * clear[src],
                angle[dst] * clear[dst],
            ],
            2,
        )
        z = np.concatenate([z, cue[a], np.broadcast_to(cue[b], cue[a].shape)], 2)
        e = edge[h][src]
        assert (e >= 0).all()
        options = t["options"][e]

        def ray(mover, mode=0, horizon=None):
            values = options[:, :, mode, :, mover]
            v = values.mean(2) if horizon is None else values[:, :, horizon]
            return np.stack([v, v * angle[src]], 2)

        def add(name, *extras):
            v = np.concatenate([z, *extras], 2)
            bank[name] = (age, np.c_[base[u], v.reshape(len(u), -1)], np.c_[base, v.max(1)])

        if age == 64 or len(ages) == 1:
            add("static")
            add("shooter", ray(0))
            add("opener", ray(1))
            add("both", ray(2))
            add("separate", ray(0), ray(1))
            add("combined", ray(0), ray(1), ray(2))
            add("reverse", ray(2, 1))
            add("peer", ray(2, 2))
            if age == 64:
                add("now96", ray(2, horizon=1))
        else:
            add("early96", ray(2, horizon=2))
            add("early_static")
            add("early", ray(2))

    for age in ages:
        make(age)
    return bank


if __name__ == "__main__":
    run(partial(turns, response=partial(response, extension=isolate)), "worldreplymovers16")
