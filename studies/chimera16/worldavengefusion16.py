"""Integrate potential firing lines with roster and movement models. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavenge16 import rotate as permute
from worldavengebasis16 import state_design
from worldavengepeek16 import OUT, callback, compare, fit, rotate, run, study


def joint(
    rows,
    split,
    meta,
    g,
    use,
    k,
    a,
    idx,
    h,
    now,
    actor,
    enemy,
    cache,
    args,
    features,
    tests,
    truth,
    lead,
    w,
    fold,
    pool,
    nav,
    valid,
    calls,
    *,
    audit,
    extension=None,
):
    study(
        rows,
        split,
        meta,
        g,
        use,
        k,
        a,
        idx,
        h,
        now,
        actor,
        enemy,
        cache,
        args,
        features,
        tests,
        truth,
        lead,
        w,
        fold,
        pool,
        nav,
        valid,
        calls,
        audit=[],
    )
    base, roster = cache["guard_designs"]
    _, u, s, v, _, _, down, _, data = cache["inputs"]
    rays = cache["angles"]
    peer = rotate(now[:, :, 5] > 0)
    sw = permute(k)
    new = rays[k, a, actor[k], 1]
    dry = rays[k, a, actor[k], 0]
    wrong = rays[k, a, peer[k, actor[k]], 1]
    np.testing.assert_array_equal(base[:, 7] > 0, new == 1)
    wall = data["dry"][v == actor[u], 0] * (now[k, a, 14] < 0.1)
    potential = new * (new < 1)
    opts = {
        "old": None,
        "peek": potential,
        "dry": dry * (new < 1),
        "noSmoke": np.maximum(dry, wall) * (new < 1),
        "wrong": wrong * (new < 1),
        "swap": potential[sw],
    }
    obs = np.flatnonzero(truth)
    risks = {}
    for name in ["both", "peek", "dry", "wrong"]:
        x = features[name]
        co = fit(x[obs], down[k[obs]], np.arange(len(obs)), w[:, k[obs]], True, pen=30)
        risks[name] = expit((x * co[fold[k]]).sum(1))
    chosen = {}
    n = pool(np.ones(len(k)))
    for scope, event, dt in [("trade", truth, lead), ("damage", a == cache["damage"][0][k], cache["damage"][1])]:

        def rate(x, event=event):
            co = fit(x, event, h, w[:, idx], True, pen=30)
            return np.exp((x * co[fold[k]]).sum(1))

        pred = {}
        for name, extra in opts.items():
            x = roster if extra is None else np.c_[roster, extra]
            z = base if extra is None else np.c_[base, extra]
            den = pool(rate(x))
            r = rate(z)
            pred[name] = (den / (1 + den), r / pool(r)[k])
        pred["mass"] = pred["peek"][0], pred["old"][1]
        pred["identity"] = pred["old"][0], pred["peek"][1]
        actual = pool(event)
        scores = {}
        conditional = {}
        for name, (mass, q) in pred.items():
            p = mass[k] * q
            np.testing.assert_allclose(pool(p), mass)
            if scope == "trade":
                chosen[name] = p
            err = (mass - actual) ** 2
            scores[name] = np.c_[err, pool((p - event) ** 2) + err]
            conditional[name] = pool((q - event) ** 2)[:, None]
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            pick = np.full(len(g), len(k))
            np.minimum.at(pick, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            for cutoff in [0.2, 0.4, 0.6]:
                sel = use & (peak >= cutoff)
                ok = sel & np.r_[event, False][pick]
                audit.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        events=actual[use].sum(),
                        predicted=mass[use].sum(),
                        calls=sel.sum(),
                        correct=ok.sum(),
                        false=(sel & ~ok).sum(),
                        expected=peak[sel].sum(),
                        half=(ok & (dt >= 0.75)).sum(),
                        second=(ok & (dt >= 1.25)).sum(),
                    )
                )
        comparisons = [("peek", key) for key in pred if key != "peek"]
        compare(rows, meta, g, use, 16, "fusion_" + scope, split, scores, comparisons, ["event", "player"])
        compare(
            rows,
            meta,
            g,
            use & (n >= 2) & (actual > 0),
            16,
            "fusion_" + scope + "_given",
            split,
            conditional,
            comparisons,
            ["identity"],
        )
    side = np.where(actor < 5, 1.0, -1.0)
    ctx = np.c_[
        args[24],
        side,
        args[13].reshape(len(g), 2, 5).sum(2),
        now[:, :, 5].reshape(len(g), 2, 5).sum(2) / 100,
        now[np.arange(len(g)), actor, 5] / 100,
    ]
    state = state_design(ctx, side, use)[0]
    y = args[23]
    exposure = np.c_[potential, features["peek"][:, -2:]]
    summary = np.column_stack([pool(x) / n.clip(1) for x in exposure.T])
    matched = np.c_[state, side[:, None] * summary]
    winners = {}
    paths = {}
    for tag, x in [("state", state), ("match", matched)]:
        reg = torch.full((x.shape[1] + 2,), 30.0, device="cuda", dtype=torch.float64)
        reg[state.shape[1] - 4 : state.shape[1]] = 10

        def coeff(z, reg=reg):
            return fit(z[idx], y[idx] * 0.998 + 0.001, np.arange(len(idx)), w[:, idx], True, pen=reg[: z.shape[1]])[
                fold
            ]

        def loss(prob):
            assert ((prob >= 0) & (prob <= 1)).all()
            return ((prob - y) ** 2)[:, None]

        winners[tag + "Direct"] = loss(expit((x * coeff(x)).sum(1)))
        co = coeff(np.c_[x, side * pool(truth), side * down])
        raw = (x * co[:, :-2]).sum(1)
        quiet = expit(raw)
        traded = expit(raw + side * co[:, -2])
        lost = expit(raw + side * co[:, -2:].sum(1))
        winners[tag + "Zero"] = loss(quiet)
        for label, key, r in [
            ("Full", "peek", "peek"),
            ("Original", "old", "both"),
            ("Trade", "peek", "both"),
            ("Risk", "old", "peek"),
            ("Dry", "dry", "dry"),
            ("Wrong", "wrong", "wrong"),
            ("Swap", "peek", "peek"),
        ]:
            p = chosen[key][sw] if label == "Swap" else chosen[key]
            danger = pool(p * risks[r])
            mass = pool(p)
            if label == "Swap":
                np.testing.assert_allclose(mass, pool(chosen[key]))
            winners[tag + label] = loss(quiet + mass * (traded - quiet) + danger * (lost - traded))
            paths[label] = np.c_[(danger - down) ** 2, (mass - danger - (pool(truth) - down)) ** 2]
    alternatives = ["Original", "Trade", "Risk", "Dry", "Wrong", "Swap"]
    compare(
        rows, meta, g, use, 16, "fusion_path", split, paths, [("Full", j) for j in alternatives], ["death", "surviving"]
    )
    compare(
        rows,
        meta,
        g,
        use,
        16,
        "fusion_price",
        split,
        winners,
        [(tag + "Full", tag + j) for tag in ["state", "match"] for j in alternatives + ["Direct", "Zero"]]
        + [("matchFull", "stateDirect"), ("matchDirect", "stateDirect")],
        ["winner"],
    )
    if extension is not None:
        extension(
            rows,
            split,
            meta,
            g,
            use,
            k,
            a,
            idx,
            now,
            actor,
            args,
            ctx,
            side,
            state,
            y,
            w,
            fold,
            pool,
            truth,
            down,
            chosen,
            risks,
            sw,
            winners,
        )
    print(audit[-1], flush=True)


if __name__ == "__main__":
    rows, audit = [], []
    run(partial(callback, cache={}, rows=rows, calls=[], extension=partial(joint, audit=audit)), motion=True)
    for key, items in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengefusion16_{key}.csv", index=False, float_format="%.10f")
