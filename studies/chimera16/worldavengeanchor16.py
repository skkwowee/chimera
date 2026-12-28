"""Separate whether a trade happens from which player makes it. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from worldavengeapproach16 import OUT, compare, experiment, fit, run


def anchors(
    rows,
    split,
    meta,
    g,
    use,
    k,
    sw,
    a,
    one,
    origin,
    before,
    after,
    base,
    offset,
    w,
    fold,
    idx,
    h,
    pool,
    truth,
    lead,
    hit,
    delay,
    risk,
    quiet,
    traded,
    lost,
    loss,
    prices,
    *,
    calls,
):
    multi = pool(np.ones(len(k))) > 1
    np.testing.assert_array_equal(a != a[sw], multi[k])
    assert (one[k, a[sw], 5] > 0).all() and (a // 5 == a[sw] // 5).all()
    gap = one[k, a[sw], :2] - origin

    def length(z):
        return np.linalg.norm(z, axis=1)

    dist = length(gap)
    other = np.c_[length(gap + before) - dist, dist - length(gap - after)] / 60
    common = np.c_[base, multi[k] * np.exp(-dist / 650)]
    # All arms use identical features on singleton training rows.
    extra = offset * multi[k, None]
    designs = {
        "base": base,
        "full": np.c_[base, offset],
        "pre": np.c_[base, offset[:, 0]],
        "post": np.c_[base, offset[:, 1]],
        "swap": np.c_[base, offset[sw]],
        "common": common,
        "victim": np.c_[common, extra],
        "peer": np.c_[common, other * multi[k, None]],
    }
    tests = [("full", j) for j in ["base", "pre", "post", "swap"]] + [
        ("pre", "base"),
        ("post", "base"),
        ("post", "pre"),
        ("victim", "peer"),
        ("victim", "common"),
        ("peer", "common"),
    ]
    for scope, event, dt in [("trade", truth, lead), ("damage", a == hit[k], delay)]:
        actual = pool(event)
        mark = use & multi & (actual > 0)
        preds = {}
        for name, z in designs.items():
            coeff = fit(z, event, h, w[:, idx], True, pen=30)
            rate = np.exp((z * coeff[fold[k]]).sum(1))
            den = pool(rate)
            preds[name] = (den / (1 + den), rate / den[k])
        preds["mass"] = (preds["full"][0], preds["base"][1])
        preds["identity"] = (preds["base"][0], preds["full"][1])
        checks = tests + [(j, b) for j in ["mass", "identity"] for b in ["base", "full"]]
        scores = {}
        conditional = {}
        winners = {}
        for name, (mass, q) in preds.items():
            np.testing.assert_allclose(pool(q)[idx], 1)
            p = mass[k] * q
            err = (mass - actual) ** 2
            ln_mark = -pool(event * np.log(q))
            ln_event = -np.log(np.where(actual, mass, 1 - mass))
            joint = -pool(event * np.log(p)) - (1 - actual) * np.log1p(-mass)
            np.testing.assert_allclose(joint, ln_mark + ln_event, atol=1e-10)
            scores[name] = np.c_[err, pool((p - event) ** 2) + err, ln_event, ln_mark, joint]
            conditional[name] = np.c_[pool((q - event) ** 2), ln_mark]
            if scope == "trade":
                winners[name] = loss(quiet + mass * (traded - quiet) + pool(p * risk) * (lost - traded))
            peak = np.zeros(len(g))
            np.maximum.at(peak, k, p)
            chosen = np.full(len(g), len(k))
            np.minimum.at(chosen, k[p == peak[k]], np.flatnonzero(p == peak[k]))
            correct = np.r_[event, False][chosen]
            for threshold in [0.2, 0.4, 0.6]:
                take = use & (peak >= threshold)
                ok = take & correct
                calls.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        multi=(use & multi).sum(),
                        events=actual[use].sum(),
                        choices=mark.sum(),
                        top=(mark & correct).sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        half=(ok & (dt >= 0.75)).sum(),
                        second=(ok & (dt >= 1.25)).sum(),
                    )
                )
        for label, mask in [("all", use), ("multi", use & multi)]:
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "anchor_" + scope + "_" + label,
                split,
                scores,
                checks,
                ["event", "player", "eventLog", "markLog", "jointLog"],
            )
        compare(
            rows, meta, g, mark, 16, "anchor_" + scope + "_conditional", split, conditional, checks, ["identity", "log"]
        )
        if scope == "trade":
            np.testing.assert_allclose(winners["full"], prices["support"])
            np.testing.assert_allclose(winners["base"], prices["both"])
            compare(rows, meta, g, use, 16, "anchor_price", split, winners, checks, ["winner"])
        print(calls[-1], flush=True)


if __name__ == "__main__":
    rows, calls = [], []
    run(partial(experiment, cache={}, rows=rows, calls=[], extension=partial(anchors, calls=calls)), motion=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldavengeanchor16_{key}.csv", index=False, float_format="%.10f")
