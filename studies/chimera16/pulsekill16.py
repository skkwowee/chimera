"""How much does delay to the first mutual engagement change its resolution?

Use apexclock's held directed match mass. First firearm damage by tick 63
is imminent, ticks 64 through 192 are later. Each member's status at
tick 320, measured from the original pause, is alive, killed by their
counterpart, or dead elsewhere. Round end censors all outcomes. Match
ties use the prismmatch convention. A direction tie gives T priority.
No future timestamp enters held predictions.

The first damager is the reference player when fitting the nine classes.
At prediction enumerate both damagers and both timing bins for every
live pair. Give the late bin its own intercept and shrink differences
in slopes by using an interaction scale of one third. Flip exchanges
the bin masses within each direction, keeping damager identity fixed.
Wrong uses the same fit with a different allied support target. Shared
uses the frozen latticekill model with pooled new direction masses.

Local forecast convention: [clock, T*5+CT, 3*T_status+CT_status].
The four main tensors are normalized conditional on a match. Always
multiply by the matching probability to score unconditional outcomes.
For impossible pairs timing and direction are arbitrary normalized
placeholders. All such pairs have zero matching probability.

The auxiliary intercept model shares all slopes between bins. It and
the exposure diagnostic were added after seeing early and late results.
The timing diagnostic compares a fixed cutoff with equal follow-up
after contact, and an equal-duration subset after the matched kill.
Round end still censors events. These conditioning checks use outcomes,
are not additional forecasts and do not establish causal effects.
"""

import argparse
import filecmp
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from latticekill16 import BACK, SWAP, cache, fit, incidence, parts, predictors, targets
from scipy.special import softmax
from strandfit16 import SPLITS
from volleyfirst16 import folds


def path(split):
    return OUT / f"pulsekill-{split}-local.npz"


def bins(split):
    return OUT / f"pulsekill-{split}-bins-local.npz"


def allocation(split, r):
    with np.load(OUT / f"apexclock-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        mass = f["fused"]
        raw = f["who"]
    links = np.stack([raw[:, :, :25], raw[:, :, BACK]], axis=2)
    np.testing.assert_allclose(links.sum(2), mass, atol=1.0e-12)
    both = links.sum(1)
    total = mass.sum(1)

    def shares(x):
        return np.divide(x, x.sum(-2, keepdims=True), out=np.full_like(x, 0.5), where=x.sum(-2, keepdims=True) > 0)

    by_bin = shares(links)
    damager = shares(both)
    dt = shares(mass)
    weights = np.divide(
        links, total[:, None, None, :], out=np.full_like(links, 0.25), where=total[:, None, None, :] > 0
    )
    np.testing.assert_allclose(weights.sum(1), damager, atol=1.0e-10)
    np.testing.assert_allclose(weights.sum(2), dt, atol=1.0e-10)
    return mass, weights, damager, by_bin


def probs(train, label, x, late, scale=1 / 3):
    # Indicator coded symmetrically. The two age branches differ via
    # one intercept and regularized slope deviations.
    t = 2 * late[:, None].astype(float) - 1
    a = train.astype(float)
    design = np.c_[a, t, t * scale * a]
    beta, bias = fit(design, label, np.ones(len(a)))
    k = x.shape[-1]
    avg = x @ beta[:k] + bias
    delta = x @ (beta[k + 1 :] * scale) + beta[k]

    def oriented(logits):
        h = softmax(logits, axis=2)
        return np.stack([h[:, :25], h[:, BACK][:, :, SWAP]], 1)

    return np.stack([oriented(avg - delta), oriented(avg + delta)], 1)


def check_or_save(dest, verify, **fields):
    # The main tensors also feed another study. Compare a complete
    # temporary archive and leave matching files in place.
    with NamedTemporaryFile(dir=OUT, prefix="pulsekill-", suffix="-local.npz", delete=False) as tmp:
        from pathlib import Path

        target = Path(tmp.name)
    try:
        np.savez(target, **fields)
        if dest.exists() and filecmp.cmp(dest, target, shallow=False):
            return
        if verify:
            raise ValueError(f"Changed prediction archive {dest}")
        target.replace(dest)
    finally:
        target.unlink(missing_ok=True)


def build(split, verify=False):
    d = development()[0]
    t = targets()
    r = t["r"]
    valid, x, wrong = predictors(r)
    use, groups = folds(d, r, len(load_forecasts()[0]), split)
    f = r[use]
    mass, weights, damager, by_bin = allocation(split, f)
    np.testing.assert_array_equal(valid[use, :25], mass.sum(1) > 0)
    i, j = np.where(t["y"])
    assert valid[i, j].all()
    turn = t["order"][i, j]
    actor = np.where(turn, j, BACK[j])
    pair = t["end"][i, j]
    y = np.where(turn, pair, SWAP[pair])
    late = t["lead"][i, j] >= 64
    sample = x[i, actor]
    ctrl = np.concatenate([sample[:, :-12], wrong[i, actor]], axis=1)
    with np.load(cache(split)) as h:
        np.testing.assert_array_equal(f, h["r"])
        prior = h["ordered"].astype(float)
    prior /= prior.sum(3, keepdims=True)
    shared = (damager[:, :, :, None] * prior).sum(1)
    out = dict(shared=shared, timed=np.zeros_like(shared), flip=np.zeros_like(shared), wrong=np.zeros_like(shared))
    timed = {
        k: np.empty((len(f), 2, 25, 9), dtype="f") for k in ["timed", "shared", "flip", "wrong", "flat", "decoupled"]
    }
    reduced = np.zeros_like(timed["timed"])
    seen = np.zeros(len(r), bool)
    index = np.cumsum(use) - 1
    for it, (a, b) in enumerate(groups):
        assert not seen[b].any() and not (a & b).any()
        seen[b] = True
        sel = index[b]
        tr = a[i]
        v = x[b]
        p = probs(sample[tr], y[tr], v, late[tr])
        # p: held clock, timing, first damager side, unordered pair, status.
        w = weights[sel, ..., None]
        by = by_bin[sel, ..., None]
        marginal = damager[sel, None, ..., None]
        base = prior[sel, None]
        out["timed"][sel] = (w * p).sum((1, 2))
        out["flip"][sel] = (w * p[:, ::-1]).sum((1, 2))
        timed["timed"][sel] = (by * p).sum(2)
        timed["flip"][sel] = (by * p[:, ::-1]).sum(2)
        timed["shared"][sel] = (by * base).sum(2)
        timed["flat"][sel] = (by * p.mean(1, keepdims=True)).sum(2)
        timed["decoupled"][sel] = (marginal * p).sum(2)
        reduced[sel] = (by * probs(sample[tr], y[tr], v, late[tr], scale=0)).sum(2)
        v[:, :, -12:] = wrong[b]
        alt = probs(ctrl[tr], y[tr], v, late[tr])
        timed["wrong"][sel] = (by * alt).sum(2)
        out["wrong"][sel] = (w * alt).sum((1, 2))
        if it % 20 == 0:
            print(split, it, flush=True)
    np.testing.assert_array_equal(seen, use)
    for k, val in out.items():
        assert np.isfinite(val).all() and val.min() >= 0
        np.testing.assert_allclose(val.sum(2), 1, atol=1.0e-10)
        np.testing.assert_allclose((timed[k] * mass[:, :, :, None]).sum(1), val * mass.sum(1)[:, :, None], atol=1.0e-7)
    check_or_save(path(split), verify, r=f, **out)
    check_or_save(bins(split), verify, r=f, **timed)
    check_or_save(OUT / f"pulsekill-{split}-reduced-local.npz", verify, r=f, intercept=reduced)


def metrics(y, pair, q, cell):
    # Prospective outcomes. In the timed slices, every other outcome
    # (including a match in the other bin) goes into the residual class.
    p = pair[:, :, None] * q
    correct = np.take_along_axis(p, cell[:, :, None], axis=2)[:, :, 0]
    acc = np.where(y, correct, 1 - pair)
    total = (p * p).sum(2) + (1 - pair) ** 2 - 2 * acc + 1
    kill = parts(p)
    x = incidence(y, cell)

    def binary(cells):
        return ((p[:, :, cells].sum(2) - y * np.isin(cell, cells)) ** 2).sum(1)

    def directed(cells):
        label = y[:, :, None] * (cell[:, :, None] == np.array(cells))
        return ((p[:, :, cells] - label) ** 2).sum((1, 2))

    return dict(
        terminal=total.sum(1),
        killer=((kill - x) ** 2).sum((1, 2)),
        cross=directed([7, 5]),
        clean=directed([1, 3]),
        external=binary([2, 5, 6, 7, 8]),
        both=binary([4, 5, 7, 8]),
        pair=((pair - y) ** 2).sum(1),
        # One contribution for each time-resolved outcome,
        # without the no-match class shared between time bins.
        named=(total - (pair - y) ** 2).sum(1),
    )


def descriptive(y, cell, q):
    # Matched-only scoring conditions on a realized partner. Credited
    # scoring additionally conditions on this partner dying to the actor.
    i, k = np.where(y)
    v = q[i, k]
    outcome = cell[i, k]
    label = np.eye(9)[outcome]
    actor, side = np.where(parts(label[:, None, :])[:, 0] > 0)
    predicted = parts(v[:, None, :])[:, 0]
    outside = v[actor, np.where(side == 0, 7, 5)] / predicted[actor, side]
    realized = outcome[actor] == np.where(side == 0, 7, 5)
    result = dict(
        terminal=((v - label) ** 2).sum(1),
        killer=((predicted - parts(label[:, None, :])[:, 0]) ** 2).sum(1),
        nll=-np.log(v[np.arange(len(i)), outcome].clip(min=1e-20)),
    )
    return i, result, i[actor], (outside - realized) ** 2, realized, outside


def summarize(split, kind, scope, f, loss, want="timed", select=None):
    rows = []
    # Same 10,000 series/event draws as commitstrict16.compare,
    # reused across pairs of forecasts on the very same clock set.
    if select is None:
        select = np.ones(len(f), bool)
    v = f.iloc[select]
    n = len(v)
    labels = [(key, k) for key, a in loss.items() if key != want for k in a if k in loss[want]]
    old = np.stack([loss[key][k][select] for key, k in labels], axis=1)
    new = np.stack([loss[want][k][select] for _, k in labels], axis=1)
    delta = old - new
    cols = {}
    for group in ("series", "event", "map"):
        code = pd.factorize(v[group])[0]
        m = code.max() + 1
        mass = np.bincount(code)
        value = np.stack([np.bincount(code, vec) for vec in delta.T], axis=1)
        cols[group + "_n"] = np.full(len(labels), m)
        cols[group + "_up"] = (value > 0).sum(0)
        cols[group + "_omit_min"] = ((value.sum(0) - value) / (n - mass[:, None])).min(0)
        if group != "map":
            draw = np.random.default_rng(16).multinomial(m, np.full(m, 1 / m), size=10000)
            sampled = (draw @ value) / (draw @ mass)[:, None]
            cols[group + "_low"], cols[group + "_high"] = np.quantile(sampled, [0.025, 0.975], axis=0)
    if scope == "all" and kind == "prospective":
        check = compare(v, delta[:, 0], np.full(n, 1 / n))
        for k, val in check.items():
            np.testing.assert_allclose(val, cols[k][0], atol=1.0e-12)
    for j, (ref, task) in enumerate(labels):
        rows.append(
            dict(
                split=split,
                kind=kind,
                scope=scope,
                n=n,
                ref=ref,
                model=want,
                task=task,
                base=old[:, j].mean(),
                score=new[:, j].mean(),
                gain=delta[:, j].mean(),
                **{k: x[j] for k, x in cols.items()},
            )
        )
    return rows


def alert_table(split, scope, frame, t, y, bank):
    # Each clock can nominate at most one shooter-target link. Calls
    # can fail on assignment, wrong time, or lack of the named kill.
    rows = []
    n = len(y)
    idx = np.arange(n)
    cuts = [0.1, 0.15, 0.2] if scope == "late" else [0.2, 0.3, 0.5]
    source = bank["timed"].max((1, 2))
    misses = {}
    contact = t["y"]
    label = incidence(y, t["end"])
    for name, risk in bank.items():
        key = risk.reshape(n, 50).argmax(1)
        opponent = key // 2
        side = key % 2
        p = risk[idx, opponent, side]
        correct = label[idx, opponent, side].astype(bool)
        misses[name] = dict(miss=(~correct).astype(float))
        pair = contact[idx, opponent]
        match = y[idx, opponent]
        delay = t["lead"][idx, opponent]
        killer = opponent // 5
        target = opponent % 5 + 5
        killer = np.where(side == 0, killer, target)
        target = np.where(side == 0, target, opponent // 5)
        tick = t["dead"][idx, target]
        outside = t["dead"][idx, killer] <= 320
        assert np.all((tick[correct] <= 320) & (delay[correct] <= tick[correct]))
        for rule, c in [("own", q) for q in cuts] + [("same", cuts[0 if scope == "late" else 1])]:
            m = (source if rule == "same" else p) >= c
            if not m.any():
                continue
            hit = m & correct
            a, b, d = (m & ~pair).sum(), (m & pair & ~match).sum(), (m & match & ~correct).sum()
            assert a + b + d + hit.sum() == m.sum()
            rows.append(
                dict(
                    split=split,
                    kind="alert",
                    scope=scope,
                    task="killer",
                    model=name,
                    ref=rule,
                    n=m.sum(),
                    threshold=c,
                    correct=hit.sum(),
                    rate=hit.sum() / m.sum(),
                    confidence=p[m].mean(),
                    coverage=m.mean(),
                    no_pair=a,
                    wrong_bin=b,
                    uncredited=d,
                    also_dead=(hit & outside).sum(),
                    lead_hits=(hit & (delay >= 64)).sum(),
                    lead_kills=(hit & (tick >= 64)).sum(),
                    contact_time=np.median(delay[hit]) / 64 if hit.any() else np.nan,
                    kill_time=np.median(tick[hit]) / 64 if hit.any() else np.nan,
                    rounds=frame.loc[m, ["series", "demo", "round"]].drop_duplicates().shape[0],
                )
            )
    # Compare miss rates at identical clocks selected solely by timed.
    # This adds paired uncertainty to the descriptive call audit.
    for c in cuts if scope == "late" else [0.3]:
        stats = summarize(split, "alert_miss", scope, frame, misses, select=source >= c)
        rows.extend(dict(threshold=c, **item) for item in stats)
    return rows


def exposure(split, frame, t):
    # Denominator is credited partner kills. Both directions can be
    # credited to the same pair, counted once per named killer.
    from firstrike16 import I, J

    i, k, side = np.where(incidence(t["y"], t["end"]))
    actor = np.where(side == 0, I[k], J[k])
    target = np.where(side == 0, J[k], I[k])
    hit = t["lead"][i, k]
    kill = t["dead"][i, target]
    dies = t["dead"][i, actor]
    elsewhere = (t["who"][i, actor] != target) & (dies <= 320)
    assert ((kill >= hit) & (kill <= 320)).all()
    assert (dies[elsewhere] >= kill[elsewhere]).all()
    clocks = dict(
        cutoff=(kill <= 320, dies <= 320),
        two_after_contact=(kill <= hit + 128, dies <= hit + 128),
        one_after_contact=(kill <= hit + 64, dies <= hit + 64),
        two_after_kill=(kill <= 192, dies <= kill + 128),
        one_after_kill=(kill <= 256, dies <= kill + 64),
    )
    rows = []
    early = hit < 64
    code = pd.factorize(frame.series.iloc[i])[0]
    size = code.max() + 1
    draw = np.random.default_rng(16).multinomial(size, np.full(size, 1 / size), size=10000)
    for scope, (eligible, tick) in clocks.items():
        a = early & eligible
        b = ~early & eligible
        dead = elsewhere & tick

        def mean(selection, dead=dead):
            n = np.bincount(code, weights=selection)
            z = np.bincount(code, weights=selection & dead)
            return (draw @ z) / (draw @ n)

        diff = mean(a) - mean(b)
        low, high = np.quantile(diff, [0.025, 0.975])
        rows.append(
            dict(
                split=split,
                kind="exposure",
                scope=scope,
                task="cross",
                ref="early",
                model="late",
                n=eligible.sum(),
                early_count=a.sum(),
                early_outside=dead[a].sum(),
                late_count=b.sum(),
                late_outside=dead[b].sum(),
                early_rate=dead[a].mean(),
                late_rate=dead[b].mean(),
                early_minus_late=dead[a].mean() - dead[b].mean(),
                series_low=low,
                series_high=high,
            )
        )
    return rows


def score_split(split, d, t):
    with np.load(path(split)) as f:
        r = f["r"]
        base = {k: f[k] for k in ("timed", "shared", "flip", "wrong")}
    ix = np.searchsorted(t["r"], r)
    t = {k: v[ix] for k, v in t.items()}
    np.testing.assert_array_equal(t["r"], r)
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(OUT / f"pulsekill-{split}-reduced-local.npz") as u:
        np.testing.assert_array_equal(u["r"], r)
        restricted = u["intercept"].astype(float)
    mass, weight, who, by_bin = allocation(split, r)
    with np.load(OUT / f"apexclock-{split}-local.npz") as f:
        constant = f["constant"]
    with np.load(OUT / f"latticebalance-{split}-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        old = f["who"]
        np.testing.assert_allclose(f["prob"], constant.sum(1), atol=1.0e-5)
    with np.load(cache(split)) as f:
        prior = f["ordered"].astype(float)
        original = old[:, :, None] * prior[:, 0] + (1 - old[:, :, None]) * prior[:, 1]
        independent = f["direct"].astype(float)
    original /= original.sum(2, keepdims=True)
    independent /= independent.sum(2, keepdims=True)
    rows = exposure(split, frame, t)
    resolved = {}
    residual = {}
    for name, b in [("all", None), ("early", 0), ("late", 1)]:
        y = t["y"] & (True if b is None else (t["lead"] >= 64) == b)
        pair = mass.sum(1) if b is None else mass[:, b]
        old_pair = constant.sum(1) if b is None else constant[:, b]
        forecasts = {}
        conditional = {}
        credited = {}
        calls = {}
        with np.load(bins(split)) as f:
            np.testing.assert_array_equal(f["r"], r)

            def providers(f=f, b=b, pair=pair, old_pair=old_pair):
                for k in ("timed", "shared", "flip", "wrong", "flat", "decoupled"):
                    if b is None and k in base:
                        q = base[k]
                    else:
                        v = f[k].astype(float)
                        q = (weight.sum(2)[:, :, :, None] * v).sum(1) if b is None else v[:, b]
                        q /= q.sum(2, keepdims=True)
                    yield k, pair, q
                q = (weight.sum(2)[:, :, :, None] * restricted).sum(1) if b is None else restricted[:, b].copy()
                yield "intercept", pair, q / q.sum(2, keepdims=True)
                yield "direct", pair, independent
                yield "old_direction", pair, original
                yield "prior", old_pair, original

            for k, p, q in providers():
                forecasts[k] = metrics(y, p, q, t["end"])
                link, shape, ix2, loss, obs, risk = descriptive(y, t["end"], q)
                if k != "prior":
                    conditional[k] = shape
                    credited[k] = dict(cross=loss)
                if k in ("timed", "shared", "flip", "wrong", "prior", "direct"):
                    calls[k] = p[:, :, None] * parts(q)
                if k == "timed":
                    i, j = np.where(y)
                    ordered = t["order"][i, j]
                    cell = t["end"][i, j]
                    shooter = np.where(ordered, cell % 3 == 1, cell // 3 == 1)
                    rows.append(
                        dict(
                            split=split,
                            scope=name,
                            model="timed",
                            kind="resolution",
                            task="observed",
                            n=len(j),
                            credited=len(loss),
                            first_damager=shooter.sum(),
                            both_alive=(cell == 0).sum(),
                            both_dead=((cell // 3 > 0) & (cell % 3 > 0)).sum(),
                            also_dead=obs.sum(),
                            rate=obs.mean(),
                            confidence=risk.mean(),
                            contact_time=np.median(t["lead"][i, j]) / 64,
                        )
                    )
                if b is None:
                    residual[k] = forecasts[k]["pair"]
                else:
                    if k not in resolved:
                        resolved[k] = {
                            field: np.zeros(len(r)) for field in forecasts[k] if field not in ("terminal", "pair")
                        }
                    for field in resolved[k]:
                        resolved[k][field] += forecasts[k][field]
        rows += alert_table(split, name, frame, t, y, calls)
        rows += summarize(split, "prospective", name, frame, forecasts)
        rows += summarize(split, "matched", name, frame.iloc[link], conditional)
        rows += summarize(split, "credited", name, frame.iloc[ix2], credited)
        if b is None:
            rows += summarize(split, "prospective", "untied", frame, forecasts, select=~t["tie"])
    for k, v in resolved.items():
        v["terminal"] = v["named"] + residual[k]
    rows += summarize(split, "prospective", "joint_time", frame, resolved)
    return rows


def score():
    d = development()[0]
    t = targets()
    results = []
    for s in SPLITS:
        results += score_split(s, d, t)
        print(s, len(results), flush=True)
    df = pd.DataFrame(results)
    columns = [
        "split",
        "kind",
        "scope",
        "task",
        "ref",
        "model",
        "n",
        "base",
        "score",
        "gain",
        "series_low",
        "series_high",
    ]
    df = df[columns + [key for key in df if key not in columns]]
    df.to_csv(OUT / "pulsekill.csv", index=False, float_format="%.11f")
    print(
        df.query("split=='strict' and kind=='prospective' and scope=='all' and task=='killer'")[columns]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=SPLITS)
    p.add_argument("--score", action="store_true")
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    if args.split:
        build(args.split, args.verify)
    else:
        if not args.score:
            for s in SPLITS:
                build(s, args.verify)
        score()
