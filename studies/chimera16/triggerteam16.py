"""Forecast which pair gets the first opposing firearm kill in five seconds.

Preplant development clocks. The ranker conditions on a gun kill, splitting
same-tick labels as in volleyfirst16. At forecast time all valid unordered
pairs receive probabilities. We examine other rivals outside each proposed
pair, ready teammates and objective approach, holding the pair's own state,
velocity and lateral rays in each model. No proxy identifies perception.

The strict base is recovered from the frozen volleyfirst-strict forecast.
Strict refits exclude both teams, the map and event. Probe screens exclude
only maps. Full-ranking gains are reference minus model Brier. Calls score
the top pair at the first threshold crossing in a round by the indicated
source and compare both rankings at that clock. Their gain is the extra
pair credit per call. Late requires at least one second of lead. Bootstrap
intervals condition on the fitted models and exploratory feature choices.
"""

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from edgejoint16 import reduce
from edgepick16 import fit, pool, sides
from edgepick16 import read as board
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import softmax
from volleyfirst16 import folds
from volleygrid16 import read


def inputs():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    z, _ = board()
    g, _ = data()
    t = read()
    r = z["r"]
    for q in (g, t):
        np.testing.assert_array_equal(r, q["r"])
    valid, v = sides(z["valid"])
    np.testing.assert_array_equal(valid, v)
    p = pool(z)
    baseline = np.concatenate([p[k] for k in ("base", "velocity", "side")], 2)
    y = sum(sides(t["edge"]))
    hit = y.sum(1) > 0
    np.testing.assert_array_equal(hit, t["k"] >= 0)
    return d, h, n, z, g, t, r, valid, baseline, y, hit


def forecast(x, valid, y, hit, groups):
    prob = np.zeros_like(y)
    for tr, te in groups:
        train = tr & hit
        beta = fit(x[train], valid[train], y[train])
        assert not prob[te].any()
        prob[te] = softmax(np.where(valid[te], x[te] @ beta, -np.inf), axis=1)
    return prob


def context(h, z, g):
    r = z["r"]
    live = g["live"]
    pos = h[r, -1, :, :3]
    prev = h[r, -2, :, :3]
    vel = pos - prev
    vel /= np.linalg.norm(vel, axis=2, keepdims=True).clip(min=125)
    co = np.exp(-np.linalg.norm(pos[:, None] - pos[:, :, None], axis=3) / 700)
    st = z["state"]
    mv = z["forward"]
    fl = z["side"]
    near = st[:, :, 0]
    pressure = (0.15 + st[:, :, 2]) * (0.2 + near) * (0.2 + 0.8 * st[:, :, 16])
    open0 = st[:, :, 9] + 0.45 * mv[:, :, 0] + 0.25 * fl[:, :, :2].any(2)
    threat = pressure * (0.12 + open0) * z["valid"]
    pair = threat + threat[:, 5 * J + I % 5]
    focus = np.exp(-g["route"] / 1200) * live[:, None]

    def make(row, id):
        left, right = I[id], J[id]
        b = row[:, None]

        def stack(*v):
            return np.column_stack(v).astype("f")

        def single(i, j):
            source = i[:, None]
            target = j[:, None]
            ally = i[:, None] // 5 * 5 + (i[:, None] + np.arange(1, 5)) % 5
            other = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
            focal = i * 5 + j % 5
            out = source * 5 + other % 5
            inc = other * 5 + source % 5
            helpers = ally * 5 + target % 5
            available = live[b, ally]
            close = co[b, source, ally] * available
            same = st[b, helpers, 2] * st[b, helpers, 16]
            local = near[b, out]
            rival = pair[b, out]
            primary = pair[row, focal]

            def share(v, alt):
                return v / (v + alt.sum(1) + 0.05)

            def stats(link):
                theta = st[b, link, 2]
                duty = theta * st[b, link, 16]
                return stack(
                    theta.max(1), theta.sum(1), duty.sum(1), (theta * local).sum(1), (open0[b, link] * duty).sum(1)
                )

            attention = stack(stats(inc), stats(out))
            pressure = stack(
                local.max(1),
                local.sum(1),
                rival.max(1),
                rival.sum(1),
                share(primary, rival),
                share(st[row, focal, 2], st[b, out, 2]),
                (rival > primary[:, None]).sum(1) / 4,
                (local > near[row, focal, None]).sum(1) / 4,
            )
            helper = stack(
                close.max(1),
                close.sum(1),
                (close * same).sum(1),
                (close * threat[b, helpers]).max(1),
                threat[b, helpers].max(1),
                (close * z["cue"][b, helpers, 0]).sum(1),
            )

            def advance(owner):
                movement = vel[b, owner]
                delta = pos[b, target] - pos[b, ally]
                dr = delta / np.linalg.norm(delta, axis=2, keepdims=True).clip(min=1)
                toward = (movement * dr).sum(2) * available
                return stack(
                    (close * toward).sum(1),
                    (same * toward).sum(1),
                    (near[b, helpers] * toward).sum(1),
                    (close * toward).max(1),
                )

            strength = stack(g["health"][row, i], g["gear"][row, i], st[row, focal, 24], live[b, ally].sum(1) / 4)
            return dict(
                attention=attention,
                rivals=pressure,
                helper=helper,
                strength=strength,
                motion=advance(ally),
                donor=advance(g["peer"][b, ally]),
            )

        p = single(left, right)
        q = single(right, left)
        terms = {name: v + q[name] for name, v in p.items()}

        def objective(k):
            a, w = focus[row, k, left], focus[row, k, right]
            t, c = g["step"][row, k, -1, left], g["step"][row, k, -1, right]
            return stack(
                a,
                w,
                a * w,
                np.abs(a - w),
                t,
                c,
                g["align"][row, k, left, 0],
                g["align"][row, k, right, 0],
                g["carrier"][row, left],
            )

        terms["site"] = objective(0)
        terms["opposite"] = objective(1)

        # Route distances to both sites serve as landmarks. Even when two
        # players are close in XY, separated corridors can imply different
        # travel times to each landmark. These are not pair path lengths.
        routes = g["route"]
        dr = np.abs(routes[row, :, left] - routes[row, :, right])
        euclid = np.linalg.norm(pos[row, left] - pos[row, right], axis=1)
        extra = (dr - euclid[:, None]).clip(min=0)
        height = np.abs(pos[row, left, 2] - pos[row, right, 2])
        e = np.exp(-dr / 500)
        terms["both"] = stack(terms["site"][:, :6], terms["opposite"][:, :6])
        terms["status"] = terms["strength"][:, :3]
        p0 = pair[row, id]
        terms["paironly"] = stack(p0, p0**2, np.sqrt(p0), 1 / (1 + p0 * 10), np.log(0.005 + p0))
        terms["triangle"] = stack(np.exp(-extra.max(1) / 500), np.exp(-height / 120), e.min(1))

        return terms

    return make


def calculate(h, z, g, valid):
    make = context(h, z, g)
    row, id = np.where(valid)
    values = {}
    for start in range(0, len(row), 30000):
        a = row[start : start + 30000]
        b = id[start : start + 30000]
        batch = make(a, b)
        for k, x in batch.items():
            if k not in values:
                values[k] = np.zeros((*valid.shape, x.shape[1]), "f")
            values[k][a, b] = x
    return values


def bank(g, r, valid, values):
    x = np.concatenate([values[k] for k in ["rivals", "status", "triangle", "both"]], axis=2)
    peer = g["peer"]
    ids = 5 * peer[:, I[:25]] + peer[:, J[:25]] % 5
    wrong = x[np.arange(len(x))[:, None], ids] * valid[:, :, None]
    np.testing.assert_allclose(x.sum(1), wrong.sum(1), atol=2e-5)
    assert x.dtype == np.float32 and np.isfinite(x).all()
    out = OUT / "triggerteam-local.npz"
    if out.exists():
        with np.load(out) as old:
            for k, v in (("r", r), ("x", x), ("wrong", wrong)):
                np.testing.assert_array_equal(old[k], v)
    else:
        np.savez(out, r=r, x=x, wrong=wrong)
    return x, wrong


def combine(old, pair):
    """Replace only the ranking, preserving hazard and every direction."""
    left, right = sides(old[:, :50])
    share = left / np.maximum(1.0e-30, left + right)
    mass = pair * (1 - old[:, 50, None])
    order = np.arange(25).reshape(5, 5).T.ravel()
    pred = np.c_[mass * share, (mass * (1 - share))[:, order], old[:, 50]]
    np.testing.assert_allclose(pred.sum(1), 1)
    return pred


def conditional(d, r, y, bank, scope, mask, study):
    meta = d.iloc[r[mask]]
    w = np.full(len(meta), 1 / len(meta))
    loss = {k: ((v[mask] - y[mask]) ** 2).sum(1) for k, v in bank.items()}
    keys = [(name, "base") for name in bank if name != "base"]
    if study == "strict":
        keys.extend([("team", "wrong"), ("team", "no_rivals")])
    if study == "probe":
        keys.extend([("motion", "donor"), ("team", "pair_control")])
    for name, ref in keys:
        if scope != "all" and name != "team":
            continue
        a, b = bank[name][mask], bank[ref][mask]
        truth = y[mask]
        row = np.arange(len(meta))
        correct = truth[row, a.argmax(1)]
        original = truth[row, b.argmax(1)]
        gain = loss[ref] - loss[name]
        yield dict(
            study=study,
            task="conditional",
            scope=scope,
            model=name,
            ref=ref,
            n=len(meta),
            base=loss[ref].mean(),
            brier=loss[name].mean(),
            gain=gain.mean(),
            correct=correct.sum(),
            prior=original.sum(),
            changed=(a.argmax(1) != b.argmax(1)).sum(),
            **compare(meta, gain, w),
        )


def joint(d, r, t, old, new):
    truth = np.c_[t["edge"], t["k"] < 0]
    for task in ["pair", "edge", "victim", "shooter", "side"]:
        target = reduce(truth, task)
        base = ((reduce(old, task) - target) ** 2).sum(1)
        current = ((reduce(new, task) - target) ** 2).sum(1)
        effect = base - current
        yield dict(
            study="strict",
            scope="all",
            task=task,
            model="team",
            ref="base",
            n=len(r),
            base=base.mean(),
            brier=current.mean(),
            gain=effect.mean(),
            **compare(d.iloc[r], effect, np.full(len(r), 1 / len(r))),
        )


def calls(d, r, t, y, old, new):
    meta = d.iloc[r]
    group = meta.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    seconds = meta.seconds.to_numpy()
    for source, x in dict(team=new, base=old).items():
        anypair = sum(sides(x[:, :50])).max(1)
        for threshold in (0.1, 0.2, 0.3):
            use = np.flatnonzero(anypair >= threshold)
            order = use[np.lexsort((seconds[use], group[use]))]
            idx = order[np.unique(group[order], return_index=True)[1]]

            def score(v, idx=idx):
                left, right = sides(v[idx, :50])
                pair = left + right
                slot = pair.argmax(1)
                row = np.arange(len(slot))
                a, b = sides(t["edge"][idx])
                named = np.where(left[row, slot] >= right[row, slot], a[row, slot], b[row, slot])
                return y[idx, slot], named, slot

            good, exact, pick = score(new)
            initial, direct, prev = score(old)
            effect = good - initial
            yield dict(
                study="strict",
                task="call",
                scope=source,
                model="team",
                ref="base",
                n=len(idx),
                cutoff=threshold,
                rounds=np.unique(group).size,
                correct=good.sum(),
                prior=initial.sum(),
                late=(good * (t["lead"][idx] >= 64)).sum(),
                direct=exact.sum(),
                prior_direct=direct.sum(),
                changed=(pick != prev).sum(),
                gain=effect.mean(),
                **compare(meta.iloc[idx], effect, np.full(len(idx), 1 / len(idx))),
            )


def main():
    d, h, n, z, g, t, r, valid, baseline, y, hit = inputs()
    values = calculate(h, z, g, valid)
    x, wrong = bank(g, r, valid, values)
    with np.load(OUT / "volleyfirst-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        old = f["full"]
    base = sum(sides(old[:, :50]))
    base /= base.sum(1, keepdims=True)
    np.testing.assert_allclose(combine(old, base), old, atol=1e-12)
    _, groups = folds(d, r, n, "strict")
    result = dict(base=base)
    for key, context in dict(team=x, wrong=wrong, no_rivals=x[:, :, 8:]).items():
        arr = np.concatenate([baseline, context], axis=2)
        result[key] = forecast(arr, valid, y, hit, groups)
        np.testing.assert_allclose(result[key].sum(1), 1)
        print(key, flush=True)
    rows = []
    masks = dict(
        all=hit,
        core=hit & (r < n),
        extra=hit & (r >= n),
        hidden=hit & ~z["state"][:, :, 9].any(1),
        visible=hit & z["state"][:, :, 9].any(1),
        early=hit & (t["lead"] <= 64),
        late=hit & (t["lead"] > 64),
        five=hit & g["live"].all(1),
        depleted=hit & ~g["live"].all(1),
    )
    for scope, m in masks.items():
        rows.extend(conditional(d, r, y, result, scope, m, "strict"))
    new = combine(old, result["team"])
    rows.extend(joint(d, r, t, old, new))
    rows.extend(calls(d, r, t, y, old, new))
    # Exploratory map-only screen. Teammates and tournaments may overlap.
    maps = d["map"].to_numpy()[r]
    probe = [(maps != m, maps == m) for m in np.unique(maps)]
    subset = dict(
        base=baseline[:, :, :0], team=x, pair_control=np.concatenate([x[:, :, 8:], values["paironly"]], axis=2)
    )
    for name in ["attention", "rivals", "helper", "motion", "donor", "status", "triangle", "both"]:
        subset[name] = values[name]
    bank0 = {}
    for key, v in subset.items():
        bank0[key] = forecast(np.concatenate([baseline, v], axis=2), valid, y, hit, probe)
        print("probe", key, flush=True)
    rows.extend(conditional(d, r, y, bank0, "all", hit, "probe"))
    table = pd.DataFrame(rows)
    table.round(9).to_csv(OUT / "triggerteam.csv", index=False)
    print(
        table.query("scope=='all'")[
            ["study", "task", "model", "ref", "brier", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
