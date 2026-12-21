"""First enemy firearm damage at ticks +1..192 after a postplant update.

Timing labels use fusecover16.events, relative to the same plant tick.
Short completed rounds remain in the denominator. The outcome is the
damaging side, or none for no hit or opposing sides tied at first hit.
One side can damage multiple rivals simultaneously. Such an outcome has
a side but no unique edge. Forecasts never condition on the future event.

This is replay geometry. A static ray, flash flag, smoke intersection or
nearby step/discharge is not ground truth about sight, sound or intent.
Development folds only. Each landmark counts once and intervals resample
series while holding predictions fixed. The quiet audit requires unchanged HP
and no firearm discharge in the preceding 64 ticks (including the anchor).
Edge scores compare all 50 directed alternatives and no hit. They omit
multi-pair same-side first hits. First calls at fixed probabilities of
.10/.25/.40 count ambiguous matches as failures. Half and second columns
count correct calls with at least 32 or 64 ticks of warning.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuserisk16 import sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def labels(z):
    r, tick, age, live = (z[k] for k in ("r", "tick", "age", "live"))
    with np.load(OUT / "fusekit-local.npz") as plant:
        index = np.searchsorted(plant["r"], r)
        np.testing.assert_array_equal(plant["r"][index], r)
        np.testing.assert_array_equal(plant["tick"][index] + age * 64, tick)
        hp = plant["x"][index, -1, :, 5]
    same_live = (live == (hp > 0)).all(1)
    same_hp = (z["x"][:, -1, :, 5] == hp).all(1)
    assert not (same_hp & ~same_live).any()
    assert not (live & (hp <= 0)).any()
    with np.load(OUT / "fusecover-events-local.npz") as log:
        assert len(log["done"]) == 83
        rows, ticks, a, b, firearm, death = log["events"].T
    keep = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (firearm == 1) & (death == 0)
    data = np.unique(np.c_[rows, ticks, a, b][keep], axis=0)
    cls = np.zeros(len(r), int)
    delay = np.full(len(r), 193, int)
    i = np.full(len(r), -1, int)
    j = i.copy()
    ambiguous = np.zeros(len(r), bool)
    for key, ix in pd.Series(r).groupby(r).indices.items():
        when, left, right = data[data[:, 0] == key, 1:].T
        for k in ix:
            lag = when - age[k] * 64
            first = lag[lag > 0].min(initial=193)
            if first > 192:
                continue
            delay[k] = first
            choose = lag == first
            side = np.unique(left[choose] // 5)
            if len(side) == 1:
                cls[k] = 1 + side[0]
            if choose.sum() == 1:
                i[k], j[k] = left[choose][0], right[choose][0]
            else:
                ambiguous[k] = True
            assert live[k, left[choose]].all() and live[k, right[choose]].all()
    use = i >= 0
    with np.load(OUT / "fusepulse-labels-local.npz") as f:
        np.testing.assert_array_equal((r, tick), (f["r"], f["tick"]))
        assert f["future"][use, j[use], 1].all()
    assert (cls[use] == 1 + i[use] // 5).all()
    return dict(
        r=r, tick=tick, cls=cls, i=i, j=j, delay=delay, ambiguous=ambiguous, same_live=same_live, same_hp=same_hp
    )


def features(z):
    x, live, age, cues = (z[k] for k in ("x", "live", "age", "cues"))
    now = x[:, -1]
    ix = np.arange(len(x))[:, None]
    peer = rotate(live)
    tm = np.arange(10) // 5
    opposing = tm[:, None] != tm
    valid = live[:, :, None] & live[:, None, :] & opposing
    pos = now[..., :3]
    delta = pos[:, None] - pos[:, :, None]
    distance = np.linalg.norm(delta, axis=3)
    weight = np.exp(-distance / 750) * valid
    clear = z["wall"] & ~z["smoke"]
    ready = (now[..., 8] > 0) & (now[..., 9] == 0) & (now[..., 12] == 0)
    flash = now[..., 14] > 0
    hp = now[..., 5] / 100
    near = np.exp(-z["route"][:, -1] / 900)
    move = pos - x[:, 2, :, :3]
    speed = np.linalg.norm(move, axis=2).clip(max=135)
    closing = (move[:, :, None] * delta).sum(3) / distance.clip(min=1)
    push = closing.clip(0, 125) / 125 * weight

    def total(v):
        return (v * live).reshape(-1, 2, 5).sum(2)

    def peak(v):
        return (v * live).reshape(-1, 2, 5).max(2)

    def best(v):
        return peak((v * valid).max(2))

    count = total(live)
    base = np.column_stack(
        [
            age,
            age >= 20,
            count,
            total(hp),
            total(now[..., 6]),
            total(now[..., 7]),
            total(ready),
            total(flash),
            total(now[..., 12])[:, 1],
            total(now[..., 15])[:, 1],
            total(near),
            peak(near),
            total(speed),
            peak(speed),
            total(weight.max(2)),
            best(weight)[:, 0],
            best(weight * ready[:, :, None]),
            best(push),
            total((z["route"][:, 2] - z["route"][:, -1]).clip(-150, 150)),
        ]
    )
    assign = z["angle"]

    def view(angles, line):
        sharp = np.exp(-angles / 13) * valid
        viewable = sharp * line
        alert = viewable * ready[:, :, None] * ~flash[:, :, None]
        rival = viewable.transpose(0, 2, 1)
        return np.column_stack(
            [
                best(sharp),
                best(sharp * weight),
                best(viewable),
                best(alert),
                best(viewable * (1 - rival)),
                total((line & valid).any(2)),
            ]
        )

    def sounds(c):
        return np.stack(
            [
                c[:, -1, :, 0],
                c[:, -1, :, 1],
                c[:, -1, :, 2],
                c[:, -1, :, 3],
                c[:, -1, :, 4],
                c[:, -4:-1, :, 0].sum(1),
                c[:, -4:-1, :, 1].sum(1),
            ],
            2,
        )

    def pair_cues(c, angles):
        gun, step, harm, other_gun, other_step = [np.log1p(c[:, :, k]) for k in range(5)]
        priority = np.exp(-angles / 15) * weight
        return np.column_stack(
            [
                peak(gun * weight.max(2)),
                best(gun[:, :, None] * priority),
                best(step[:, :, None] * priority),
                best(harm[:, :, None] * priority),
                best(other_gun[:, :, None] * priority),
                best(other_step[:, :, None] * priority),
                best(step[:, None, :] * priority),
                best(gun[:, None, :] * priority),
            ]
        )

    cue = sounds(cues)
    pooled = np.column_stack([total(np.log1p(v)) for v in cue.transpose(2, 0, 1)])
    together = np.c_[base, pooled]

    def directed(theta, channel):
        return np.c_[together, view(theta, clear), pair_cues(channel, theta)]

    swapped = now.copy()
    swapped[..., 3:5] = now[ix, peer, 3:5]
    previous = now.copy()
    previous[..., 3:5] = x[:, 2, :, 3:5]
    random_aim = degrees(swapped)
    prior_aim = degrees(previous)
    # Hold position and inventory fixed for time and ownership controls.
    # Circulate player cue summaries only within the same surviving side.
    designs = dict(
        base=base,
        aim=np.c_[base, view(assign, np.ones_like(clear))],
        wall=np.c_[base, view(assign, z["wall"])],
        sight=np.c_[base, view(assign, clear)],
        totals=together,
        pooled=np.c_[together, view(assign, clear)],
        full=directed(assign, cue),
        wrong=directed(assign, cue[ix, peer]),
        lag=directed(prior_aim, cue),
        rotate=directed(random_aim, cue),
    )
    # Separate gun and movement cues without giving one channel access
    # to the other. The loss channel is included in neither ablation.
    for key, columns in (("guns", [0, 3, 5]), ("steps", [1, 4, 6])):
        only = np.zeros_like(cue)
        only[..., columns] = cue[..., columns]
        summary = np.column_stack([total(np.log1p(only[..., k])) for k in columns])
        designs[key] = np.c_[designs["sight"], summary, pair_cues(only, assign)]
    return designs


def predict(d, n, r, y, forms, split):
    pred = {k: np.full((len(r), 3), np.nan) for k in forms}
    held = (r >= n) == (split == "extra")
    for a, b in sets(d, n, r, split):
        for k, v in forms.items():
            assert np.isnan(pred[k][b]).all()
            x = StandardScaler().fit(v[a]).transform(v).clip(-5, 5)
            model = LogisticRegression(C=0.03, max_iter=200).fit(x[a], y[a])
            pred[k][b] = model.predict_proba(x[b])
    for p in pred.values():
        np.testing.assert_allclose(p[held].sum(1), 1)
    return {k: v[held] for k, v in pred.items()}


def directed_pairs(d, z):
    """Scores on ordered live pairs. No later endpoints are supplied here.

    A straight quarter-second extrapolation is a geometric hypothesis.
    The current smoke centers, angles and crouch are frozen. Neither the
    proposed path nor the endpoint is guaranteed to be reachable.
    """
    from recoverfield16 import rays

    x, live, age, cues, r = (z[k] for k in ("x", "live", "age", "cues", "r"))
    n = len(r)
    now = x[:, -1]
    pos = now[..., :3]
    tm = np.arange(10) // 5
    row, i, j = np.where(live[:, :, None] & live[:, None, :] & (tm[:, None] != tm))
    delta = pos[row, j] - pos[row, i]
    gap = np.linalg.norm(delta, axis=1).clip(1)
    proximity = np.exp(-gap / 700)
    step = pos - x[:, 3, :, :3]
    step *= np.minimum(1, 65 / np.linalg.norm(step, axis=2, keepdims=True).clip(1))
    projected = np.tile(now, (2, 1, 1))
    projected[:n, :, :3] += step
    projected[n:, :, :3] -= step
    with np.load(OUT / "fusekit-local.npz") as plants:
        clock = plants["clock"][np.searchsorted(plants["r"], r)] + age
    boundary, smoke = rays(d.iloc[np.tile(r, 2)].reset_index(drop=True), projected, np.tile(clock, 2))
    lines = np.split(boundary & ~smoke, 2)
    angles = np.split(degrees(projected), 2)
    speed = np.linalg.norm(step, axis=2)
    ready = (now[..., 8] > 0) & (now[..., 9] == 0) & (now[..., 12] == 0)
    near = np.exp(-z["route"][:, -1] / 900)

    def status(w):
        return np.c_[
            now[row, w, 5] / 100,
            now[row, w, 7] / 5000,
            ready[row, w],
            now[row, w, 14] > 0,
            now[row, w, 12] > 0,
            speed[row, w],
            near[row, w],
        ]

    base = np.column_stack(
        [
            i >= 5,
            (i >= 5) * age[row],
            proximity,
            (step[row, i] * delta).sum(1) / gap,
            -(step[row, j] * delta).sum(1) / gap,
            status(i),
            status(j),
        ]
    )

    def geometry(angle, access):
        a = np.exp(-angle[row, i, j] / 12)
        b = np.exp(-angle[row, j, i] / 12)
        line = access[row, i, j]
        return np.c_[a, b, proximity * a, proximity * b, line, line * a, line * b, access[row, j, i]]

    current = z["wall"] & ~z["smoke"]
    view = geometry(z["angle"], current)
    alternative = now.copy()
    ref = np.arange(n)[:, None]
    alt = rotate(live)
    alternative[..., 3:5] = now[ref, alt, 3:5]
    swapped = geometry(degrees(alternative), current)

    def activity(s):
        a = np.log1p(s[:, -1, :, :3])
        b = np.log1p(s[:, :3, :, :2].sum(1))
        return np.c_[a[row, i], a[row, j], b[row, i], b[row, j]]

    recent = activity(cues)
    models = dict(
        pair_base=base,
        pair=np.c_[base, view],
        pair_rotate=np.c_[base, swapped],
        pair_cues=np.c_[base, view, recent],
        pair_wrong=np.c_[base, view, activity(np.take_along_axis(cues, alt[:, None, :, None], axis=2))],
        pair_forward=np.c_[base, view, geometry(angles[0], lines[0])],
        pair_reverse=np.c_[base, view, geometry(angles[1], lines[1])],
    )
    movement = {}
    for key, angle, line in zip(("forward", "reverse"), angles, lines, strict=True):
        sharp = np.exp(-angle[row, i, j] / 12)
        current_line = line[row, i, j]

        def peak(v, row=row, i=i, n=n):
            p = np.zeros((n, 2))
            np.maximum.at(p, (row, i // 5), v)
            return p

        movement[key] = np.c_[
            peak(sharp),
            peak(current_line),
            peak(sharp * current_line),
            peak(sharp * current_line * ready[row, i]),
            peak(proximity * sharp),
        ]
    return (row, i, j, models), movement


def allocate(d, n, outcomes, pairs, split, archive):
    # In fitting only, condition on a single identifiable first directed
    # edge. At evaluation predict every surviving edge and sum by side.
    # All candidates share the same out-of-fold sight event probability.
    from gapopener16 import conditional

    row, i, j, forms = pairs
    r = outcomes["r"]
    held = (r >= n) == (split == "extra")
    strict = outcomes["i"] >= 0
    label = (outcomes["i"][row] == i) & (outcomes["j"][row] == j)
    np.testing.assert_array_equal(np.bincount(row, label), strict)
    test = held[row]
    prob = {k: np.full(len(i), np.nan) for k in forms}
    for a, b in sets(d, n, r, split):
        for key, v in forms.items():
            prob[key][b[row]] = conditional(v, label, row, (a & strict)[row], b[row])
    hit = 1 - archive["sight"][:, 0]
    first = np.r_[0, np.flatnonzero(np.diff(row[test])) + 1]
    assert len(first) == held.sum()
    stats = []
    for key, p in prob.items():
        dist = p[test]
        np.testing.assert_allclose(np.add.reduceat(dist, first), 1)
        t = np.add.reduceat(dist * (i[test] < 5), first)
        archive[key] = np.column_stack([1 - hit, hit * t, hit * (1 - t)])
        if key == "pair":
            # Unconditional probability of each edge, allowing for no
            # contact. Ambiguous same-side mass is spread over edges.
            weights = np.zeros((len(hit), 10, 10), dtype="f")
            weights[(np.cumsum(held) - 1)[row[test]], i[test], j[test]] = dist
            archive["edge"] = weights * hit[:, None, None]
            np.testing.assert_allclose(archive["edge"].sum((1, 2)), hit, atol=1e-6)
            np.testing.assert_allclose(archive["edge"][:, :5].sum((1, 2)), archive[key][:, 1], atol=1e-7)
            np.testing.assert_allclose(archive["edge"][:, 5:].sum((1, 2)), archive[key][:, 2], atol=1e-7)
        norm = np.add.reduceat(dist**2, first)
        score = hit**2 * norm - 2 * hit * np.add.reduceat(dist * label[test], first) + strict[held]
        score += ((1 - hit) - (~strict[held])) ** 2
        best = np.maximum.reduceat(dist, first)
        top = np.where(dist == best[np.cumsum(held)[row[test]] - 1], np.arange(len(dist)), len(dist))
        choice = np.minimum.reduceat(top, first)
        chosen = label[test][choice]
        stats.append((key, (score, chosen)))
    return dict(stats)


def evaluate(d, split, archive, edges):
    r = archive["r"]
    cls = archive["cls"]
    delay = archive["delay"]
    rows = []
    masks = dict(
        all=np.ones(len(r), bool),
        same_live=archive["same_live"],
        same_hp=archive["same_hp"],
        quiet=archive["same_hp"] & archive["quiet"],
    )
    for scope, use in masks.items():
        diff = setup(d, r[use])
        y = np.eye(3)[cls[use]]
        models = {k: v[use] for k, v in archive.items() if v.ndim == 2 and v.shape[1] == 3}
        loss = {k: ((p - y) ** 2).sum(1) for k, p in models.items()}
        # Remove the event-rate difference and compare who attacks first.
        # Preserve the base probability of any qualifying hit.
        fixed = {}
        for k, p in models.items():
            q = models["base"].copy()
            q[:, 1:] = p[:, 1:] * ((1 - q[:, 0]) / p[:, 1:].sum(1))[:, None]
            fixed[k] = ((q - y) ** 2).sum(1)
        for key, v in loss.items():
            p = models[key]
            gap = loss["base"] - v
            dn = delay[use]
            hit = cls[use] > 0
            row = dict(
                split=split,
                scope=scope,
                model=key,
                n=use.sum(),
                rounds=len(np.unique(r[use])),
                t=y[:, 1].sum(),
                ct=y[:, 2].sum(),
                ties=((dn <= 192) & ~hit).sum(),
                ambiguous=archive["ambiguous"][use].sum(),
                early=((dn < 32) & hit).sum(),
                pred_t=p[:, 1].mean(),
                pred_ct=p[:, 2].mean(),
                side_correct=((1 + p[:, 1:].argmax(1)) == cls[use]).sum(),
                brier=v.mean(),
                fixed_brier=fixed[key].mean(),
                early_gain=np.mean(gap * hit * (dn < 32)),
                late_gain=np.mean(gap * hit * (dn >= 32)),
                none_gain=np.mean(gap * ~hit),
            )
            refs = ("base", "sight")
            if key == "forward":
                refs += ("reverse",)
            if key == "full":
                refs += ("totals", "pooled", "wrong", "rotate", "lag")
            for ref in refs:
                row.update({f"{ref}_{k}": entry for k, entry in diff(loss[ref] - v).items()})
            row.update({f"fixed_{k}": entry for k, entry in diff(fixed["base"] - fixed[key]).items()})
            if key in edges:
                # Remove ambiguous same-side positives only for the exact
                # edge score, since there is no unique label in that case.
                unique = use & ~(archive["ambiguous"] & (cls > 0))
                score, chosen = edges[key]
                row.update(
                    edge_n=unique.sum(),
                    edge_correct=chosen[unique].sum(),
                    edge_brier=score[unique].mean(),
                    edge_early=(chosen & unique & (delay < 32)).sum(),
                )
                for reference in ("pair_base", "pair_rotate", "pair"):
                    contrast = setup(d, r[unique])(edges[reference][0][unique] - score[unique])
                    row.update({f"edge_{reference}_{k}": val for k, val in contrast.items()})
            if key == "pair":
                # First threshold crossing in a round, before inspecting
                # the label. A simultaneous ambiguous reply is not an
                # unambiguous identification of both players.
                edge = archive["edge"].reshape(len(r), 100)
                confidence = edge.max(1)
                named = edge.argmax(1)
                actual = 10 * archive["i"] + archive["j"]
                correct = named == actual
                np.testing.assert_array_equal(correct, edges["pair"][1])
                for pct in (10, 25, 40):
                    ix = np.flatnonzero(use & (confidence >= pct / 100))
                    ix = ix[np.lexsort((archive["tick"][ix], r[ix]))]
                    ix = ix[np.unique(r[ix], return_index=True)[1]]
                    prefix = f"call{pct}_"
                    row[prefix + "n"] = len(ix)
                    row[prefix + "mean"] = confidence[ix].mean() if len(ix) else np.nan
                    row[prefix + "correct"] = correct[ix].sum()
                    row[prefix + "half"] = (correct[ix] & (delay[ix] >= 32)).sum()
                    row[prefix + "second"] = (correct[ix] & (delay[ix] >= 64)).sum()
            rows.append(row)
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    with np.load(OUT / "fusepulse-local.npz") as data:
        z = dict(data)
    outcomes = labels(z)
    outcomes["quiet"] = ~z["cues"][:, -2:, :, 0].any((1, 2))
    forms = features(z)
    r = outcomes["r"]
    pairs, motion = directed_pairs(d, z)
    for key, v in motion.items():
        forms[key] = np.c_[forms["sight"], v]
    rows = []
    for split in ("maps", "teams", "extra"):
        held = (r >= n) == (split == "extra")
        archive = {k: v[held] for k, v in outcomes.items()}
        with np.load(OUT / f"fuseflow-{split}-local.npz") as check:
            for key in ("r", "tick"):
                np.testing.assert_array_equal(archive[key], check[key])
        archive.update(predict(d, n, r, outcomes["cls"], forms, split))
        edge_scores = allocate(d, n, outcomes, pairs, split, archive)
        temp = OUT / f"fuseclash-{split}-pending-local.npz"
        np.savez_compressed(temp, **archive)
        temp.replace(OUT / f"fuseclash-{split}-local.npz")
        rows.extend(evaluate(d, split, archive, edge_scores))
        print(split, len(archive["r"]), flush=True)
    df = pd.DataFrame(rows)
    df.round(7).to_csv(OUT / "fuseclash.csv", index=False)
    print(df.query("model=='full'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
