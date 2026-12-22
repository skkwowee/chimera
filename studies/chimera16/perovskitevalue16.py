"""Perovskite: are the players exchanging fire still a threat?

Development-only spectator study. At half a second after each eligible
gun death, separate messages from surviving guns linked to a living rival
by recent damage, guns linked to a dead rival and other guns. Distinguish
a fresh shooter, a silent previous shooter and continued fire. Weight the
same actor's messages by current or projected opposing lines and proximity.
A linkage is historical. Subsequent shots need not target that player.
No perceptions, intent or causal effects are observed.

Compare win conversion conditioned on NO new deaths, balanced losses, a
net T gain or a net CT gain during the next five seconds (all causes,
truncated at round end). Fit the probabilities of a loss on either side,
imbalance given a loss and direction given imbalance. Also learn the
conversion price of each state in the training fold only. Add half of
the change in projected price due to history to Chrysoberyl Sequence.
No outcome or held probability enters any fit as a feature. Prediction
averages all future states. Planted reads keep their existing forecasts.

Primary: Link vs Sequence on later reads, equally weighting rounds.
Counts retains simple side totals. Swap cycles living actors within
each team after constructing event histories, holding side totals fixed.
Earlier moves the event bins 32 ticks back while keeping current roster
and geometry. Direct fits win instead of conversion. Other contrasts
are diagnostic. Pace changes only incidence and whether losses balance.
Direction changes only the sign given unequal losses. Geometry takes the
difference between Link and Counts. Back reverses the full update. Series bootstrap with fixed predictions. Refit panels
share observations, and nearby clocks can share events.
"""

import numpy as np
import pandas as pd
from benitoiterays16 import RAYS, TIMES
from chrysoberylvalue16 import (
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
    load,
    prepare,
    probe,
    report,
    rounds,
    run,
    saved,
    scale,
    stages,
    targets,
)
from gapfresh16 import rotate
from garnetcue16 import stats


def history(z, u, data):
    x, _, live, *_ = data
    n = len(u)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    e = e[(e[:, 4] == 1) & (e[:, 2] >= 0) & (e[:, 5] <= 2)]
    lo, hi = np.searchsorted(e[:, 0], [z["r"][u], z["r"][u] + 1])
    fire = np.zeros((n, 3, 10))
    dmg = np.zeros((n, 3, 10, 10))
    kill = np.zeros((n, 3, 10, 10))
    for k, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, i, j, _, kind, hp = e[l:h].T
        age = z["tick"][u[k]] - tick
        assert ((age == 32) & (kind == 1) & (i == z["initiator"][u[k]]) & (j == z["fallen"][u[k]])).any()
        take = (age >= 0) & (age < 96)
        shot = take & (kind == 2)
        pair = take & (j >= 0) & (i // 5 != j // 5)
        hit = pair & (kind == 0) & (hp > 0)
        death = pair & (kind == 1)
        np.add.at(fire[k], (age[shot] // 32, i[shot]), 1)
        np.add.at(dmg[k], (age[hit] // 32, i[hit], j[hit]), hp[hit] / 100)
        np.add.at(kill[k], (age[death] // 32, i[death], j[death]), 1)
    with np.load(RAYS) as f:
        np.testing.assert_array_equal(f["tick"][u], z["tick"][u])
        q = f["rays"][u].astype("f")
    q[:, 1] = q[:, 1].swapaxes(1, 2).copy()
    q = q[row[:, None], z["order"][u, ::5] // 5]
    weight = (q[..., 0] * (1 - q[..., 1]) * (0.15 + 0.85 * q[..., 2]) / (1 + np.asarray(TIMES) / 48)).max(4)
    line = np.zeros((n, 10, 10))
    line[:, :5, 5:] = weight[:, 0]
    line[:, 5:, :5] = weight[:, 1]
    dist = np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3)
    enemy = np.arange(10) // 5
    line += 0.16 * np.exp(-dist / 650) * (enemy[:, None] != enemy)
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & (x[:, :, 14] <= 0)
    line *= live[:, :, None] * live[:, None, :] * (0.3 + 0.7 * ready[:, :, None])
    out = line.max(2)
    risk = line.max(1)
    hp = x[:, :, 5] / 100
    first = z["initiator"][u]
    side = np.where(first < 5, 1.0, -1.0)
    lead = live[:, :5].sum(1) - live[:, 5:].sum(1)

    def total(a):
        return (a * live).reshape(n, 2, 5).sum(2)

    def gap(a):
        b = total(a)
        return b[:, 0] - b[:, 1]

    def block(k, swap=False):
        recent = fire[:, k] > 0
        old = fire[:, k + 1] > 0
        link = dmg[:, k] + dmg[:, k + 1]
        live_target = (link * live[:, None]).sum(2) > 0
        spent = (link * ~live[:, None]).sum(2) > 0
        struck = (link * live[:, :, None]).sum(1) > 0
        attacker = kill[:, k : k + 2].sum((1, 3)) > 0
        fresh = recent & ~old
        stopped = old & ~recent
        role = np.stack(
            [
                recent,
                old,
                fresh,
                stopped,
                recent & old,
                live_target,
                spent,
                struck,
                attacker,
                recent & live_target,
                recent & spent,
            ],
            2,
        )
        if swap:
            role = role[row[:, None], rotate(live)]
        counts = (role * live[:, :, None]).reshape(n, 2, 5, -1).sum(2).reshape(n, -1)
        parts = []
        for j in [0, 2, 3, 5, 6, 7, 8]:
            active = role[:, :, j]
            parts.extend([gap(active * out), gap(active * risk), gap(active * hp), gap(active * ready)])
        hot = role[:, :, 0] | role[:, :, 5] | role[:, :, 7]
        focus = np.maximum(risk, out) * hot
        shared = (focus.reshape(n, 2, 5).max(2)).min(1)
        intensity = focus.sum(1)
        dynamic = np.c_[
            shared,
            intensity,
            shared * lead,
            intensity * lead,
            side * shared,
            side * intensity,
            gap(hot * (out - risk)),
            gap(hot * (risk > out)),
            gap(hot * (risk > out) * (1 - hp)),
            gap((~hot) * (out > risk)),
            gap((~hot) * risk),
        ]
        return counts, np.c_[counts, np.column_stack(parts), dynamic]

    basic, full = block(0)
    shuffled, wrong = block(0, True)
    np.testing.assert_array_equal(shuffled, basic)
    return dict(counts=basic, link=full, swap=wrong, earlier=block(1)[1]), fire, dmg


def test(z, u, s, prepared, coarse, cover, g, blocks, p, y, fr, rows):
    m = prepared[4]
    post = prepared[-1]
    count = m["count"]
    lead = count[:, 0] - count[:, 1]
    ctx = np.c_[np.ones(len(y)), lead, count == 1, count.min(1) / 3, m["first"]]
    x = np.c_[m["material"], m["access"], m["dynamic"], m["aim"], coarse, cover]
    fallen = (g["d"] <= 320).sum(1)
    delta = g["gap"]
    phase = np.zeros(len(y), int)
    phase[~post] = np.select([delta > 0, delta < 0, fallen > 0], [2, 3, 1])
    changed = phase > 0
    unequal = phase >= 2
    gained = phase == 2
    truth = np.eye(4)[phase]
    events = (truth[:, 1:, None] * ctx[:, None, :]).reshape(len(y), -1)
    q = {k: np.zeros_like(truth) for k in ["base", *blocks]}
    shift = {k: np.zeros_like(y) for k in [*blocks, "direct", "pace", "direction", "geometry"]}
    for train, test in zip(*z[s], strict=True):
        t = train[u] & ~post
        v = test[u] & ~post
        a = intercept(scale(x, t))
        beta = fit(np.c_[a[t], events[t]], y[t], 230)
        common = a[v] @ beta[: a.shape[1]]
        effect = ctx[v] @ beta[a.shape[1] :].reshape(3, -1).T
        price = expit(common[:, None] + np.c_[np.zeros(v.sum()), effect])

        def law(f, t=t, v=v):
            def prob(mask, target):
                return expit(f[v] @ fit(f[mask], target[mask].astype(float), 500))

            return prob(t, changed), prob(t & changed, unequal), prob(t & unequal, gained)

        def compose(active, unbalanced, win):
            net = active * unbalanced
            return np.c_[1 - active, active - net, net * win, net * (1 - win)]

        b, c, d = law(a)
        base = compose(b, c, d)
        q["base"][v] = base
        for key, extra in blocks.items():
            plus = np.c_[a, scale(extra, t)]
            act, skew, adv = law(plus)
            pred = compose(act, skew, adv)
            q[key][v] = pred
            shift[key][v] = ((pred - base) * price).sum(1)
            if key == "link":
                shift["pace"][v] = ((compose(act, skew, d) - base) * price).sum(1)
                shift["direction"][v] = ((compose(b, c, adv) - base) * price).sum(1)
                shift["direct"][v] = expit(plus[v] @ fit(plus[t], y[t], 500)) - expit(a[v] @ fit(a[t], y[t], 500))
        shift["geometry"][v] = shift["link"][v] - shift["counts"][v]
    for prob in q.values():
        np.testing.assert_allclose(prob[~post].sum(1), 1.0)
    for key, v in shift.items():
        p[key] = (p["sequence"] + 0.5 * v).clip(0, 1)
    p["back"] = (p["sequence"] - 0.5 * shift["link"]).clip(0, 1)
    p["laz_link"] = (p["net_mix"] + 0.5 * shift["link"]).clip(0, 1)
    for tag, k in dict(all=~post, first=~post & m["first"], later=~post & ~m["first"]).items():
        loss = {key: ((a[k] - truth[k]) ** 2).sum(1) for key, a in q.items()}
        for key in blocks:
            gain = loss["base"] - loss[key]
            rows.append(
                dict(
                    split=s,
                    scope="phase_" + tag,
                    model=key,
                    ref="base",
                    n=k.sum(),
                    score=loss[key].mean(),
                    base=loss["base"].mean(),
                    gain=gain.mean(),
                    **stats(fr[k], gain),
                )
            )
        if s == "strict" and tag == "all":
            for j, name in enumerate(["quiet", "equal", "ahead", "behind"]):
                report(rows, s, name, k, "link", "base", {h: v[:, j] for h, v in q.items()}, truth[:, j], fr)
    return q, phase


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
    blocks, fire, dmg = history(z, u, data)
    for s in SPLIT:
        p, ref, law = run(z, d, u, s, prepared, paths, plant, other, coarse, cover, stage, g, truth)
        if s == "strict":
            assert abs(((p["net_mix"][first] - y[first]) ** 2).mean() - 0.179584932) < 1e-8
        q, phase = test(z, u, s, prepared, coarse, cover, g, blocks, p, y, fr, rows)
        for tag, k in dict(first=first, later=~first, all=np.ones(len(y), bool)).items():
            for key, base in [
                ("laz_link", "net_mix"),
                ("link", "direct"),
                ("link", "swap"),
                ("link", "counts"),
                ("link", "earlier"),
                *(
                    (key, "sequence")
                    for key in ("link", "earlier", "geometry", "swap", "counts", "back", "direct", "pace", "direction")
                ),
            ]:
                report(rows, s, tag, k, key, base, p, y, fr)
                if tag != "first":
                    rounds(rows, s, k, tag + "_round", p, key, base, y, fr, r)
            if tag == "later":
                print(s, rows[-18], flush=True)
        if s == "strict":
            for sign in [1, -1]:
                j = np.argmax((p["link"] - p["sequence"]) * sign * (~first))
                print(
                    fr.iloc[j][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[j]],
                    p["sequence"][j],
                    p["link"][j],
                    y[j],
                    fire[j, :2],
                    np.where(dmg[j, :2] > 0),
                    q["base"][j],
                    q["link"][j],
                    phase[j],
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "perovskitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
