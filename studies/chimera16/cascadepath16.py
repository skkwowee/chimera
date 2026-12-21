"""Can competing, simultaneous exposure lines anticipate a distributed fight?

Use regular preplant development clocks and five seconds of future labels.
The first two opposing gun kills may come from the same shooter (repeat),
share the first shooter as a victim (return), or involve four distinct
players (separate). Separate is not necessarily a different part of the map.
Far requires that the midpoints of the eventual pairs' cutoff positions
are at least 650 units apart. A first-two tie is fine for this symmetric
classification, but a tie for second and third cannot identify a unique pair.
Short rounds and clocks without two gun kills remain in the denominator.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from edgepath16 import draws
from edgepick16 import sides
from exactbridge16 import partners
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from scipy.special import expit, logit


def labels(d, h, r):
    # Join local exact gun deaths to the existing independently parsed
    # round-end-censored all-cause death labels. No future poses needed.
    with np.load(OUT / "outcomes-local.npz") as c:
        t = c["when"].astype(int)
        shooter = c["who"].astype(int)
    n = len(d)
    log = np.load(OUT / "popfire-local.npz")["events"]
    log = log[
        (log[:, 5] == 1) & (log[:, 4] == 1) & (log[:, 2] >= 0) & (log[:, 3] >= 0) & (log[:, 2] // 5 != log[:, 3] // 5)
    ]
    deaths = np.full((n, 10), 321, int)
    axis = np.arange(n)
    for name, u in d.groupby(d.series.astype(str) + "_" + d.demo).indices.items():
        bounds = np.load(OUT / "smokecenters_local" / (name + ".npz"))["rounds"]
        for rnd, k in d.iloc[u].groupby("round").indices.items():
            ix = u[k]
            now = bounds[rnd - 1, 0] + d.seconds.to_numpy()[ix] * 64
            lo, hi = np.searchsorted(log[:, 0], [ix.min(), ix.min() + 1])
            hit = log[lo:hi]
            dt = hit[:, 1] - now[:, None]
            q, a = np.where((dt > 0) & (dt <= 320))
            deaths[ix[q], hit[a, 3]] = dt[q, a]
            assert (shooter[ix[q], hit[a, 3]] == hit[a, 2]).all()
    use = deaths <= 320
    np.testing.assert_array_equal(t[use], deaths[use])
    assert (h[axis[:, None], -1, shooter.clip(min=0), 5][use] > 0).all()
    n = len(r)
    order = deaths[r].argsort(axis=1, kind="stable")
    v, b, c = order[:, :3].T
    i, j = shooter[r, v], shooter[r, b]
    first, second, third = deaths[r, v], deaths[r, b], deaths[r, c]
    stated = (second <= 320) & (second < third)
    same = stated & (i == j)
    counter = stated & ((i == b) | (j == v))
    separate = stated & ~(same | counter)
    assert not (same & counter).any()
    pose = h[:, -1, :, :3]
    delta = (pose[r, i] + pose[r, v] - pose[r, j] - pose[r, b]) / 2
    far = separate & (np.linalg.norm(delta, axis=1) >= 650)
    # Both first casualties on the same side, whether or not traded later.
    loss = stated & (v // 5 == b // 5)
    signed = np.where(v >= 5, 1, -1) * loss
    side = 2 * d.win.to_numpy()[r].astype(int) - 1
    assert (loss == (same | (separate & (i // 5 == j // 5)))).all()
    targets = dict(
        two=second <= 320, repeat=same, trade=counter, separate=separate, far=far, run=loss, split=loss & separate
    )
    meta = dict(
        lead=first,
        time=second,
        side=side,
        winner=side == signed,
        sign=signed,
        tied=(second <= 320) & (second == third),
        pair=np.c_[i, v, j, b],
    )
    return targets, meta


def score(z, expand):
    """Heuristic directed exposure weight. Not a probability or awareness label."""
    s = z["state"]
    ready = s[:, :, 16]
    near = s[:, :, 0]
    aim = s[:, :, 2]
    cue = z["cue"]
    clear = s[:, :, 13] * (1 - s[:, :, 15])
    potential = np.maximum(s[:, :, 9], 0.7 * clear)
    if expand:
        f = z["forward"]
        side = z["side"]
        straight = np.maximum(f[:, :, 0], 0.6 * f[:, :, 1])
        shift = np.maximum(side[:, :, 0], side[:, :, 1])
        potential = np.maximum.reduce([potential, 0.78 * straight, 0.60 * shift])
    # Include proximity, readiness, prior shots, vulnerability and
    # attention; only current or earlier cues affect these weights.
    reach = 0.23 * near + 0.77 * potential
    approach = (0.4 + 0.6 * aim) * (0.65 + 0.35 * ready) * (0.75 + 0.25 * near)
    activity = 0.90 + 0.10 * np.maximum(cue[:, :, 2], cue[:, :, 4])
    return (reach * approach * activity * (1.20 - 0.20 * s[:, :, 19]) * z["valid"]).astype("f")


def scramble(risk, valid):
    # Permute entire live T-CT links, transporting both directions together.
    # Preserve every pooled score, even the reciprocal pair competences.
    rng = np.random.default_rng(16)
    a, b = sides(risk)
    active = sides(valid)[0]
    rank = np.argsort(np.where(active, rng.random(a.shape), 2), axis=1, kind="stable")
    loc = active.cumsum(1) - 1
    idx = np.where(active, np.take_along_axis(rank, loc, axis=1), np.arange(25))
    left = np.take_along_axis(a, idx, axis=1)
    right = np.take_along_axis(b, idx, axis=1)
    np.testing.assert_array_equal(np.sort(left + right, 1), np.sort(a + b, 1))
    changed = np.c_[left, right.reshape(-1, 5, 5).transpose(0, 2, 1).reshape(-1, 25)]
    assert not changed[~valid].any()
    return changed


def graph(w, centers):
    # Each combination of two undirected confrontations is represented by
    # its four possible directions. Exclude a duel and its own reverse.
    i, j = np.triu_indices(50, k=1)
    reverse = (I[i] == J[j]) & (I[j] == J[i])
    a, b = i[~reverse], j[~reverse]
    repeat = I[a] == I[b]
    focus = J[a] == J[b]
    counter = (I[a] == J[b]) | (J[a] == I[b])
    split = ~(repeat | focus | counter)
    same = split & (I[a] // 5 == I[b] // 5)
    cols = (repeat, focus, counter, split, same)
    assert len(a) == 1200
    chunks = []
    for start in range(0, len(w), 512):
        chunk = slice(start, start + 512)
        product = w[chunk, a] * w[chunk, b]
        out = []
        for group in cols:
            support = product[:, group]
            out.extend([np.sqrt(support.max(1)), np.sqrt(support.sum(1))])
        offset = centers[chunk, a[split]] - centers[chunk, b[split]]
        far = np.sum(offset * offset, axis=2) >= 650**2
        separated = product[:, split] * far
        out.extend([np.sqrt(separated.max(1)), np.sqrt(separated.sum(1))])
        chunks.append(np.column_stack(out))
    return np.vstack(chunks)


def design(d, h, z):
    r, valid, s = z["r"], z["valid"], z["state"]
    x = h[r, -1]
    centers = 0.5 * (x[:, I, :3] + x[:, J, :3])
    live = x[:, :, 5] > 0
    count = live.reshape(-1, 2, 5).sum(2)
    hp = x[:, :, 5].reshape(-1, 2, 5).sum(2) / 100
    gear = (x[:, :, 7] * live).reshape(-1, 2, 5).sum(2) / 5000
    near, aim = s[:, :, 0], s[:, :, 2]
    t = d.seconds.to_numpy()[r] / 100
    still, project = score(z, False), score(z, True)

    def pool(w):
        a, b = sides(w)
        strongest = np.sort(np.maximum(a, b), axis=1)[:, -3:]
        return np.c_[strongest, w.sum(1), np.abs(a.sum(1) - b.sum(1)), np.maximum(a, b).sum(1)]

    line = np.maximum(z["side"][:, :, 0], z["side"][:, :, 1])
    cue = z["cue"]
    # The nuisance control has the same shot and projected line weights,
    # sorted irrespective of which players link the main opportunities.
    base = np.c_[
        t,
        t * t,
        count.sum(1),
        count.min(1),
        np.abs(count[:, 0] - count[:, 1]),
        hp.sum(1),
        np.abs(hp[:, 0] - hp[:, 1]),
        gear.sum(1),
        np.abs(gear[:, 0] - gear[:, 1]),
        near.max(1),
        near.sum(1),
        aim.max(1),
        (aim * near).max(1),
        s[:, :, 4].max(1),
        s[:, :, 9].sum(1),
        s[:, :, 13].sum(1),
        s[:, :, 15].sum(1),
        (s[:, :, 24] * near).max(1),
        (s[:, :, 22] * near).max(1),
        (s[:, :, 16] * near).max(1),
        (cue[:, :, 0] * near).max(1),
        (cue[:, :, 2] * near).max(1),
        (cue[:, :, 8] * near).max(1),
        z["forward"][:, :, 0].sum(1),
        line.sum(1),
        pool(still),
        pool(project),
    ]
    data = dict(
        base=base,
        still=graph(still, centers),
        live=graph(project, centers),
        shuffled=graph(scramble(project, valid), centers),
    )
    return data


def conditional(x, y, held, intercept):
    """Penalized logistic refit for each endpoint. Use training scale only."""
    mean = x.mean(0)
    std = x.std(0).clip(min=0.01)
    train = np.c_[np.ones(len(x)), (x - mean) / std]
    test = np.c_[np.ones(len(held)), (held - mean) / std]
    beta = np.zeros((train.shape[1], y.shape[1]))
    penalty = np.full(train.shape[1], 80.0)
    penalty[0] = 0.0001
    for k, target in enumerate(y.T):
        c = beta[:, k]
        c[0] = intercept[k]
        for _ in range(45):
            p = expit(train @ c)
            grad = train.T @ (target - p) - penalty * c
            if np.max(abs(grad)) < 0.0001:
                break
            curvature = train.T @ ((p * (1 - p))[:, None] * train) + np.diag(penalty)
            update = np.linalg.solve(curvature, grad)
            # Cap each Newton step in log-odds, including rare geometries.
            c += update / max(1.0, np.max(abs(train @ update)) / 3)
        else:
            raise ValueError("Nonconvergent logistic fit")
    return expit(test @ beta)


def fit(d, n, r, y, x):
    outcome = np.column_stack(list(y.values())).astype(float)
    pred = {k: np.full_like(outcome, np.nan) for k in x}
    for it, (a, b) in enumerate(partners(d, r, n, "both", True)):
        train = outcome[a]
        prior = logit(train.mean(0))
        xp, xq = x["base"][a], x["base"][b]
        for name, feature in x.items():
            u, v = (xp, xq) if name == "base" else (np.c_[xp, feature[a]], np.c_[xq, feature[b]])
            assert np.isnan(pred[name][b]).all()
            pred[name][b] = conditional(u, train, v, prior)
        if it % 10 == 0:
            print(it, int(a.sum()), int(b.sum()), flush=True)
    assert all(np.isfinite(u).all() for u in pred.values())
    return {k: dict(zip(y, score.T, strict=True)) for k, score in pred.items()}


def metrics(d, r, truth, pred):
    n = len(load_forecasts()[0])
    pairs = [("live", "base"), ("live", "still"), ("live", "shuffled"), ("shuffled", "base")]
    rows = []
    for scope, use in dict(all=r >= 0, core=r < n, extra=r >= n).items():
        for name, reference in pairs:
            if scope != "all" and reference != "base":
                continue
            if scope != "all" and name != "live":
                continue
            for target, u in truth.items():
                p = pred[name][target][use]
                q = pred[reference][target][use]
                loss = (p - u[use]) ** 2
                old = (q - u[use]) ** 2
                rows.append(
                    dict(
                        task="forecast",
                        scope=scope,
                        target=target,
                        model=name,
                        ref=reference,
                        n=len(p),
                        events=u[use].sum(),
                        rate=u[use].mean(),
                        forecast=p.mean(),
                        base=old.mean(),
                        brier=loss.mean(),
                        gain=(old - loss).mean(),
                        **compare(d.iloc[r[use]], old - loss, np.full(len(p), 1 / len(p))),
                    )
                )
    return rows


def no_answer(r, m):
    # Count any death on the side scoring first, from that first hit
    # until the original cutoff + 5 seconds, including non-gun deaths.
    delay = np.load(OUT / "outcomes-local.npz")["when"][r]
    kill = (delay > 0) & (delay >= m["lead"][:, None])
    origin = m["pair"][:, 0] // 5
    return ~(kill & (np.arange(10) // 5 == origin[:, None])).any(1)


def aftermath(d, r, y, m):
    with np.load(OUT / "edgevalue-strict-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        p = z["direct"]
    # Retrospective contrasts on the first side to secure both kills.
    # Score the residual from the same held pre-fight state probability.
    chance = np.where(m["sign"] == 1, p, 1 - p)
    won = m["winner"]
    unanswered = no_answer(r, m)
    results = []
    ix = np.flatnonzero(y["run"])
    f = ix[y["repeat"][ix]]
    g = ix[y["split"][ix]]
    for label, ids in [("repeat", f), ("split", g), ("near_split", g[~y["far"][g]]), ("far_split", g[y["far"][g]])]:
        results.append(
            dict(
                task="outcome",
                scope=label,
                n=len(ids),
                events=won[ids].sum(),
                rate=won[ids].mean(),
                forecast=chance[ids].mean(),
                excess=(won[ids] - chance[ids]).mean(),
                unanswered=unanswered[ids].mean(),
                median_lead=np.median(m["lead"][ids]) / 64,
                second=np.median(m["time"][ids]) / 64,
            )
        )
    for name, val in [("win", won), ("residual", won - chance), ("unanswered", unanswered)]:
        outcome = dict(task="contrast", scope=name, n=len(ix), delta=val[g].mean() - val[f].mean())
        for group in ["series", "event"]:
            j = pd.factorize(d[group].to_numpy()[r])[0]
            size = j.max() + 1
            w = draws(size)

            def delta(ids, j=j, w=w, size=size, val=val):
                return (w @ np.bincount(j[ids], val[ids], minlength=size)) / (w @ np.bincount(j[ids], minlength=size))

            outcome[group + "_low"], outcome[group + "_high"] = np.quantile(delta(g) - delta(f), [0.025, 0.975])
        results.append(outcome)
    return results


def pair_candidates(h, r, z, far):
    """Choose two unordered duels at each eligible clock, no future labels.

    Maximum product of pair weights, computed independently of the
    event forecast. Opposing kill direction is not part of the alert.
    """
    a, b = np.triu_indices(25, 1)
    keep = (a // 5 != b // 5) & (a % 5 != b % 5)
    a, b = a[keep], b[keep]
    ok = sides(z["valid"])[0]
    allowed = ok[:, a] & ok[:, b]
    if far:
        x = h[r, -1, :, :3]
        mid = (x[:, I[:25]] + x[:, J[:25]]) / 2
        for start in range(0, len(r), 1024):
            u = slice(start, start + 1024)
            delta = mid[u, a] - mid[u, b]
            allowed[u] &= np.sum(delta * delta, axis=2) >= 650**2
    with np.load(OUT / "edgejoint-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        first = f["full"][:, :50]
    live = score(z, True)
    choices = {}
    for name, q in [
        ("live", live),
        ("still", score(z, False)),
        ("shuffled", scramble(live, z["valid"])),
        ("first", first),
    ]:
        w = sum(sides(q))
        i = np.where(allowed, w[:, a] * w[:, b], -1).argmax(1)
        choices[name] = np.c_[a[i], b[i]]
    return allowed.any(1), choices


def calls(d, h, z, y, m, pred):
    r = z["r"]
    grp = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    sec = d.seconds.to_numpy()[r]
    ab = m["pair"].reshape(len(r), 2, 2)
    # Truth is scored only after deciding on a clock and two pairs.
    true = np.sort(np.min(ab, 2) * 5 + np.max(ab, 2) - 5, axis=1)
    results = []
    for target in ["two", "separate", "far"]:
        if target == "two":
            feasible = r >= 0
            choices = {}
        else:
            feasible, choices = pair_candidates(h, r, z, target == "far")
        for threshold in [0.2, 0.3, 0.5]:
            for model in ["live", "base"]:
                q = pred[model][target]
                ids = np.flatnonzero(feasible & (q >= threshold))
                if not len(ids):
                    continue
                order = ids[np.lexsort((sec[ids], grp[ids]))]
                u = order[np.unique(grp[order], return_index=True)[1]]
                actual = y[target][u]
                row = dict(
                    task="alert",
                    scope=str(threshold),
                    target=target,
                    model=model,
                    n=len(u),
                    events=actual.sum(),
                    forecast=q[u].mean(),
                    rate=actual.mean(),
                    early1=(actual & (m["lead"][u] >= 64)).sum(),
                    second1=(actual & (m["time"][u] >= 64)).sum(),
                    zero=(m["lead"][u] > 320).sum(),
                )
                for key, pairs in choices.items():
                    overlap = (pairs[u, :, None] == true[u, None, :]).any(2).sum(1)
                    row[key + "_one"] = ((overlap >= 1) & actual).sum()
                    row[key + "_both"] = ((overlap == 2) & actual).sum()
                    row[key + "_early"] = ((overlap == 2) & actual & (m["lead"][u] >= 64)).sum()
                results.append(row)
    return results


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "edgeboard-local.npz") as f:
        z = {k: f[k] for k in ["r", "valid", "state", "side", "cue", "forward"]}
    r = z["r"]
    y, m = labels(d, h, r)
    print("labels", {k: int(v.sum()) for k, v in y.items()}, m["tied"].sum(), flush=True)
    data = design(d, h, z)
    pred = fit(d, n, r, y, data)
    out = pd.DataFrame(metrics(d, r, y, pred) + aftermath(d, r, y, m) + calls(d, h, z, y, m, pred))
    out.round(10).to_csv(OUT / "cascadepath.csv", index=False)
    np.savez_compressed(
        OUT / "cascadepath-local.npz",
        r=r,
        targets=np.array(list(y)),
        **{k: np.column_stack(list(v.values())) for k, v in pred.items()},
    )
    print(
        out.query("scope=='all' and model=='live'")[
            ["target", "ref", "rate", "base", "brier", "gain", "event_low", "event_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
