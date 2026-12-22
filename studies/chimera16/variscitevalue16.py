"""Variscite. Which attacker recovers the loose C4 after a gun kill?

Primary strict development summed six-way Brier. Issue a forecast at each
ongoing preplant opposing gun kill with killer and opponent alive, no living C4
holder, and a recorded post-freeze release unclaimed at this tick.
Predict the next recorded picker within five seconds before round end,
or no pickup. Include empty and very short follow-up. Multiple forecasts
can precede the same recovery. No requirement the player lives two seconds.

Direct learns a shared softmax across living T slots plus no pickup.
Integrate adds two-second T loss identities, observing them only in
eligible training rounds. At inference use all 32 alternatives weighted
by Iris Cross. An early picker can subsequently die. For Danger, replace
the allocation within each forecast death count using individual trained
death logits. Rotate and Uniform keep the same counts and reprioritize
identities. Static removes T movement and facing. Swap rotates current
movement and facing among living teammates. Nearest redirects all
direct pickup mass to the closest by path. Inputs use reported dropper
position on release, not exact bomb physics, intent or player knowledge.

Timed is exploratory. Predict an early pickup (+1..128 ticks), then
late (+129..320) given none early, within each possible loss set.
Dead players are excluded only from the late head. Twin fits both
clocks without the survival scenarios. Delayed forecasts a later
pickup, including all earlier pickups as misses. Commit adds prior
half-second speed and facing changes, closest pass under a constant
velocity path, approach under threat and interactions with range and
the age of the drop. Mistake rotates the extra motion channels.
Name scores all six outcomes, Any the binary recovery, and Identity
the conditional player distribution restricted to observed recoveries.
Correct and Before count correct top T names, treating all no-pickup
clocks as misses. In calls, Before uses the nearest T on the same
alerts. First crossing per round, break ties by probability, pick only
the top player at each cutoff. Calls at different thresholds can differ.

Win rows transfer half the estimated value of the difference in held
pickup forecasts to Orchid Chain. Train a local ridge-logit adjustment
on actual recoveries against the direct state at kill, including
subsequent casualty counts only in training controls. Price pickup
probability, late clock, nearest and relative picker health. Contrast
uses Timed minus the named model. Personal uses the individual terms
alone vs Direct. Commit compares extended motion vs Integrate.
No fitted prices use held forecasts. Series intervals use fixed forecasts. Refits overlap. Development only.
"""

import numpy as np
import pandas as pd
from gentianvalue16 import CACHE_GRID
from orchidvalue16 import design, fit, intercept
from scipy.optimize import minimize
from scipy.special import expit, logit, softmax
from tidetail16 import intervals
from topazvalue16 import BITS, CODE, FILE, ITEM, OUT, deaths, first, read, rotate


def sample(z):
    len(z["r"])
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        rec = f["record"]
        wait = f["wait"]
    with np.load(ITEM) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        held = (f["fields"][:, :, 0] & (z["x"][:, 1, :, 5] > 0)).any(1)
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant = dict(zip(f["r"], f["tick"], strict=True))
    pre = z["tick"] < np.array([plant.get(r, np.inf) for r in z["r"]])
    candidate = (z["remaining"] > 0) & pre & ~held & (rec[:, 0] > 0)
    keep = candidate & z["active"] & (rec[:, 4] == 0)
    with np.load(CACHE_GRID) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"][candidate])
        np.testing.assert_array_equal(f["home"], rec[candidate, 5:])
        geom = f["a"][keep[candidate]]
    k = np.flatnonzero(keep)
    frame = z["frame"].iloc[k].reset_index(drop=True)
    label = np.full(len(k), 5)
    for (series, demo), ids in frame.groupby(["series", "demo"]).indices.items():
        drops = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        for a in ids:
            v = k[a]
            rd = frame["round"].iat[a]
            t = rec[v, 1]
            row = drops[(drops[:, 0] == rd) & (drops[:, 1] == t - z["start"][v])]
            assert len(row) == 1 and not row[0, 6]
            lag, slot = row[0, 4:6]
            if lag < 0:
                assert wait[v] > 320
            else:
                assert 0 < wait[v] == lag + t - z["tick"][v]
                if wait[v] <= 320:
                    label[a] = slot
    on = z["x"][k, 1, :5, 5] > 0
    idx = label < 5
    assert on[idx, label[idx]].all() and np.array_equal(idx, wait[k] <= 320)
    print("pre-freeze excluded", np.sum(candidate & z["active"] & ~keep), "all", len(k), "picked", idx.sum())
    return frame, k, geom, rec[k], label, wait[k]


def inputs(z, k, g, rec):
    x = z["x"][k, 1]
    old = z["x"][k, 0]
    live = x[:, :, 5] > 0
    on = live[:, :5]
    raw, dist, sight = g[:, :10], g[:, 10:20], g[:, 20:30]
    sites = g[:, 32:34]
    gap = dist[:, :5]
    straight = raw[:, :5]
    nearest = np.where(on, gap, 1e5).min(1)
    guard = np.where(live[:, 5:], dist[:, 5:], 1e5).min(1)
    sec = 115 - z["seconds"][k]
    ready = (z["weapon"][k, 1] != "") & (x[:, :, 8] > 0) & (x[:, :, 9] == 0) & live
    aim = z["geom"][k, 1, 5:, :5, 6] * ready[:, 5:, None]
    challenge = aim.max(1)
    release = rec[:, None, 5:]
    delta = release - x[:, :, :3]
    angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - np.deg2rad(x[:, :, 3])
    closing = np.linalg.norm(release - old[:, :, :3], axis=2) - raw
    future = np.linalg.norm(delta - 3 * (x[:, :, :3] - old[:, :, :3]), axis=2)
    speed = np.linalg.norm(x[:, :, :3] - old[:, :, :3], axis=2)
    fire = z["pulse"][k, 0, :5]
    deadline = sec - 3.2 - (nearest + sites.min(1)) / 225
    common = np.c_[
        on.sum(1),
        live[:, 5:].sum(1),
        np.log1p(rec[:, 2]),
        rec[:, 3],
        rec[:, 2] == 0,
        sec.clip(-1, 50),
        deadline.clip(-5, 12),
        np.exp(-guard / 600),
        (ready[:, 5:] * sight[:, 5:]).sum(1),
        np.where(live[:, 5:], closing[:, 5:], 0).max(1),
    ]
    radial = (gap - nearest[:, None]).clip(0, 1500)
    actor = np.stack(
        [
            gap.clip(0, 2000),
            straight.clip(0, 1500),
            np.exp(-gap / 250),
            np.log1p(straight),
            np.exp(-radial / 250),
            np.abs(delta[:, :5, 2]).clip(0, 400),
            gap < 1100,
            straight < 1100,
            sight[:, :5],
            x[:, :5, 5],
            x[:, :5, 7],
            ready[:, :5],
            challenge,
            fire[:, :, 0],
            fire[:, :, 3],
            z["i"][k, None] == np.arange(5),
        ],
        axis=2,
    )
    heading = np.stack(
        [
            closing[:, :5],
            np.cos(angle[:, :5]),
            np.exp(-future[:, :5] / 250),
            speed[:, :5],
            closing[:, :5] * np.exp(-gap / 400),
            np.cos(angle[:, :5]) * sight[:, :5],
        ],
        axis=2,
    )
    base = np.concatenate([actor, np.broadcast_to(common[:, None], (*on.shape, len(common[0])))], axis=2)
    full = np.concatenate([base, heading], axis=2)
    peer = rotate(live)[:, :5]
    swap = np.concatenate([base, heading[np.arange(len(k))[:, None], peer]], axis=2)
    from dahliagrid16 import grid

    track = grid(z)[k]

    def commit(slot):
        row = np.arange(len(k))[:, None]
        pos = x[:, :5, :3]
        offset = release - pos
        heading = track[row, 3, slot, :3] - track[row, 0, slot, :3]
        before = track[row, 1, slot, :3] - track[row, 0, slot, :3]
        after = track[row, 3, slot, :3] - track[row, 1, slot, :3]
        lateral = np.linalg.norm(heading, axis=2)
        bearing = np.arctan2(offset[:, :, 1], offset[:, :, 0])
        alignment = np.cos(bearing - np.deg2rad(track[row, 3, slot, 3]))
        turn = alignment - np.cos(bearing - np.deg2rad(track[row, 0, slot, 3]))
        direct = (heading * offset).sum(2) / straight.clip(1)
        pace = np.linalg.norm(after, axis=2) - np.linalg.norm(before, axis=2)
        time = ((offset * heading).sum(2) / np.square(lateral).clip(1)).clip(0, 6)
        passing = np.exp(-np.linalg.norm(offset - time[:, :, None] * heading, axis=2) / 150)
        closing_ct = np.where(live[:, 5:], dist[:, 5:], 5000).min(1)
        race = np.clip((closing_ct[:, None] - gap) / 500, -2, 2)
        reach = gap < 520
        moving = lateral > 60
        extra = np.stack(
            [
                pace,
                lateral,
                direct,
                direct / lateral.clip(1),
                passing,
                passing * moving,
                turn,
                turn * reach,
                alignment * reach,
                direct * reach,
                challenge * reach,
                fire[:, :, 0] * reach,
                race,
                reach,
                race * moving,
                alignment * np.exp(-straight / 250),
                (rec[:, 2, None] == 0) * direct,
            ],
            axis=2,
        )
        return np.concatenate([full, extra], axis=2)

    return on, gap, base, full, swap, peer, commit(np.arange(5)[None, :]), commit(peer)


def train(x, on, label):
    y = np.eye(6)[label, :5]

    def fn(beta):
        q = softmax(np.c_[np.where(on, x @ beta, -1e6), np.zeros(len(label))], axis=1)
        loss = -np.log(q[np.arange(len(y)), label].clip(1e-100)).sum()
        grad = np.einsum("ijk,ij->k", x, q[:, :5] - y)
        return loss + 10 * (beta[1:] @ beta[1:]), grad + 20 * np.r_[0, beta[1:]]

    res = minimize(fn, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B", options={"maxiter": 350, "ftol": 1e-9})
    assert res.success
    return res.x


def run(z, k, g, y, s, wait):
    on, gap, base, full, swap, peer, commit, misassign = g
    with np.load(OUT / f"irisnet-{s}-cross-local.npz") as f:
        ix = f["idx"]
        np.testing.assert_array_equal(f["kills"], z["kills"][ix])
        law = f["pred"][:, :1024].astype(float).reshape(-1, 32, 32).sum(2)
        law /= law.sum(1, keepdims=True)
    with np.load(OUT / "islegrid-local.npz") as f:
        test = f[s + "_test"][:, np.searchsorted(f["r"], z["r"][k])]
    tr = z["train"][s][:, k]
    sel = np.flatnonzero(test.any(0))
    lookup = np.searchsorted(ix, k[sel])
    np.testing.assert_array_equal(ix[lookup], k[sel])
    prob = law[lookup]
    dead = z["dead"][k, :5]
    late_label = (wait > 128) & (y < 5)
    assert not dead[late_label, y[late_label]].any()
    step = gap.clip(0, 1500)

    def fate(loss):
        diff = np.sum(loss, axis=-1, keepdims=True) - loss
        return np.stack([loss, diff, loss * (step / 500), loss * (gap < 400), diff * np.exp(-gap / 400)], axis=2)

    extra = fate(dead.astype(float))
    all_states = np.stack([fate(np.broadcast_to(b, on.shape)) for b in BITS], axis=1)
    output = {
        name: np.zeros((len(sel), 6))
        for name in ["static", "direct", "swap", "integrate", "rotate", "uniform", "danger"]
    }
    seen = np.zeros(len(sel))
    output["commit"] = np.zeros((len(sel), 6))
    output["mistake"] = np.zeros((len(sel), 6))
    for key in ("timed", "delayed", "early", "timed_danger", "timed_rotate", "timed_uniform", "twin", "timed_static"):
        output[key] = np.zeros((len(sel), 6))
    for a, b in zip(tr, test, strict=True):
        use = b[sel]
        v = sel[use]
        if not len(v):
            continue
        assert not set(z["frame"].series.iloc[k[a]]) & set(z["frame"].series.iloc[k[b]])
        seen[use] += 1
        assert not (a & b).any()

        def normalize(t, a=a):
            sample = t[a][on[a]]
            return sample.mean(0), sample.std(0).clip(0.05)

        def one(t, normalize=normalize):
            mu, sd = normalize(t)
            h = ((t - mu) / sd).clip(-5, 5)
            return np.concatenate([np.ones((*t.shape[:2], 1)), h], axis=2)

        for key, t in [("static", base), ("direct", full)]:
            h = one(t)
            beta = train(h[a], on[a], y[a])
            output[key][use] = softmax(np.c_[np.where(on[v], h[v] @ beta, -1e6), np.zeros(len(v))], axis=1)
            if key == "direct":
                mu, sd = normalize(t)
                score = beta[0] + ((swap[v] - mu) / sd).clip(-5, 5) @ beta[1:]
                output["swap"][use] = softmax(np.c_[np.where(on[v], score, -1e6), np.zeros(len(v))], axis=1)
        mu, sd = normalize(extra)
        m = np.concatenate([h[a], ((extra[a] - mu) / sd).clip(-5, 5)], axis=2)
        beta = train(m, on[a], y[a])
        scores = (h[v] @ beta[: -len(mu)])[:, None, :] + ((all_states[v] - mu) / sd).clip(-5, 5) @ beta[-len(mu) :]
        end = softmax(
            np.concatenate([np.where(on[v, None, :], scores, -1e6), np.zeros((len(v), 32, 1))], axis=2), axis=2
        )
        p = prob[use]
        valid = ~((~on[v, None, :]) & (BITS == 1)).any(2)
        assert p[~valid].max(initial=0) < 1e-7
        wrong = BITS[:, peer[v]].transpose(1, 0, 2) @ CODE
        individual = fit(h[a][on[a]], dead[a][on[a]].astype(float), 90)
        power = np.exp((h[v] @ individual) @ BITS.T) * valid
        uniform = np.zeros_like(p)
        danger = np.zeros_like(p)
        for n in range(6):
            mask = BITS.sum(1) == n
            u = valid[:, mask]
            d = power[:, mask]
            mass = p[:, mask].sum(1, keepdims=True)
            uniform[:, mask] = mass * u / u.sum(1, keepdims=True).clip(1)
            danger[:, mask] = mass * d / d.sum(1, keepdims=True).clip(1e-12)
        output["integrate"][use] = np.einsum("ns,nsi->ni", p, end)
        output["rotate"][use] = np.einsum("ns,nsi->ni", p, end[np.arange(len(v))[:, None], wrong])
        output["uniform"][use] = np.einsum("ns,nsi->ni", uniform, end)
        output["danger"][use] = np.einsum("ns,nsi->ni", danger, end)
        inputs = one(commit)
        feature = np.concatenate([inputs[a], ((extra[a] - mu) / sd).clip(-5, 5)], axis=2)
        co = train(feature, on[a], y[a])
        center, scale = normalize(commit)
        for tag, move in [("commit", commit), ("mistake", misassign)]:
            score = co[0] + ((move[v] - center) / scale).clip(-5, 5) @ co[1 : -len(mu)]
            score = score[:, None, :] + ((all_states[v] - mu) / sd).clip(-5, 5) @ co[-len(mu) :]
            pp = softmax(
                np.concatenate([np.where(on[v, None, :], score, -1e6), np.zeros((len(v), 32, 1))], axis=2), axis=2
            )
            output[tag][use] = np.einsum("ns,nsi->ni", p, pp)
        for model, features in [("timed", full), ("twin", full), ("timed_static", base)]:
            rich = one(features)
            current = rich[a]
            predict = rich[v, None]
            still = on[a]
            remain = on[v, None]
            later = wait[a] > 128
            if model != "twin":
                current = np.concatenate([current, ((extra[a] - mu) / sd).clip(-5, 5)], axis=2)
                existing = np.broadcast_to(predict, (len(v), 32, *predict.shape[2:]))
                predict = np.concatenate([existing, ((all_states[v] - mu) / sd).clip(-5, 5)], axis=3)
                still = still & ~dead[a]
                remain = remain & ~BITS.astype(bool)
            early = train(current, on[a], np.where(later, 5, y[a]))
            late = train(current[later], still[later], y[a][later])

            def distribution(u):
                return softmax(np.concatenate([u, np.zeros((*u.shape[:2], 1))], axis=2), axis=2)

            one_prob = distribution(np.where(on[v, None], predict @ early, -1e6))
            second = distribution(np.where(remain, predict @ late, -1e6))
            second *= one_prob[:, :, 5, None]
            combined = second.copy()
            combined[:, :, :5] += one_prob[:, :, :5]
            if model == "twin":
                output[model][use] = combined[:, 0]
            else:
                output[model][use] = np.einsum("ns,nsi->ni", p, combined)
            if model == "timed":
                second[:, :, 5] = 1 - second[:, :, :5].sum(2)
                output["early"][use] = np.einsum("ns,nsi->ni", p, one_prob)
                output["delayed"][use] = np.einsum("ns,nsi->ni", p, second)
                output["timed_danger"][use] = np.einsum("ns,nsi->ni", danger, combined)
                output["timed_uniform"][use] = np.einsum("ns,nsi->ni", uniform, combined)
                output["timed_rotate"][use] = np.einsum("ns,nsi->ni", p, combined[np.arange(len(v))[:, None], wrong])
    np.testing.assert_array_equal(seen, 1)
    near = np.where(on[sel], gap[sel], 1e6).argmin(1)
    output["nearest"] = (
        np.eye(6)[near] * (1 - output["direct"][:, 5, None]) + np.eye(6)[5] * output["direct"][:, 5, None]
    )
    for p in output.values():
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
    return sel, output


def metrics(rows, z, k, g, y, wait, frame, rec, sel, output, s):
    f = frame.iloc[sel].reset_index(drop=True)
    on, dist, *_ = g
    t = k[sel]
    firsts = first(z["r"][t], z["tick"][t], -t)
    releases = pd.MultiIndex.from_arrays([z["r"][t], rec[sel, 1]]).factorize()[0]
    unique = first(releases, z["tick"][t], -t)
    masks = {
        "all": np.arange(len(t)),
        "first": firsts,
        "release": unique,
        "multiple": np.flatnonzero(on[sel].sum(1) > 1),
        "death": np.flatnonzero(rec[sel, 3] == 1),
        "placed": np.flatnonzero(rec[sel, 3] == 0),
    }
    tests = [(key, "integrate") for key in ["direct", "static", "nearest", "swap", "danger", "rotate", "uniform"]]
    tests.extend(
        (key, "timed") for key in ["integrate", "twin", "timed_static", "timed_danger", "timed_uniform", "timed_rotate"]
    )
    tests.extend(
        [
            ("static", "direct"),
            ("direct", "commit"),
            ("integrate", "commit"),
            ("nearest", "commit"),
            ("mistake", "commit"),
        ]
    )
    val = np.eye(6)[y[sel]]
    for name, idx in masks.items():
        if s != "strict" and name not in ["all", "first"]:
            continue
        for task in ["name", "any", "identity"] if name in ["all", "multiple"] else ["name"]:
            sub = idx[y[sel[idx]] < 5] if task == "identity" else idx
            p = val[sub]
            if task == "any":
                p = p[:, 5:]
            if task == "identity":
                p = p[:, :5]
            scores = {}
            for key, q in output.items():
                pred = q[sub]
                if task == "identity":
                    pred = pred[:, :5] / pred[:, :5].sum(1, keepdims=True).clip(1e-15)
                if task == "any":
                    pred = pred[:, 5:]
                scores[key] = ((p - pred) ** 2).sum(1)
            checks = (
                tests
                if name == "all"
                else [
                    ("direct", "integrate"),
                    ("twin", "timed"),
                    ("nearest", "integrate"),
                    ("timed_static", "timed"),
                    ("integrate", "commit"),
                ]
            )
            error = np.stack([scores[a] - scores[b] for a, b in checks], axis=1)
            ci = intervals(f.iloc[sub], np.ones(len(sub)), error)
            for h, (a, b) in enumerate(checks):
                rows.append(
                    dict(
                        split=s,
                        task=task,
                        scope=name,
                        ref=a,
                        model=b,
                        n=len(sub),
                        positive=(y[sel[sub]] < 5).sum(),
                        base=scores[a].mean(),
                        score=scores[b].mean(),
                        gain=error[:, h].mean(),
                        low=ci["series_low"][h],
                        high=ci["series_high"][h],
                        up=ci["series_up"][h],
                        series=ci["series_n"][h],
                        correct=(output[b][sub, :5].argmax(1) == y[sel[sub]]).sum(),
                        before=(output[a][sub, :5].argmax(1) == y[sel[sub]]).sum(),
                    )
                )
    closest = np.where(on[sel], dist[sel], 1e6).argmin(1)
    for key in ["integrate", "direct", "timed", "delayed", "commit"]:
        p = output[key][:, :5]
        tip = p.argmax(1)
        for threshold in [0.2, 0.35] if key == "delayed" else [0.4, 0.6]:
            high = np.flatnonzero(p.max(1) >= threshold)
            q = high[first(z["r"][t[high]], z["tick"][t[high]], p[high].max(1))]
            if not len(q):
                continue
            recipient = y[sel[q]]
            lag = wait[sel[q]]
            actual = (recipient < 5) & ((lag > 128) if key == "delayed" else True)
            hit = actual & (recipient == tip[q])
            near = actual & (recipient == closest[q])
            rows.append(
                dict(
                    split=s,
                    task="call",
                    scope=str(threshold),
                    model=key,
                    n=len(q),
                    positive=actual.sum(),
                    correct=hit.sum(),
                    before=near.sum(),
                    wrong=(actual & ~hit).sum(),
                    absent=(~actual).sum(),
                    predicted=p[q].max(1).mean(),
                    observed=hit.mean(),
                    switched=(closest[q] != tip[q]).sum(),
                    helped=(hit & ~near).sum(),
                    hurt=(near & ~hit).sum(),
                    median_ticks=np.median(lag[hit]) if hit.any() else np.nan,
                    second=(hit & (lag >= 64)).sum(),
                    two=(hit & (lag > 128)).sum(),
                )
            )
            if s == "strict" and key == "commit":
                for ok in [hit & ~near, ~hit]:
                    sub = q[ok]
                    if not len(sub):
                        continue
                    i = sub[p[sub].max(1).argmax()]
                    print(
                        "case",
                        threshold,
                        z["kills"][t[i]],
                        f["map"].iat[i],
                        f["round"].iat[i],
                        tip[i],
                        closest[i],
                        p[i].max(),
                        y[sel[i]],
                        wait[sel[i]],
                    )


def winner(rows, z, k, g, y, sel, out, s, x, ix, chain):
    from orchidvalue16 import evaluate

    loc = np.searchsorted(ix, k[sel])
    np.testing.assert_array_equal(ix[loc], k[sel])
    baseline = chain[loc]
    frame = z["frame"].iloc[k].reset_index(drop=True)
    on, dist, base, full, *_ = g
    # Use observed counts as conditioning variables only in training.
    stock = z["dead"][k].reshape(-1, 2, 5).sum(2)
    sign = z["sign"][k]
    nearest = np.where(on, dist, 1e6).argmin(1)
    n = np.arange(len(k))
    status = full[n, nearest]
    clock = z["seconds"][k]
    controls = np.c_[x[k] * sign[:, None], sign, stock, status, clock]
    health = z["x"][k, 1, :5, 5] / 100
    personal = health - (health * on).sum(1, keepdims=True) / on.sum(1, keepdims=True)

    def terms(p, n, nearest, personal, clock):
        mass = p[:, :5].sum(1)
        return np.c_[mass, mass * (clock > 80), p[n, nearest], (p[:, :5] * personal).sum(1)]

    obs = terms(np.eye(6)[y], n, nearest, personal, clock)

    def held(label):
        return terms(out[label], np.arange(len(sel)), nearest[sel], personal[sel], clock[sel])

    price = np.zeros_like(obs[sel])
    with np.load(OUT / "islegrid-local.npz") as f:
        test = f[s + "_test"][:, np.searchsorted(f["r"], z["r"][k])]
    for tr, te in zip(z["train"][s][:, k], test, strict=True):
        if not te.any():
            continue
        mat = intercept(design(controls[tr], np.ones(tr.sum(), bool)))
        target = frame.win.to_numpy(float)[tr]
        pred = expit(mat @ fit(mat, target, 180))
        weight = pred * (1 - pred)
        reg = np.eye(mat.shape[1]) * 180
        reg[0, 0] = 0
        lhs = mat.T @ (weight[:, None] * mat) + reg
        residual = obs[tr] - mat @ np.linalg.solve(lhs, mat.T @ (weight[:, None] * obs[tr]))
        beta = np.linalg.solve(residual.T @ (weight[:, None] * residual) + np.eye(4) * 40, residual.T @ (target - pred))
        price[te[sel]] = beta
    score = {"chain": baseline}
    for key in ["direct", "timed_static", "twin", "timed_danger"]:
        change = (held("timed") - held(key)) * price
        score[key + "_contrast"] = expit(logit(baseline) + 0.5 * change.sum(1))
        if key == "direct":
            score["personal"] = expit(logit(baseline) + 0.5 * change[:, 2:].sum(1))
    shift = (held("commit") - held("integrate")) * price
    score["commit"] = expit(logit(baseline) + 0.5 * shift.sum(1))
    f = frame.iloc[sel].reset_index(drop=True)
    tests = [("chain", name) for name in score if name != "chain"]
    evaluate(rows, s, "kill", "dropped", f, f.win.to_numpy(float), score, tests, np.ones(len(f)))


def main():
    from orchidvalue16 import observed, panel, predictors

    z = read()
    raw, x = predictors(z)
    obs, loss, shot = observed(z)
    _, z["dead"], _ = deaths(z)
    frame, k, geom, rec, y, wait = sample(z)
    g = inputs(z, k, geom, rec)
    rows = []
    for s in ["strict", "teams", "maps", "extra"]:
        sel, output = run(z, k, g, y, s, wait)
        metrics(rows, z, k, g, y, wait, frame, rec, sel, output, s)
        ix, bank, _ = panel(z, obs, loss, shot, raw, x, s)
        winner(rows, z, k, g, y, sel, output, s, x, ix, bank["chain"])
    pd.DataFrame(rows).to_csv(OUT / "variscitevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
