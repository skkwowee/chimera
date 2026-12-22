"""Anglesite, development only. Can a forecast of the eventual retake
explain conversion from Orpiment's +16 wound reading?

Near plant means within 20 s. The first opportunities are picked before
conditioning on near plants. Measurements of manpower at plant and 5 s
later (capped by round end) are training targets or retrospective scores
only. No actual plant time, survivor or loss enters a held prediction.
Average every hypothetical casualty state over the same forecast of
plant and near losses. Keep the no-plant branch and the outer blend fixed.
The joint Brier sums six classes (no near plant or one of five survivor
gaps for T, capped at +/-2). Conditional analyses normalize by predicted
plant probability before restricting scores to the clocks with a plant.
The table estimates transitions from the forecast short-term gap. Tempo
conditions on current C4 proximity and active C4 selection recorded at
the hit. The retrospective rows report one realized plant per round.
Fixed-forecast uncertainty resamples series. No reserves or player advice.
"""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from orpimentbank16 import OUT, read
from orpimentfeatures16 import board
from orpimentscore16 import CARGO, PRICE, REACH, gather
from rhodonitecue16 import development, expit, groups, logistic
from tidetail16 import intervals

FILE = OUT / "anglesitecue.csv"
LEVELS = np.arange(-2, 3)
MATERIAL = [0, 5, 6, 8, 9, 15, 16, 17, 19, 21, 23, 25, 27, 29, 31]
SITE = [34, 39, 40, 41, 42, 47, 50, 52, 53, 55]


def targets(z):
    # Label-only replay join on the ordered slot that died.
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    dead = e[(e[:, 5] == 1) & (e[:, 3] >= 0)]
    key = dead[:, 0] * 10 + dead[:, 3]
    assert len(np.unique(key)) == len(key)
    order = np.argsort(key)
    want = z["r"][:, None] * 10 + np.arange(10)
    idx = order[np.searchsorted(key[order], want).clip(max=len(key) - 1)]
    lag = np.where(key[idx] == want, dead[idx, 1] - z["tick"][:, None], 999999)
    np.testing.assert_array_equal(lag > 0, z["live"])
    np.testing.assert_array_equal(z["plant"] <= 1280, z["case"] == 0)
    states = {}
    for name, t in [("plant", 0), ("retake", 320)]:
        at = np.minimum(z["plant"] + t, z["last"])[:, None]
        live = lag > at
        gap = live[:, :5].sum(1) - live[:, 5:].sum(1)
        states[name] = gap.clip(-2, 2)
    return states


def reactions(z, kind):
    """Compute directed threat and teammate cover per possible survivor
    assignment. Fractional remaining slots approximate non-duelist deaths.
    Aim clearance, a ready weapon and nearby sound bearings are demo proxies.
    Teammate rotation reassigns hearing while holding team totals fixed.
    """
    cur = z["cur"]
    live = z["live"]
    row = np.arange(len(cur))[:, None]
    slot = np.arange(10)
    enemy = (slot[:, None] // 5 != slot // 5) & live[:, :, None] & live[:, None, :]
    ready = (cur[:, :, 8] > 0) & (cur[:, :, 9] == 0) & (cur[:, :, 14] <= 0)
    recent = np.exp(-z["since"] / 8)
    lock = np.exp(-z["aim"] / 12) * z["seen"] * enemy
    armed = lock * ready[:, :, None]
    # Potential refrag. A second teammate has a ready line on the attacker
    # who threatens this target. A two-way duel alone contributes nothing.
    w = z["remain"]
    fire = w @ armed
    pressure = w @ lock
    overlap = w**2 @ armed**2
    cross = (fire**2 - overlap).clip(0)
    # remove the threatened player's own outgoing line, including fractional slots
    own = (w @ (armed * armed.transpose(0, 2, 1))) * w
    trade = (fire * w) @ armed - own
    signs = np.where(slot < 5, 1.0, -1.0)
    mass = w * signs

    def side(a):
        return (a * mass).sum(-1)

    features = [
        side(pressure),
        side(fire),
        side(cross),
        side(trade),
        side(fire * recent[:, None]),
        side(fire * (cur[:, None, :, 5] < 35)),
    ]
    if kind != "mute":
        q = z["reports"]
        if kind == "wrong_ear":
            q = q[row, rotate(live)]
        for stream in range(2):
            # recent enemy steps or gunfire after excluding nearby friendlies
            ch = q[:, :, stream]
            align = ch[..., 2].max(-1)
            turn = ch[..., 4].max(-1)
            features.extend(
                [side(align[:, None]), side(turn[:, None]), side(fire * align[:, None]), side(fire * turn[:, None])]
            )
    return np.stack(features, -1).astype("f")


def design(z):
    base = board(z, "race")
    yield "material", base[:, :, MATERIAL]
    yield "site", base[:, :, MATERIAL + SITE]
    for k in ("back", "shift", "mirror", "wrong"):
        yield k, board(z, k)[:, :, MATERIAL + SITE]
    for k in ("mute", "wrong_ear", "response"):
        yield k, np.concatenate([base[:, :, MATERIAL + SITE], reactions(z, k)], -1)


def laws(z, s):
    pa = gather(PRICE, z, s)
    reach = gather(REACH, z, s)
    with np.load(CARGO) as c:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(c[k], z[k])
        plant = (reach["full_plant"] + reach["direct_plant"] + c[s]) / 3
    mass = plant * z[s]
    p = mass.sum(1)
    assert (p > 0).all() and (p <= 1 + 1e-6).all()
    rest = ((1 - plant) * z[s] * pa["no"]).sum(1)
    prior = (pa["yes"] * mass).sum(1) / p
    return mass / p[:, None], p, rest, prior, pa["old"]


def ordered(x, v, y, labels):
    # Fit four survival cutpoints for the capped T-CT differential. Sort
    # crossing predictions before differencing, giving proper probabilities.
    margins = labels[:, None] >= LEVELS[1:]
    coef = np.stack([logistic(x, col, penalty=100) for col in margins.T], 1)
    shape = (*v.shape[:2], 1)
    p = np.sort(expit(v @ coef), axis=2)[:, :, ::-1]
    law = -np.diff(np.concatenate([np.ones(shape), p, np.zeros(shape)], 2), axis=2)
    # Win conditional on the training label. Price all five outcomes held.
    obs = np.c_[2 * LEVELS, 2 * np.eye(5)]
    beta = logistic(np.c_[x, obs[labels + 2]], y, penalty=100)
    price = expit((v @ beta[:-6])[:, :, None] + obs @ beta[-6:])
    return (law * price).sum(2), law


def fit(z, cv, weights, states, kind, X):
    n = len(z["r"])
    plant = z["case"] == 0
    pred = {"direct": np.zeros(n)}
    law = {}
    if kind in ("material", "site", "response", "mute", "wrong_ear"):
        for k in states:
            pred[k] = np.zeros(n)
            law[k] = np.zeros((n, 5))
    assert np.isfinite(X).all()
    for train, test in zip(*cv, strict=True):
        a = np.flatnonzero(train & plant)
        b = np.flatnonzero(test)
        x = X[a, z["truth"][a]].astype(float)
        m = x.mean(0)
        sd = x.std(0).clip(0.025)
        v = X[b]
        x = np.c_[np.ones(len(a)), ((x - m) / sd).clip(-5, 5)]
        v = np.concatenate([np.ones((*v.shape[:2], 1)), ((v - m) / sd).clip(-5, 5)], 2)
        y = z["win"][a]
        pred["direct"][b] = (weights[b] * expit(v @ logistic(x, y, penalty=100))).sum(1)
        for k in law:
            yes, q = ordered(x, v, y, states[k][a])
            pred[k][b] = (weights[b] * yes).sum(1)
            law[k][b] = (weights[b, :, None] * q).sum(1)
    for q in law.values():
        np.testing.assert_allclose(q.sum(1), 1)
        assert q.min() >= 0
    return pred, law


def cells(z):
    # Reach is retained C4 mass times exp(-current site distance / 350).
    # "Selected" means active weapon at impact, not a plant animation.
    x = board(z, "race")
    gap = x[:, :, 8].round().clip(-3, 3).astype(int) + 3
    near = (x[:, :, 36] > 0.5).astype(int)
    selected = (x[:, :, 33] > 0.5).astype(int)
    wrong = board(z, "wrong")
    peer = (wrong[:, :, 36] > 0.5).astype(int) + (wrong[:, :, 33] > 0.5)
    phase = (x[:, :, 0] < 20).astype(int) + (x[:, :, 0] < 8)
    return gap, dict(tempo=near + selected, selected=selected, near=near, peer=peer, phase=phase)


def kernel(z, cv, weights, states, features):
    """Estimate conversion by a transition table, preserving the atom
    at unchanged manpower. Tempo adds C4 proximity and selection.
    Shrink each cell by 24 training clocks toward the simpler table.
    Initial balance is a short-horizon hypothetical, which may itself
    extend past an early plant. These are associations, not hazards.
    """
    gap, bins = features
    n = len(gap)
    cell = {k: gap * 3 + v for k, v in bins.items()}
    pred = {k + "_" + t: np.zeros(n) for k in ("count", "tempo") for t in ("direct", *states)}
    law = {t: {k: np.zeros((n, 5)) for k in ("count", *bins)} for t in states}
    for train, test in zip(*cv, strict=True):
        a = np.flatnonzero(train & (z["case"] == 0))
        b = np.flatnonzero(test)
        branch = z["truth"][a]
        y = z["win"][a].astype(float)
        obs = np.column_stack([y] + [np.eye(5)[g[a] + 2] for g in states.values()])
        root = np.eye(7)[gap[a, branch]]
        avg = (root.T @ obs + obs.mean(0)) / (root.sum(0)[:, None] + 1)
        tables = {"count": avg[gap[b]]}
        for name, ix in cell.items():
            mid = np.eye(21)[ix[a, branch]]
            local = (mid.T @ obs + 24 * avg.repeat(3, axis=0)) / (mid.sum(0)[:, None] + 24)
            tables[name] = local[ix[b]]
        for name, p in tables.items():
            w = (weights[b, :, None] * p).sum(1)
            direct = name + "_direct"
            if direct in pred:
                pred[direct][b] = w[:, 0]
            for j, t in enumerate(states):
                col = slice(1 + 5 * j, 6 + 5 * j)
                if direct in pred:
                    bal = obs[:, col]
                    price = (bal.T @ y + 0.5) / (bal.sum(0) + 1)
                    pred[name + "_" + t][b] = w[:, col] @ price
                law[t][name][b] = w[:, col]
    for m in law.values():
        for q in m.values():
            np.testing.assert_allclose(q.sum(1), 1)
            assert q.min() >= 0
    return pred, law


def score(rows, z, frame, s, task, truth, bank, contrasts, conditional=False):
    names = list(bank)
    assert np.isfinite(list(bank.values())).all()
    costs = np.stack([((q - truth) ** 2).reshape(len(q), -1).sum(1) for q in bank.values()], 1)
    first = np.unique(z["r"], return_index=True)[1]
    for scope, idx in [("all", np.arange(len(costs))), ("first", first)]:
        if conditional:
            idx = idx[z["case"][idx] == 0]
        avg = costs[idx].mean(0)
        a, b = np.array([[names.index(ref), names.index(model)] for ref, model in contrasts]).T
        unc = intervals(frame.iloc[idx], np.ones(len(idx)), costs[idx][:, a] - costs[idx][:, b])
        for i, (ref, model) in enumerate(contrasts):
            q = bank[model][idx]
            rows.append(
                dict(
                    split=s,
                    scope=scope,
                    target=task,
                    clocks=len(idx),
                    rounds=len(np.unique(z["r"][idx])),
                    ref=ref,
                    model=model,
                    base=avg[a[i]],
                    brier=avg[b[i]],
                    gain=avg[a[i]] - avg[b[i]],
                    mean_pred=q.mean() if q.ndim == 1 else np.nan,
                    rate=truth[idx].mean() if q.ndim == 1 else np.nan,
                    **{k: x[i] for k, x in unc.items()},
                )
            )


def calls(rows, z, frame, s, p, bank, gap):
    # Spectator only. Count first crossings. Missed plants count as false.
    advantage = gap is not None
    if advantage:
        task = "plant_and_T_ahead"
        truth = (z["case"] == 0) & (gap > 0)
        forecasts = {k: p * bank[k][:, 3:].sum(1) for k in ("count", "tempo", "site", "peer")}
        levels = (0.5, 0.7)
        example = ("tempo", 0.7)
    else:
        task = "plant_and_CT_win"
        truth = (z["case"] == 0) & ~z["win"]
        forecasts = {
            k: p * (1 - bank[k]) for k in ("pooled", "material_direct", "site_direct", "site_retake", "response_retake")
        }
        levels = (0.20, 0.30)
        example = ("site_retake", 0.2)
    positive = len(np.unique(z["r"][truth]))
    for k, q in forecasts.items():
        for threshold in levels:
            hit = np.flatnonzero(q >= threshold)
            ix = hit[np.unique(z["r"][hit], return_index=True)[1]]
            if not len(ix):
                continue
            good = ix[truth[ix]]
            lead = z["plant"][good] / 64
            rows.append(
                dict(
                    split=s,
                    scope="first_call",
                    target=task,
                    clocks=len(ix),
                    rounds=len(ix),
                    model=k,
                    threshold=threshold,
                    rate=truth[ix].mean(),
                    mean_pred=q[ix].mean(),
                    alerts=len(ix),
                    correct=len(good),
                    miss_plant=(z["case"][ix] != 0).sum(),
                    false=len(ix) - len(good),
                    positive=positive,
                    recall=len(good) / positive,
                    coverage=len(ix) / len(np.unique(z["r"])),
                    median_lead_s=np.median(lead) if len(lead) else np.nan,
                    T_win_rate=z["win"][ix].mean(),
                )
            )
            if s == "strict" and (k, threshold) == example:
                for ok in (True, False):
                    ii = ix[truth[ix] == ok]
                    if len(ii):
                        j = ii[q[ii].argmax()]
                        print(
                            task,
                            frame.iloc[j].demo,
                            frame.iloc[j]["round"],
                            z["tick"][j],
                            f"forecast={q[j]:.3f}",
                            z["plant"][j] / 64,
                            "balance",
                            gap[j] if advantage and z["case"][j] == 0 else None,
                            "T win",
                            z["win"][j],
                        )


def describe(rows, z, states):
    # Label-only explanation, one vote per round with a qualifying plant.
    use = np.flatnonzero(z["case"] == 0)
    _, ix, inv = np.unique(z["r"][use], return_index=True, return_inverse=True)
    once = use[ix]
    for name, values in states.items():
        np.testing.assert_array_equal(values[use], values[once[inv]])
        for gap in LEVELS:
            sample = once[values[once] == gap]
            rows.append(
                dict(
                    split="descriptive",
                    scope="one_plant",
                    target="T_win_at_" + name + "_gap",
                    rounds=len(sample),
                    gap=gap,
                    rate=z["win"][sample].mean(),
                    T_wins=z["win"][sample].sum(),
                )
            )


def run():
    z = read()
    rr = z["r"]
    assert len(rr) == 7201
    assert np.all((np.diff(rr) != 0) | (np.diff(z["tick"]) >= 0))
    frame_all = development()[0]
    frame = frame_all.iloc[rr].reset_index(drop=True)
    states = targets(z)
    rows = []
    describe(rows, z, states)
    masks = dict(groups(frame_all, dict(r=rr, frame=frame)))
    weights = {k: laws(z, k) for k in masks}
    price = {k: dict(pooled=weights[k][3]) for k in masks}
    distrib = {k: {task: {} for task in states} for k in masks}
    base = cells(z)
    for s, cv in masks.items():
        pred, law = kernel(z, cv, weights[s][0], states, base)
        price[s].update(pred)
        for t, v in law.items():
            distrib[s][t].update(v)
    for kind, X in design(z):
        for s, cv in masks.items():
            pred, law = fit(z, cv, weights[s][0], states, kind, X)
            for k, q in pred.items():
                price[s][kind + "_" + k] = q
            for task, v in law.items():
                distrib[s][task][kind] = v
        print("fit", kind, flush=True)
    for s in masks:
        _, p, rest, _, old = weights[s]
        bank = price[s]
        pairs = [("pooled", k) for k in bank if k != "pooled"]
        pairs.extend(
            [
                ("material_direct", "site_direct"),
                ("site_direct", "response_direct"),
                ("site_retake", "response_retake"),
                ("site_direct", "site_plant"),
                ("site_direct", "site_retake"),
                ("response_direct", "response_retake"),
                ("response_direct", "response_plant"),
                ("mute_retake", "response_retake"),
                ("wrong_ear_retake", "response_retake"),
            ]
        )
        pairs.extend((k + "_direct", "site_direct") for k in ("shift", "back", "wrong", "mirror"))
        for k in ("count", "tempo"):
            pairs.extend([(k + "_direct", k + "_plant"), (k + "_direct", k + "_retake")])
        for task, m in distrib[s].items():
            y = np.eye(5)[states[task] + 2]
            contrasts = [
                ("material", "count"),
                ("material", "tempo"),
                ("count", "tempo"),
                ("material", "site"),
                ("material", "response"),
                ("site", "response"),
                ("mute", "response"),
                ("wrong_ear", "response"),
            ]
            contrasts.extend((k, "tempo") for k in ("near", "peer", "selected", "phase", "site"))
            score(rows, z, frame, s, task + "_balance", y, m, contrasts, True)
            # Joint categories score the forecast at every wound, including
            # all those where the supposed plant never materialized.
            event = z["case"] == 0
            joint = np.column_stack([~event, y * event[:, None]])
            prospective = {k: np.column_stack([1 - p, q * p[:, None]]) for k, q in m.items()}
            score(rows, z, frame, s, task + "_joint", joint, prospective, contrasts)
            if task == "plant":
                calls(rows, z, frame, s, p, m, states[task])
                score(
                    rows,
                    z,
                    frame,
                    s,
                    "plant_and_T_ahead",
                    event & (states[task] > 0),
                    {k: p * q[:, 3:].sum(1) for k, q in m.items()},
                    contrasts,
                )
            score(
                rows,
                z,
                frame,
                s,
                task + "_CT_ahead",
                y[:, :2].sum(1),
                {k: v[:, :2].sum(1) for k, v in m.items()},
                contrasts,
                True,
            )
        plant = z["case"] == 0
        tw = z["win"]
        score(rows, z, frame, s, "conversion", tw.astype(float), bank, pairs, True)
        score(rows, z, frame, s, "plant_and_CT_win", plant & ~tw, {k: p * (1 - q) for k, q in bank.items()}, pairs)
        # Keep other branches fixed so every change comes from conversion.
        full = {k: (old + rest + p * q) / 2 for k, q in bank.items()}
        if s == "strict":
            np.testing.assert_allclose(((full["pooled"] - tw) ** 2).mean(), 0.147100358, atol=1e-8)
        score(
            rows,
            z,
            frame,
            s,
            "round",
            tw.astype(float),
            dict(full, old=old),
            pairs + [("old", "pooled"), ("old", "site_retake")],
        )
        calls(rows, z, frame, s, p, bank, None)
    out = pd.DataFrame(rows)
    out.to_csv(FILE, index=False, float_format="%.9f")
    show = out[
        (out.scope == "all")
        & (out.ref == "pooled")
        & out.model.isin(["site_retake", "response_direct", "response_retake"])
        & out.target.isin(["conversion", "round"])
    ]
    transition = out[
        (out.scope == "all")
        & (out.ref == "count")
        & (out.model == "tempo")
        & out.target.isin(["plant_joint", "retake_joint"])
    ]
    print(
        pd.concat([transition, show])[
            ["split", "target", "model", "base", "brier", "gain", "series_low", "series_high"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    run()
