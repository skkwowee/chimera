"""Five seconds from regular development snapshots. All-cause T and CT losses.

Round end absorbs remaining time. Grouped strict refits always remove
both teams, event and map. No deaths at the cutoff count. Responses use
observed count branches only on training examples and sum over predicted
branches at test. Results are exploratory under a fixed-forecast cluster
bootstrap. Closely spaced and same-round clocks share outcomes.

Direct forecasts see roster and objective, plus pooled pressure, movement,
fire, steps, aim, equipment and approximate sight. One continuation model
asks whether each side loses player k+1 after losing k. Compare independent
counts with a second model conditioned on the opposing count. Average both
orderings. A product of these new marginals removes conditional dependence while
leaving each team's count probabilities unchanged. Volley trajectories are available preplant only.
Project the first two opposing firearm deaths onto count pairs, then fit a
residual hazard for other deaths within the same five seconds, for each
possible trajectory. This model treats losses on the two sides beyond the
gun pair as conditionally independent. No actual gun event is needed at
inference. Blind changes the allocation of the first two gun losses
at fixed 0/1/2 hazard. Reuse recycles first-kill probabilities for the
second loss. The first two firearm deaths need not precede deaths from other
causes, so the extra count does not imply a later event.
"""

import numpy as np
import pandas as pd
from commitjoint16 import fitlog
from commitstrict16 import compare
from competition16 import degrees
from exactbridge16 import partners
from history16 import DEST, OUT, development
from leanforce16 import models
from order16 import weights
from perception16 import channels
from scipy.special import expit
from volleygrid16 import read
from volleyjoint16 import encode

K = np.arange(6)
T, C = np.indices((6, 6))
SLOTS = T + C
NET = C - T
STRATA = np.array([[0, 0], [1, 0], [0, 1], [2, 0], [1, 1], [0, 2]])
# Class IDs from volleyjoint16. Odd singles and sweeps are T kills.
COLLAPSE = np.eye(6)[[0, 2, 1, 5, 3, 5, 3, 4, 4, 4, 4]]


def context(d, h):
    n = len(d)
    x = h[:, -1]
    live = x[:, :, 5] > 0
    clock = d.seconds.to_numpy() / 100
    bomb = np.load(DEST / "clock_local.npy")
    plants = bomb[:, 0] / 40
    pre = ~x[:, :, 13].any(1)
    np.testing.assert_array_equal(~pre, (bomb[:, 1:] != 0).any(1))
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1]
    dist = np.linalg.norm(x[:, :, :3] - bomb[:, None, 1:], axis=2)
    after = np.exp(-dist / 800) * (~pre[:, None])
    near = np.exp(-np.linalg.norm(x[:, :, None, :3] - x[:, None, :, :3], axis=3) / 950)
    foe = (np.arange(10)[:, None] // 5 != np.arange(10) // 5) & live[:, None] & live[:, :, None]
    near *= foe
    vel = np.linalg.norm(x[:, :, :3] - h[:, -2, :, :3], axis=2) / 125
    ready = np.load(OUT / "readystate-local.npy", mmap_mode="r")[:, -1]
    loaded = (ready[..., 0] >= 4) & (ready[..., 1] > 0) & (ready[..., 2] == 0)
    sight = channels(h, True)["unimpaired"][:, -1] & foe
    angle = degrees(x)
    aim = np.exp(-angle / 16)
    risk = (0.15 + 0.85 * aim) * (0.3 + 0.7 * loaded[:, :, None]) * sight
    step = np.load(OUT / "demosound-local.npz")["events"][:, -2:, :, 1, 0].any(1)
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -2:].any(1)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -2:].any(1)

    def total(z):
        return (z * live).reshape(n, 2, 5).sum(2)

    def peak(z):
        return (z * live).reshape(n, 2, 5).max(2)

    def strongest(z):
        return z.reshape(n, 2, 50).max(2)

    count = total(live)
    assert count.min() > 0
    team = np.stack(
        [count, total(x[:, :, 5]) / 100, total(x[:, :, 6]) / 100, total(x[:, :, 7]) / 5000, count == 1, peak(after)],
        axis=2,
    )
    geo = np.stack(
        [
            total(loaded),
            total(vel),
            total(step),
            total(fire),
            total(hit.any(1)),
            peak(vel),
            peak(near.max(2) * vel),
            strongest(aim * near),
            strongest(risk),
            strongest(near * aim * loaded[:, :, None]),
            peak(risk.sum(2)),
            peak((1 - x[:, :, 5] / 100) * risk.max(1)),
        ],
        axis=2,
    )
    front = near[:, :5, 5:]
    pressure = np.c_[
        front.sum((1, 2)) * 0.25,
        front.max((1, 2)),
        sight.any((1, 2)),
        risk.sum((1, 2)),
        (risk * risk.transpose(0, 2, 1)).max((1, 2)),
        hit.any((1, 2)),
    ]
    phase = np.c_[clock, ~pre, plants, plants**3, obs[:, 5:, 3].any(1), np.exp(-np.maximum(1.15 - clock, 0) * 4) * pre]
    small = np.c_[phase, team.reshape(n, -1), count * (~pre[:, None]), (count[:, 0] - count[:, 1]) * 4 / count.sum(1)]
    common = np.c_[phase, pressure]
    role = np.concatenate([team, geo], axis=2)
    side = np.concatenate(
        [
            np.broadcast_to(common[:, None], (n, 2, len(common[0]))),
            role,
            role[:, ::-1],
            np.broadcast_to(np.arange(2)[None, :, None], (n, 2, 1)),
        ],
        axis=2,
    )
    rich = np.c_[small, pressure, geo.reshape(n, -1), plants[:, None] * team[:, :, 5]]
    assert np.isfinite(side).all()
    return pre, count, small, rich, side


def data():
    d, h, _, _ = development()
    assert len(d) == 29258
    pre, count, small, rich, x = context(d, h)
    when = np.load(OUT / "outcomes-local.npz")["when"]
    assert (when >= 0).all() and when.max() <= 320
    assert not ((when > 0) & (h[:, -1, :, 5] <= 0)).any()
    losses = (when > 0).reshape(-1, 2, 5).sum(2)
    valid, state, book, _ = models(d, h)
    np.testing.assert_array_equal(pre, valid)
    line = np.c_[state, book["count"], book["skilled"][:, 0]]
    g = read()
    r = np.flatnonzero(pre)
    np.testing.assert_array_equal(g["r"], r)
    # A tied order never changes the unordered side counts.
    o = encode(g)[0] @ COLLAPSE
    np.testing.assert_array_equal(o, o.astype(int))
    initial = np.zeros_like(losses)
    initial[r] = o @ STRATA
    assert (initial <= losses).all()
    with np.load(OUT / "volleyjoint-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        p = f["full"] @ COLLAPSE
        replay = f["reuse"] @ COLLAPSE
    replay /= replay.sum(1, keepdims=True)
    p = p / p.sum(1, keepdims=True)
    np.testing.assert_allclose(p[:, :3], replay[:, :3], atol=1e-6)
    assert (p[~(count[r, None] >= STRATA).all(2)] < 1e-6).all()
    old = {}
    with np.load(OUT / "volleyvalue-strict-local.npz") as f:
        np.testing.assert_array_equal(f["r"], r)
        old = {k: f[k] for k in ("direct", "base", "wider", "named", "full")}
    m = np.bincount(initial.sum(1))
    print(len(r), m, np.bincount(losses.sum(1)), x.shape, flush=True)
    return d, dict(
        pre=pre,
        count=count,
        small=small,
        rich=rich,
        x=x,
        loss=losses,
        initial=initial,
        mass=p,
        replay=replay,
        old=old,
        line=line,
        win=d.win.to_numpy(int),
    )


def product(p):
    return p[:, 0, :, None] * p[:, 1, None, :]


def ladder(z, kind):
    # Pool continuation rows for both teams. A team is at risk of
    # loss k+1 only if it has k losses and more than k live at cutoff.
    count = z["count"]
    lost = z["loss"]
    entry = z["initial"] if kind == "extra" else np.zeros_like(lost)
    possible = count[..., None] > K[:5]
    use = possible & (lost[..., None] >= K[:5]) & (K[:5] >= entry[..., None])
    if kind == "extra":
        use &= z["pre"][:, None, None]
    r, s, k = np.where(use)
    x = z["x"]
    features = [x[r, s], 3 * np.eye(5)[k], count[r, s] - k == 1]
    if kind == "joint":
        other = lost[r, 1 - s]
        option = np.c_[3 * np.eye(6), K]
        features.append(option[other])
    if kind == "extra":
        start = entry[r, s]
        opposing = entry[r, 1 - s]
        option = np.c_[3 * np.eye(3)[STRATA[:, 0]], 3 * np.eye(3)[STRATA[:, 1]], STRATA.sum(1) == 2]
        place = 6 * start + opposing
        features.append(option[(place[:, None] == (STRATA @ [6, 1])).argmax(1)])
    design = np.column_stack(features)
    y = lost[r, s] > k

    def predict(tr, te):
        a = tr[r]
        model = fitlog(design[a], y[a], 0.06)
        beta = model.coef_[0]
        width = x.shape[-1]
        common = x[te] @ beta[:width] + model.intercept_[0]
        levels = 3 * beta[width : width + 5] + (count[te, :, None] - K[:5] == 1) * beta[width + 5]
        logits = common[:, :, None, None] + levels[:, :, None, :]
        if kind != "independent":
            logits = logits + (option @ beta[width + 6 :])[None, None, :, None]
        hazard = expit(logits) * possible[te, :, None, :]
        if kind == "extra":
            shift = STRATA[:, 0]
            hazard = np.where(K[:5][None, :] < shift[:, None], 1, hazard)
        reach = np.cumprod(hazard, axis=-1)
        return np.concatenate([1 - reach[..., :1], reach[..., :-1] - reach[..., 1:], reach[..., -1:]], axis=-1)

    return predict


def model(z):
    return {key: ladder(z, key) for key in ("independent", "joint", "extra")}


def counts(z, fn, tr, te):
    independent = fn["independent"](tr, te)[:, :, 0]
    cond = fn["joint"](tr, te)
    # Averages two normalized factorizations, enumerating all opponent losses.
    a = independent[:, 0, :, None] * cond[:, 1]
    b = independent[:, 1, None, :] * cond[:, 0].transpose(0, 2, 1)
    coupled = 0.5 * (a + b)
    pool = product(np.stack([coupled.sum(2), coupled.sum(1)], axis=1))
    out = dict(independent=product(independent), coupled=coupled, remixed=pool)
    m = z["pre"][te]
    extra = fn["extra"](tr, te & z["pre"])
    mass = z["mass"][te[z["pre"]]]
    reorder = [0, 2, 1, 5, 4, 3]
    tails = extra[:, 0, :, :, None] * extra[:, 1, reorder, None, :]
    # Keep volley incidence (0/1/2), replace the allocation of those
    # casualties by the independent all-cause forecast given that total.
    pooled = out["independent"][m][:, STRATA[:, 0], STRATA[:, 1]]
    equal = STRATA.sum(1)[None] == STRATA.sum(1)[:, None]
    blind = pooled * ((mass @ equal) / (pooled @ equal).clip(min=1e-100))

    def mix(v):
        return (v[:, :, None, None] * tails).sum(1)

    replay = z["replay"][te[z["pre"]]]
    raw = np.zeros((len(mass), 6, 6))
    raw[:, STRATA[:, 0], STRATA[:, 1]] = mass
    for key, v in (("volley", raw), ("extended", mix(mass)), ("blind", mix(blind)), ("reuse", mix(replay))):
        p = coupled.copy()
        p[m] = v
        out[key] = p
    for p in out.values():
        np.testing.assert_allclose(p.sum((1, 2)), 1, atol=1e-8)
        assert (p >= 0).all()
        invalid = (z["count"][te, 0, None, None] < T) | (z["count"][te, 1, None, None] < C)
        assert p[invalid].max(initial=0) < 1.0e-6
    return out


def score_control(z, tr, te):
    delta = z["loss"][:, 1] - z["loss"][:, 0]
    y = z["win"]

    def binary(x, label, a, b):
        return fitlog(x[a], label[a]).predict_proba(x[b])[:, 1]

    out = {}
    for k in ("small", "rich"):
        matrix = z[k]
        change = binary(matrix, delta != 0, tr, te)
        pos = binary(matrix, delta > 0, tr & (delta != 0), te)
        out["swing_" + k] = np.c_[change * (1 - pos), 1 - change, change * pos]
        out["win_" + k] = binary(matrix, y, tr, te)
    out["many_rich"] = binary(z["rich"], z["loss"].sum(1) >= 3, tr, te)
    return out


def branch_fields(c, t_loss, ct_loss):
    t = c[..., 0] - t_loss
    ct = c[..., 1] - ct_loss
    return np.stack(
        np.broadcast_arrays(
            t_loss,
            ct_loss,
            (t - ct) * 4 / (t + ct).clip(min=1),
            3 * (t <= 0),
            3 * (ct <= 0),
            (t_loss + ct_loss > 0) * 1.5,
            (ct_loss > 0) & (t_loss > 0),
        ),
        axis=-1,
    )


def win_grid(z, tr, te):
    # As in volleyvalue: use pressure and current resources on
    # preplant clocks. Fit postplant separately with plant age and CT
    # objective access. Do not supply realized counts at a test clock.
    grid = np.zeros((te.sum(), 6, 6))
    direct = np.zeros(te.sum())
    seen = z["loss"]
    outcomes = branch_fields(z["count"], seen[:, 0], seen[:, 1])
    for m, x in ((z["pre"], z["line"]), (~z["pre"], z["rich"])):
        a, b = m & tr, m & te
        if not b.any():
            continue
        y = z["win"][a]
        fit = fitlog(np.c_[x[a], outcomes[a]], y)
        beta = fit.coef_[0]
        width = x.shape[1]
        eta = x[b] @ beta[:width] + fit.intercept_[0]
        options = branch_fields(z["count"][b, None, None], T, C)
        grid[m[te]] = expit(eta[:, None, None] + options @ beta[width:])
        if m is z["pre"]:
            direct[m[te]] = z["old"]["base"][te[m]]
        else:
            direct[m[te]] = fitlog(x[a], y).predict_proba(x[b])[:, 1]
    assert (direct > 0).all()
    return grid, direct


def fit(d, z):
    r = np.arange(len(d))
    fn = model(z)
    seen = np.zeros(len(d), bool)
    bank = {}
    for k, (tr, te) in enumerate(partners(d, r, 0, "both", True)):
        assert not seen[te].any()
        seen[te] = True
        local = counts(z, fn, tr, te)
        local.update(score_control(z, tr, te))
        local["grid"], local["win_direct"] = win_grid(z, tr, te)
        for key, p in local.items():
            if key not in bank:
                bank[key] = np.empty((len(r), *p.shape[1:]))
            bank[key][te] = p
        if k % 20 == 0:
            print(k, seen.sum(), flush=True)
    assert seen.all()
    for k in ("volley", "extended", "blind", "reuse"):
        np.testing.assert_array_equal(bank[k][~z["pre"]], bank["coupled"][~z["pre"]])
    for k in ("independent", "coupled", "remixed", "volley", "extended", "blind", "reuse"):
        bank["win_" + k] = (bank["grid"] * bank[k]).sum((1, 2))
    tmp = OUT / "strandcount-making-local.npz"
    np.savez_compressed(tmp, r=r, pre=z["pre"], **bank)
    tmp.replace(OUT / "strandcount-local.npz")
    return bank


def metrics(d, z, bank):
    # Use benchmark weights within group (series, round, snapshot)
    # and report an unweighted snapshot sensitivity. Count difference
    # has the same categorical score as the future survivor difference,
    # since the current roster is known exactly. Swing is change to
    # this balance: negative, zero, positive for T.
    rows = []
    y = z["win"]
    truth = np.eye(36)[z["loss"] @ [6, 1]].reshape(-1, 6, 6)
    table = {k: bank[k] for k in ("independent", "coupled", "remixed", "volley", "extended", "blind", "reuse")}
    win = {k: v for k, v in bank.items() if k.startswith("win_")}
    for k, v in z["old"].items():
        q = bank["win_direct"].copy()
        q[z["pre"]] = v
        win["old_" + k] = q

    def scores(p):
        return dict(
            joint=p.reshape(-1, 36),
            net=p.reshape(-1, 36) @ np.eye(11)[NET.ravel() + 5],
            swing=p.reshape(-1, 36) @ np.eye(3)[np.sign(NET).ravel() + 1],
            many=p[:, SLOTS >= 3].sum(1),
            both=p[:, 1:, 1:].sum((1, 2)),
            signed=(p * NET).sum((1, 2)),
        )

    target = scores(truth)
    target["win"] = y
    values = {task: {} for task in target}
    for key, p in table.items():
        for task, v in scores(p).items():
            values[task][key] = v
    for k in ("small", "rich"):
        values["swing"][k] = bank["swing_" + k]
    values["many"]["rich"] = bank["many_rich"]
    values["win"] = win

    def loss(p, y):
        a = (p - y) ** 2
        return a.sum(1) if a.ndim > 1 else a

    cost = {k: {model: loss(v, target[k]) for model, v in q.items()} for k, q in values.items()}
    for scope, m in dict(all=y >= 0, windows=y >= 0, pre=z["pre"], post=~z["pre"]).items():
        frame = d[m]
        w = np.ones(len(frame)) / len(frame) if scope == "windows" else weights(frame)

        def report(task, key, ref, m=m, w=w, scope=scope, frame=frame):
            a = cost[task][ref][m]
            b = cost[task][key][m]
            row = dict(
                scope=scope,
                n=len(frame),
                task=task,
                model=key,
                reference=ref,
                base=w @ a,
                score=w @ b,
                gain=w @ (a - b),
                **compare(frame, a - b, w),
            )
            if target[task].ndim == 1:
                row.update(observed=w @ target[task][m], prior=w @ values[task][ref][m], mean=w @ values[task][key][m])
            rows.append(row)

        best = "coupled" if scope == "post" else "extended"
        tests = [("coupled", "independent"), ("coupled", "remixed")]
        if scope != "post":
            tests.extend(
                [
                    ("extended", "volley"),
                    ("extended", "independent"),
                    ("extended", "coupled"),
                    ("extended", "blind"),
                    ("extended", "reuse"),
                ]
            )
        for k, ref in tests:
            for task in ("joint", "swing", "net", "many", "both", "signed"):
                report(task, k, ref)
            report("win", "win_" + k, "win_" + ref)
        for k, ref in ((best, "small"), (best, "rich"), ("independent", "rich"), ("rich", "small")):
            report("swing", k, ref)
        report("many", best, "rich")
        for k in ("win_small", "win_rich", "win_direct"):
            report("win", "win_" + best, k)
        report("win", "win_independent", "win_direct")
        if scope == "pre":
            for k in ("old_direct", "old_full", "old_named", "old_wider"):
                report("win", "win_extended", k)
    return pd.DataFrame(rows)


def main():
    d, z = data()
    bank = fit(d, z)
    tab = metrics(d, z, bank)
    tab.to_csv(OUT / "strandcount.csv", index=False, float_format="%.10f")
    show = tab.query(
        "scope in ['all','pre','post'] and task in ['swing','joint','win'] "
        "and model in ['extended','win_extended','win_coupled'] "
        "and reference in ['rich','volley','blind','old_full','win_direct','independent']"
    )
    print(
        show[["scope", "task", "model", "reference", "base", "score", "gain", "series_low", "series_high"]]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
