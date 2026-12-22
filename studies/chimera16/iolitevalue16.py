"""Iolite. T-win odds at the Benitoite quiet-pair read, kill plus 32 ticks.

Primary: first eligible read per round, strict held development. Anchor
a regularized logit on all ordinary development clocks in the allowed
training demos, then update on unique kill clocks in those same demos.
All weights and scaling fit inside the split. Roster, nonlinear man and
gear advantages, phase, route pressure, known plant age, proximity and
remaining defuse slack. Inventory (C4 and kits) was observed 32 ticks
earlier, at the kill. Do not infer later pickups. Bomb marker proxies
the planter's location. Angular geometry comes from Benitoite. These
are spectator estimates and do not reveal what players perceived.

Direct exactly reconstructs the original signed ridge using all side
copies for training. Evaluate one per (round, tick), first eligible side
in original row order. Other estimators train on those unique rows.
Bare omits objective access and aim. Material adds resource terms to
the ordinary prior at the kill. Access also adds objective access.
Current adds aim through the decision. Full adds projected angles.
No_access keeps both angle blocks. Swap reassigns carrier and kits
within live sides in held access terms only. Local refits without
ordinary anchoring. Future deaths only stratify the first reads after
scoring. Fixed-fit paired series bootstrap. Development only.

Secondary diagnostics after initial scores. General omits all
carrier-specific preplant terms, retaining team proximity to either
site and postplant slack. Status restores held/drawn/zone and time
interactions without assigning route pressure to that player.
Supply adds freeze equipment leverage to Current in both the prior
and update. Cycle reassigns freeze equipment to other players within
each team but retains aggregate budgets. Pressure adds first-read interactions with current aim, men, gear,
HP, and clock. Phase omits these first-read aim interactions only.
Mute removes both sets of aim features. Spin and Old substitute a
living teammate's gaze or the same player's kill-time gaze, keeping
walls, smoke, gear, flash and current positions. Refit both controls. First_pre
omits already-planted rounds and Nine keeps only 5v4 or 4v5 reads.
Before35 removes late plant states when a fresh defuse may be
impossible. Confidence intervals do not correct for design search.
"""

import numpy as np
import pandas as pd
from benitoitewin16 import OUT, RAYS, SPLIT, board, masks, saved
from gapfresh16 import rotate
from garnetcue16 import stats
from grovegrid16 import routes
from history16 import development
from inletrole16 import common, fit, intercept
from scipy.special import expit
from ulmusvalue16 import objective


def prepare(z, d, h, u):
    r = z["r"][u]
    n = len(r)
    now = z["pos"][u, 2][np.arange(n)[:, None], z["order"][u]].astype(float)
    time = z["time"][u]
    tick = z["tick"][u]
    alive = now[:, :, 5] > 0
    money = now[:, :, 7] / 4500
    health = now[:, :, 5] / 100
    post = now[:, :, 13].max(1) > 0
    with np.load(OUT / "fuseclock-local.npz") as f:
        plant = np.full(len(d), np.inf)
        pos = np.zeros((len(d), 3))
        plant[f["r"]] = f["tick"]
        pos[f["r"]] = f["bomb"]
    np.testing.assert_array_equal(post, tick >= plant[r])
    age = np.maximum(0, (tick - plant[r]) / 64)
    loc = np.where(post[:, None], pos[r], 0)
    dist = np.linalg.norm(now[:, :, :3] - loc[:, None], axis=2)
    with np.load(OUT / "dahliavalue-items-local.npz") as f:
        lookup = {tuple(k): j for j, k in enumerate(f["kills"])}
        pick = np.array([lookup[k] for k in zip(r, tick - 32, z["initiator"][u], z["fallen"][u], strict=True)])
        items = f["fields"][pick] & alive[:, :, None]
    arena = pd.get_dummies(d["map"]).to_numpy(float)

    def roster(x, seconds, m):
        a, k = common(x, seconds, np.zeros((len(x), 2, 10)), np.zeros((len(x), 10), bool), m)
        return a[:, :k]

    def economy(x, idx):
        start = np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[idx, 0].astype(float)
        hp = x[:, :, 5] / 100.0
        live = hp > 0
        gear = x[:, :, 7] / 4500
        sign = np.where(np.arange(10) < 5, 1.0, -1.0)
        lead = live @ sign

        def role(order):
            buy = start[:, order, 2] / 4500
            rich = start[:, order, 12:16].sum(2) > 0
            delta = (gear - buy) * live
            value = buy @ sign
            return np.c_[
                value,
                rich @ sign,
                (start[:, :, 3] / 5000) @ sign,
                (buy * live) @ sign,
                (rich * live) @ sign,
                ((buy < 0.5) * live) @ sign,
                (rich * hp) @ sign,
                delta.clip(0) @ sign,
                delta.clip(max=0) @ sign,
                lead * abs(value),
                value * (lead == 0),
            ]

        slot = np.arange(10)
        return role(slot), role(5 * (slot // 5) + (slot + 1) % 5)

    econ_reg = economy(h[:, -1], np.arange(len(d)))
    econ_here = economy(now, r)
    reg = roster(h[:, -1], d.seconds.to_numpy(), arena)
    here = roster(now, time, arena[r])

    def sides(x):
        return (x * alive).reshape(n, 2, 5).sum(2)

    def gap(x):
        return sides(x) @ np.array([1.0, -1.0])

    count = sides(alive)
    mean = sides(money) / count
    clock = np.exp(-np.maximum(115 - time, 0) / 16)
    armed = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    material = np.c_[
        count,
        count == 1,
        sides(health),
        sides(money),
        mean,
        gap(money > 0.65),
        gap(health < 0.3),
        gap(armed),
        gap(now[:, :, 14] > 0),
        gap(armed * (money > 0.65)),
        gap(money * health),
        mean[:, 0] - mean[:, 1],
        (mean[:, 0] - mean[:, 1]) * count.min(1),
        gap(alive) * mean.min(1),
        gap(money) * post,
        gap(health) * post,
        post,
        clock * ~post,
        clock * ~post * gap(alive),
        age / 40,
        (now[:, :, 12] * alive).max(1),
        sides(items[:, :, 3])[:, 1],
    ]
    route = routes(d, r, now[:, None])[:, 0].transpose(0, 2, 1)
    near = np.exp(-route / 700) * alive[:, None]
    push = near[:, :, :5].sum(2)
    hold = near[:, :, 5:].sum(2)
    contest = np.c_[
        push.min(1),
        hold.min(1),
        push.max(1),
        hold.max(1),
        (push - hold).max(1),
        (push - hold).min(1),
        np.minimum(push, hold).sum(1),
    ]

    def access(it):
        basic, pressure = objective(alive, route, time, it)
        kit = it[:, :, 3]
        eta = dist / 225 + np.where(kit, 5.0, 10.0)
        slack = 40 - age - np.where(alive[:, 5:], eta[:, 5:], 80).min(1)
        reach = np.exp(-dist / 550)
        race = np.c_[
            sides(reach),
            sides(reach * health),
            (reach * kit).sum(1),
            slack.clip(-12, 18),
            expit(-slack / 2),
            age > 25,
            count * age[:, None],
            (age > 25) * ~kit.any(1),
        ]
        return np.c_[np.c_[basic, pressure, contest] * (~post[:, None]), race * post[:, None]]

    shifted = items[np.arange(n)[:, None], rotate(alive)] & alive[:, :, None]
    np.testing.assert_array_equal(items.sum(1), shifted.sum(1))
    spec, full = board(z)
    sign = np.where(z["order"][:, 0] < 5, 1.0, -1.0)
    aim = full[u, spec.shape[1] :] * sign[u, None]
    assert aim.shape[1] == 14
    obj = access(items)
    # Columns 0:8 status, 8:20 assigned role pressure, followed by
    # both teams' site coverage and after-plant proximity.
    general = obj[:, 20:]
    status = np.c_[obj[:, :8], general]
    # Recompute the fixed current rays under alternative gaze assignments.
    # Verify the ordinary reconstruction matches the original direct inputs.
    with np.load(RAYS) as f:
        light, smoke, _ = f["rays"][u, :, :, :, 0, :].astype(float).transpose(4, 0, 1, 2, 3)
    lane = light * (1 - smoke)
    lane[:, 1] = lane[:, 1].swapaxes(1, 2).copy()
    lane = lane[np.arange(n)[:, None], z["order"][u, ::5] // 5]
    unit = now[:, :, :3].copy()
    unit[:, :, 2] += 45 - 14 * now[:, :, 11]
    eye = unit.copy()
    eye[:, :, 2] += 19 - 4 * now[:, :, 11]
    direction = unit.reshape(n, 2, 5, 3)[:, ::-1, None] - eye.reshape(n, 2, 5, 1, 3)
    direction /= np.linalg.norm(direction, axis=-1).clip(1)[..., None]

    def angles(x):
        a, b = np.deg2rad(x[:, :, 3:5]).transpose(2, 0, 1)
        face = np.stack([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), -np.sin(b)], 2)
        cos = (direction * face.reshape(n, 2, 5, 1, 3)).sum(-1)
        focus = np.exp(-np.rad2deg(np.arccos(cos.clip(-1, 1))) / 18).astype("f2").astype(float)
        force = lane * focus * ((0.25 + 0.75 * armed) * (now[:, :, 14] <= 0)).reshape(n, 2, 5, 1)
        sent = force.max(3).reshape(n, 10)
        incoming = force[:, ::-1].max(2).reshape(n, 10)

        def peak(x):
            return x.reshape(n, 2, 5).max(2) @ np.array([1.0, -1.0])

        return np.c_[
            gap(sent),
            gap(incoming),
            gap(sent * money),
            gap(incoming * (1 - health)),
            gap(incoming * (1 - sent)),
            peak(sent),
            peak(incoming),
        ]

    np.testing.assert_allclose(angles(now), aim[:, :7], atol=0.003)
    old = angles(z["pos"][u, 0][np.arange(n)[:, None], z["order"][u]])
    spin = angles(now[np.arange(n)[:, None], rotate(alive)])
    first = masks(z)["first"][u]
    dynamic = np.c_[
        aim[:, :7] * first[:, None],
        first,
        first * gap(alive),
        first * gap(money),
        first * gap(health),
        first * ~post * clock,
    ]
    return (
        reg,
        here,
        full,
        sign,
        dict(
            material=material,
            access=obj,
            swap=access(shifted),
            aim=aim,
            general=general,
            status=status,
            dynamic=dynamic,
            old=old,
            spin=spin,
            first=first,
            econ_reg=econ_reg,
            econ_here=econ_here,
            age=age,
            count=count,
        ),
        post,
    )


def panel(z, d, u, s, prepared):
    reg, here, full, sign, p, _ = prepared
    r = z["r"][u]
    demos = d.groupby(["series", "demo"]).ngroup().to_numpy()
    y = d.win.to_numpy(float)
    target = y[r]
    np.testing.assert_array_equal((z["win"] - 0.5) * sign + 0.5, y[z["r"]])
    n = len(u)
    out = {}

    def put(name, v, prob):
        out.setdefault(name, np.full(n, np.nan))[v] = prob

    for train, test in zip(*z[s], strict=True):
        t, v = train[u], test[u]
        assert not np.intersect1d(demos[r[t]], demos[r[v]]).size
        # Original direct ridge. Includes every side copy in its fit.
        scale = np.sqrt((full[train] ** 2).mean(0)).clip(0.08)
        x = (full[train] / scale).clip(-5, 5)
        beta = np.linalg.solve(x.T @ x + 180 * np.eye(x.shape[1]), x.T @ (z["win"][train] - 0.5))
        put("direct", v, (0.5 + sign[u[v]] * ((full[u[v]] / scale).clip(-5, 5) @ beta)).clip(0, 1))
        legal = np.isin(demos, np.unique(demos[r[t]]))
        assert not legal[r[v]].any()
        raw = reg[legal]
        mu = raw.mean(0)
        sd = raw.std(0).clip(0.05)
        a = intercept(((raw - mu) / sd).clip(-5, 5))
        prior = intercept(((here - mu) / sd).clip(-5, 5)) @ fit(a, y[legal], 100)
        put("bare", v, expit(prior[v]))
        a = np.c_[p["material"], p["access"], p["aim"]]
        flip = np.c_[p["material"][v], p["swap"][v], p["aim"][v]]
        mu = a[t].mean(0)
        sd = a[t].std(0).clip(0.05)
        X = intercept(((a[t] - mu) / sd).clip(-5, 5))
        V = intercept(((a[v] - mu) / sd).clip(-5, 5))
        m = p["material"].shape[1] + 1
        for name, cols in dict(
            material=slice(m),
            access=slice(-14),
            current=slice(-7),
            full=slice(None),
            no_access=np.r_[0:m, -14:0],
            local=slice(None),
        ).items():
            offset = prior if name != "local" else np.zeros(n)
            beta = fit(X[:, cols], target[t], 300, offset[t])
            put(name, v, expit(offset[v] + V[:, cols] @ beta))
            if name == "full":
                put("swap", v, expit(prior[v] + intercept(((flip - mu) / sd).clip(-5, 5)) @ beta))
        noaim = np.c_[p["material"], p["access"], p["dynamic"][:, 7:]]
        current = p["aim"][:, :7]
        for name, b in dict(
            general=np.c_[p["material"], p["general"], current],
            status=np.c_[p["material"], p["status"], current],
            mute=noaim,
            phase=np.c_[noaim, current],
            **{
                key: np.c_[noaim, a, a * p["first"][:, None]]
                for key, a in [("pressure", current), ("spin", p["spin"]), ("old", p["old"])]
            },
        ).items():
            a = intercept(((b - b[t].mean(0)) / b[t].std(0).clip(0.05)).clip(-5, 5))
            put(name, v, expit(prior[v] + a[v] @ fit(a[t], target[t], 300, prior[t])))
        for j, name in enumerate(["supply", "cycle"]):
            b = np.c_[reg[legal], p["econ_reg"][j][legal]]
            b2 = np.c_[here, p["econ_here"][j]]
            mu = b.mean(0)
            sd = b.std(0).clip(0.05)
            base = intercept(((b2 - mu) / sd).clip(-5, 5)) @ fit(intercept(((b - mu) / sd).clip(-5, 5)), y[legal], 100)
            extra = p["econ_here"][j]
            scaled = ((extra - extra[t].mean(0)) / extra[t].std(0).clip(0.05)).clip(-5, 5)
            tr = np.c_[X[:, :-7], scaled[t]]
            te = np.c_[V[:, :-7], scaled[v]]
            put(name, v, expit(base[v] + te @ fit(tr, target[t], 300, base[t])))
    assert np.isfinite(list(out.values())).all()
    return out


def main():
    z = saved()
    d, h = development()[:2]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    assert len(u) == 9020
    prepared = prepare(z, d, h, u)
    fr = z["frame"].iloc[u]
    y = fr.win.to_numpy(float)
    first = masks(z)["first"][u]
    assert first.sum() == 1808
    lag = z["dead"][u].min(1)
    post = prepared[-1]
    groups = dict(
        first=first,
        all=np.ones(len(u), bool),
        clear32=first & (lag > 32),
        instant=first & (lag <= 32),
        later=~first,
        pre=~post,
        planted=post,
        first_pre=first & ~post,
        nine=first & (prepared[-2]["count"].sum(1) == 9),
        before35=prepared[-2]["age"] < 35,
    )
    rows = []
    for s in SPLIT:
        p = panel(z, d, u, s, prepared)
        for scope, mask in groups.items():
            if s != "strict" and scope not in ("first", "all", "clear32"):
                continue
            for name, ref in [
                ("full", "direct"),
                ("full", "access"),
                ("full", "current"),
                ("full", "no_access"),
                ("full", "local"),
                ("full", "swap"),
                ("access", "material"),
                ("material", "bare"),
                ("bare", "direct"),
                ("current", "direct"),
                ("current", "access"),
                ("current", "general"),
                ("current", "status"),
                ("general", "material"),
                ("pressure", "current"),
                ("pressure", "direct"),
                ("pressure", "phase"),
                ("pressure", "mute"),
                ("pressure", "spin"),
                ("pressure", "old"),
                ("supply", "current"),
                ("supply", "cycle"),
            ]:
                if scope not in ("first", "all", "clear32") and ref not in ("direct", "mute", "no_access", "spin"):
                    continue
                a = p[name][mask]
                b = p[ref][mask]
                truth = y[mask]
                loss = (a - truth) ** 2
                base = (b - truth) ** 2

                def log(q, truth=truth):
                    return -np.log(np.where(truth, q, 1 - q).clip(1e-6)).mean()

                rows.append(
                    dict(
                        split=s,
                        scope=scope,
                        model=name,
                        ref=ref,
                        n=mask.sum(),
                        score=loss.mean(),
                        base=base.mean(),
                        gain=(base - loss).mean(),
                        log_gain=log(b) - log(a),
                        forecast=a.mean(),
                        observed=truth.mean(),
                        **stats(fr[mask], base - loss),
                    )
                )
        print(s, {k: round(float(((y[first] - a[first]) ** 2).mean()), 7) for k, a in p.items()}, flush=True)
        if s == "strict":
            assert abs(((y[first] - p["direct"][first]) ** 2).mean() - 0.1861159473) < 1e-8
            for group in [first & (lag > 32) & ~post, post & (prepared[-2]["age"] < 30)]:
                i = np.argmax(np.where(group, abs(p["full"] - p["direct"]), -1))
                print(
                    fr.iloc[i][["series", "demo", "round"]].to_dict(),
                    z["tick"][u[i]],
                    lag[i],
                    y[i],
                    {k: round(a[i], 3) for k, a in p.items()},
                    flush=True,
                )
    pd.DataFrame(rows).to_csv(OUT / "iolitevalue.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
