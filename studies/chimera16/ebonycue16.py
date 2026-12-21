"""Ebony. Do changes in yaw toward an existing friendly smoke predict the round?

Development preplant snapshots, not an inference of sight, intention or
audible communication. A smoke belongs to the side recorded at detonation.
Read its start and expiry only when reached by the replay clock. As in
Smokerays, retire any smoke at 23s. The main comparison uses active centers
at least 5s old. No later grenades or flashes, round-end timing or plant
events enter these features. The same player must be alive now and 1s ago.

Alignment is exp(-absolute horizontal angular error in degrees/25).
For each player, sum alignment change over friendly smokes in range.
Screen tapers by exp(-abs(3D range-600)/300). Move holds bearing fixed
at the current angle while yaw moves. Joint uses the sum of .02 times
the change within 1000 units, plus .045 times Screen if in the last
second this player fired, lost HP, or had a potential view of anyone,
including teammates. Subtract the T minus CT difference after scaling
by 4p(1-p) at Sumacblend Average. Clip to its existing end bounds.
The smoke itself need not be visible to the player. Fresh, expired,
opposite side, living teammate yaw and lagged changes are controls.

Fit_joint estimates the coefficient from zero independently in every
outer training mask. Use weighted least squares controlling for the 145
raw, cutoff-only Passage Base and End features and a ridge penalty of 1%
of each feature's weighted variance. Fit a separate slope with each cue.
Apply only that slope times the uncentered cue, multiplied by 4p(1-p).
No saved forecasts enter training. The fit is a sensitivity to fixed
pricing, not an independent test of the feature screen.

For a transfer probe test the joint shift in the conditional T fraction
of the first unique opposing gun kill (5s) or damaging link (3s), keeping
total event probability fixed from Shoal or Spruce. Fit_joint reuses the
winner slope, Task_joint fits only the corresponding training events.
Report the sum of both side Briers over *all* eligible pauses. As a
retrospective diagnostic only, split winner Brier into error in the
round's mean forecast and variation among the pauses in that round.

Review balances series, round and pause. Clock weights each row equally.
Exploratory selection over roughly two thousand variants of age, side,
aim, player motion, location and contact on overlapping development
panels. Percentile intervals resample whole series, hold forecasts fixed
and exclude refitting and selection. Positive gains reduce error.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from islegrid16 import SPLITS
from larchearly16 import LINK
from order16 import weights


def events(x):
    with np.load(OUT / "stagesmoke-0-local.npz") as a, np.load(OUT / "stagesmoke-1-local.npz") as b:
        team = dict(a) | dict(b)
    buf = []
    sec = x.seconds.to_numpy()
    for (series, demo), ix in x.groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}"
        with np.load(OUT / "smokecenters_local" / f"{key}.npz") as f:
            start, end, bounds = f["start"], f["end"], f["rounds"]
        np.testing.assert_array_equal(start[:, :2], team[key][:, :2])
        for rnd, loc in x.iloc[ix].groupby("round").indices.items():
            t = bounds[rnd - 1, 0]
            rows = ix[loc]
            now = t + sec[rows] * 64
            sel = np.flatnonzero((start[:, 0] >= t) & (start[:, 0] <= now.max()))
            exp = np.flatnonzero((end[:, 0] >= t) & (end[:, 0] <= now.max()))
            age = now[:, None] - start[sel, 0]
            issued = (age >= 0) & (age < 27 * 64)
            dead = (
                (now[:, None, None] >= end[exp, 0])
                & (end[exp, 1] == start[sel, None, 1])
                & (end[exp, 0] >= start[sel, None, 0])
            ).any(2)
            i, j = np.nonzero(issued)
            ii = sel[j]
            buf.append(np.c_[rows[i], age[i, j] / 64, team[key][ii, 2], start[ii, 2:], dead[i, j]])
    e = np.concatenate(buf)
    assert np.isin(e[:, 2], [2, 3]).all()
    return e


def get():
    d, h = development()[:2]
    with np.load(OUT / "wakeroute-local.npz") as f:
        r = f["r"]

    frame = d.iloc[r].reset_index(drop=True)
    pose = h[r, -9:]
    live = pose[:, -1, :, 5] > 0
    e = events(frame)
    return dict(r=r, frame=frame, pose=pose, live=live, events=e)


def verify_centers(z):
    """Reconcile included current centers with the independent ray cache."""
    with np.load(OUT / "pastview-local.npz") as f:
        expected = f["smoke"][z["r"], -1]
    e = z["events"]
    active = e[(e[:, 1] < 23) & (e[:, 6] == 0)]
    result = np.zeros_like(expected)
    for start in range(0, len(active), 2048):
        part = active[start : start + 2048]
        i = part[:, 0].astype(int)
        xyz = part[:, 3:6]
        x = z["pose"][i, -1]
        eye = x[..., :3].astype(float)
        torso = eye.copy()
        eye[:, :, 2] += 64 - 18 * x[:, :, 11]
        torso[:, :, 2] += 45 - 14 * x[:, :, 11]
        scale = np.array([144, 144, 100])
        center = xyz[:, None, None, :] + [0, 0, 60]
        direction = (torso[:, None] - eye[:, :, None]) / scale
        offset = (center - eye[:, :, None]) / scale
        a = ((offset * direction).sum(3) / (direction**2).sum(3).clip(1e-12)).clip(0, 1)
        near = ((offset - a[..., None] * direction) ** 2).sum(3) <= 1
        np.logical_or.at(result, i, near)
    live = z["live"]
    result &= live[:, :, None] & live[:, None, :] & ~np.eye(10, dtype=bool)
    np.testing.assert_array_equal(result, expected)


def features(z):
    from gapfresh16 import rotate

    with np.load(OUT / "fireclock-local.npz") as f:
        fire = f["counts"][z["r"]]
    with np.load(OUT / "pastview-local.npz") as f:
        blind = f["flash"][z["r"]]
        possible = f["possible"][z["r"]]
    x = z["pose"]
    live = z["live"]
    n = len(live)
    side = np.arange(10) // 5
    peerid = np.where(live, rotate(live), np.arange(10))
    fired = fire[:, -2:].sum(1) > 0
    hurt = x[:, -3, :, 5] > x[:, -1, :, 5]
    line = possible[:, -3:]
    friend = (line & (side[:, None] == side)).any((1, 3))
    enemy = (line & (side[:, None] != side)).any((1, 3))
    battle = friend | enemy | hurt | fired
    flash = blind[:, -3:].max(1) > 0
    e = z["events"]
    i = e[:, 0].astype(int)
    xyz = e[:, 3:6].astype("f")
    owner = e[:, 2].astype(int) - 2
    age = e[:, 1]
    active = (age < 23) & (e[:, 6] == 0)
    sel = active & (age >= 5)
    pos = x[i, :, :, :3]
    yaw = x[i, :, :, 3]
    own = (owner[:, None] == side) & live[i]
    other = (owner[:, None] != side) & live[i]
    delta = xyz[:, None, None] - pos
    dist = np.linalg.norm(delta, axis=-1)
    angle = np.rad2deg(np.arctan2(delta[..., 1], delta[..., 0]))
    now = dist[:, -1]
    mid = np.exp(-abs(now - 600) / 300)
    sign = 1.0 - side * 2
    row = np.arange(len(i))[:, None]
    peer = peerid[i]

    def aim(k=-1, offset=0, width=25, j=None, frozen=None):
        v = angle[:, k if frozen is None else frozen]
        a = yaw[:, k]
        if j is not None:
            a = a[row, j]
        return np.exp(-abs((v - a + offset + 180) % 360 - 180) / width)

    def move(k=-1, lag=2, **kw):
        return aim(k, **kw) - aim(k - lag, **kw)

    def player(u, mask=sel, actors=own, weight=mid):
        v = np.zeros((n, 10), dtype="f")
        np.add.at(v, i, mask[:, None] * actors * weight * u)
        return v

    def score(u):
        return -(u * sign).sum(1)

    change = move()
    frozen = move(frozen=-1)
    raw = player(change)
    near = player(change, weight=now < 1000)

    def joint(u=change, mask=sel, actors=own, near_weight=now < 1000, weight=mid, signal=battle):
        return score(0.02 * player(u, mask, actors, near_weight) + 0.045 * player(u, mask, actors, weight) * signal)

    ready = joint()
    mark = player(np.ones_like(mid), weight=now < 1000) > 0
    mask = mark.any(1)
    wrong = joint(move(j=peer))
    out = dict(
        screen=0.06 * score(raw),
        move=0.06 * score(player(frozen)),
        joint=ready,
        before_pure=0.04 * score(player(move(-3), weight=now < 1000)),
        near=0.04 * score(near),
        friend=0.06 * score(raw * friend),
        opposition=0.06 * score(raw * enemy),
        fired=0.06 * score(raw * fired),
        hurt=0.06 * score(raw * hurt),
        flash=0.06 * score(raw * flash),
        quiet=0.06 * score(raw * ~battle),
        contact=0.06 * score(raw * battle),
        other=joint(actors=other),
        wrong=wrong,
        wrong_both=joint(move(j=peer), signal=battle[np.arange(n)[:, None], peerid]),
        lag=joint(move(-3)),
        fast=joint(move(lag=1)),
        slow=joint(move(lag=4)),
        long=joint(move(lag=8)),
        current=joint(aim()),
        prior=joint(-aim(-3)),
        back=joint(move(offset=180)),
        position=joint(change - frozen),
        still=joint(frozen),
        turn=joint(move(width=65)),
        reverse=joint(-change),
        fresh=joint(mask=active & (age < 5)),
        expired=joint(mask=~active),
        middle=joint(mask=sel & (age < 15)),
        old=joint(mask=sel & (age >= 15)),
        active=joint(mask=active),
        owned=joint(np.ones_like(mid)),
        t=joint(actors=own & (side == 0)),
        ct=joint(actors=own & (side == 1)),
        closer=joint(actors=own & (now < dist[:, -3])),
        farther=joint(actors=own & (now >= dist[:, -3])),
        trigger=joint(signal=enemy | hurt | fired),
        watch=joint(signal=friend),
        actionable=joint(signal=friend | fired),
        noise=joint(signal=~battle),
        half=ready * 0.5,
        double=ready * 2,
        small=ready.clip(-0.025, 0.025),
        fixed=ready.clip(-0.05, 0.05),
    )
    np.testing.assert_allclose(out["t"] + out["ct"], ready, atol=1e-7)
    np.testing.assert_allclose(out["current"] + out["prior"], ready, atol=1e-7)
    np.testing.assert_allclose(out["closer"] + out["farther"], ready, atol=1e-7)
    z.update(mask=mask, mark=mark, friend=friend, enemy=enemy, contact=battle, raw=raw, near=near)
    return out


def prices(z, offsets, s, policy):
    with np.load(OUT / f"sumacblend-{s}-{policy}-local.npz") as f:
        r, p = f["r"], f["average"]
    with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        mass = f["relay_none"] @ LINK
    idx = np.searchsorted(z["r"], r)
    np.testing.assert_array_equal(idx, np.flatnonzero(z["flags"][s][1].any(0)))
    np.testing.assert_array_equal(r, z["r"][idx])
    frame = z["frame"].iloc[idx].reset_index(drop=True)
    pred = {k: (p + 4 * p * (1 - p) * d[idx]).clip(mass[:, 3], 1 - mass[:, 2]) for k, d in offsets.items()}
    pred.update(average=p)
    np.savez(OUT / f"ebonycue-{s}-{policy}-local.npz", r=r, **pred)
    return idx, pred, frame


def train_data(z):
    # Restrict calibration covariates to existing raw, current-state designs.
    with np.load(OUT / "passagegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        base = np.column_stack([f["base"], f["end"]]).astype(float)
    assert base.shape[1] == 145
    with np.load(OUT / "islegrid-local.npz") as f:
        np.testing.assert_array_equal(f["r"], z["r"])
        pos = f["pos"]
        flags = {s: (f[s + "_train"], f[s + "_test"]) for s in SPLITS}
    z.update(base=base, pos=pos, flags=flags)


def learn(z, offsets, s, policy):
    # Each signal is added separately after projecting out the same state.
    # Unpenalized intercept, +1% of sample variance on the ridge diagonal.
    frame = z["frame"]
    names = ("joint", "wrong", "other", "lag", "screen", "trigger", "watch", "still", "near", "before_pure")
    n = len(frame)
    X = np.column_stack([z["base"], *[offsets[k] for k in names]])
    y = frame.win.to_numpy()
    tr, te = z["flags"][s]
    assert (te.sum(0) <= 1).all() and not (tr & te).any()
    result = {}
    legal = []
    for a in tr:
        w = np.zeros(len(frame))
        w[a] = weights(frame.iloc[a]) if policy == "review" else 1 / a.sum()
        legal.append(w)
    for t, task in enumerate(("winner", "kill", "hit")):
        if t:
            event = z["pos"][:, t - 1]
            target = (event < 25).astype(float)
            use = event < 50
        else:
            target = y
            use = np.ones(n, bool)
        beta = np.zeros((n, len(names)))
        for a, b, w in zip(tr, te, legal, strict=True):
            take = a & use
            assert not np.intersect1d(frame.series.to_numpy()[take], frame.series.to_numpy()[b]).size
            subset = X[take]
            mass = w[take] / w[take].sum()
            xc = subset - mass @ subset
            A = (xc.T * mass) @ xc
            C = xc.T @ (mass * target[take])
            M = len(names)
            ridge = A + np.diag(np.diag(A) * 0.01 + 1e-12)
            # Schur complement for M separate single-feature regressions.
            eliminator = np.linalg.solve(ridge[:-M, :-M], A[:-M, -M:])
            denom = np.diag(ridge[-M:, -M:]) - (eliminator * A[:-M, -M:]).sum(0)
            coef = (C[-M:] - C[:-M] @ eliminator) / denom
            beta[b] = coef
        result[task] = {k: beta[:, j] for j, k in enumerate(names)}
    return result


def adjusted(offsets, fit):
    out = offsets.copy()
    b = fit["winner"]
    for k, coef in b.items():
        out["fit_" + k] = coef * offsets[k]
    return out


def targets(z, s, idx, deltas, slopes):
    """Keep held unconditional event masses fixed. Compare first side only."""
    r = z["r"][idx]
    with np.load(OUT / f"shoalscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        kill = f["mix_time_team"][:, 1:].reshape(len(idx), 2, 2, 7).sum((1, 3))
    with np.load(OUT / f"sprucenet-{s}-reply-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        hit = f["first"][:, :100].reshape(len(idx), 2, 2, 25).sum((1, 3))
    results = {}
    for j, (name, p) in enumerate([("kill", kill), ("hit", hit)]):
        slot = z["pos"][idx, j]
        y = np.stack([slot < 25, (slot >= 25) & (slot < 50)], 1)
        theta = p.astype(float)
        total = theta.sum(1)
        share = theta[:, 0] / total.clip(1e-12)

        def forecast(delta, share=share, total=total, y=y):
            a = (share + 4 * share * (1 - share) * delta).clip(0, 1) * total
            return (a - y[:, 0]) ** 2 + (total - a - y[:, 1]) ** 2

        fixed = dict(
            average=forecast(0),
            joint=forecast(deltas["joint"][idx]),
            fit_joint=forecast(deltas["fit_joint"][idx]),
            reverse=forecast(-deltas["joint"][idx]),
        )
        for k in ("joint", "wrong", "other", "near"):
            fixed["task_" + k] = forecast(deltas[k][idx] * slopes[name][k][idx])
        results[name] = fixed
    return results


def summarize(rows, z, s, policy, frame, idx, bank, deltas, slopes):
    from tidetail16 import intervals

    y = frame.win.to_numpy()
    whole = np.ones(len(y), bool)

    def score(scope, errors, tests, mask=whole, task="win"):
        h = frame.iloc[mask]
        w = weights(h) if policy == "review" else np.ones(len(h)) / len(h)
        diff = np.stack([errors[a][mask] - errors[b][mask] for a, b in tests], 1)
        ci = intervals(h, w, diff)
        for j, (a, b) in enumerate(tests):
            out = dict(
                split=s,
                policy=policy,
                scope=scope,
                task=task,
                n=len(h),
                model=b,
                ref=a,
                base=w @ errors[a][mask],
                score=w @ errors[b][mask],
                gain=w @ diff[:, j],
                **{k: v[j] for k, v in ci.items()},
            )
            if scope == "all" and task == "win":
                for key, k in (("ref_", a), ("", b)):
                    out.update({key + var: val for var, val in summaries[k].items()})
                out["center_gain"] = out["ref_center"] - out["center"]
                out["variance_gain"] = out["ref_variance"] - out["variance"]
                np.testing.assert_allclose(out["gain"], out["center_gain"] + out["variance_gain"], atol=1e-10)
                changed = (bank[a] >= 0.5) != (bank[b] >= 0.5)
                out.update(flips=changed.sum(), correct=((bank[b][changed] >= 0.5) == y[changed]).sum())
            if b.startswith(("fit_", "task_")) and scope == "all":
                name = "winner" if b.startswith("fit_") else task
                v = slopes[name][b.split("_", 1)[1]][idx]
                out.update(slope=w @ v, slope_min=v.min(), slope_max=v.max(), positive=w @ (v > 0))
            rows.append(out)

    w = weights(frame) if policy == "review" else np.ones(len(y)) / len(y)
    group = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()

    def diagnostic(p):
        mean = (np.bincount(group, p) / np.bincount(group))[group]
        ece = abs(np.bincount((p * 10).astype(int).clip(0, 9), w * (p - y))).sum()
        q = p.clip(1e-7, 1 - 1e-7)
        return dict(
            ece=ece,
            center=w @ ((mean - y) ** 2),
            variance=w @ ((mean - p) ** 2),
            nll=-w @ np.log(np.where(y == 1, q, 1 - q)),
            acc=w @ ((p >= 0.5) == y),
        )

    summaries = {k: diagnostic(v) for k, v in bank.items()}
    losses = {k: (v - y) ** 2 for k, v in bank.items()}
    tests = [("average", k) for k in bank if k != "average"]
    tests.extend(
        (key, "joint")
        for key in (
            "other",
            "wrong",
            "wrong_both",
            "lag",
            "fast",
            "slow",
            "position",
            "still",
            "current",
            "prior",
            "watch",
            "trigger",
            "noise",
            "fresh",
            "screen",
            "near",
            "reverse",
            "expired",
            "turn",
            "half",
            "double",
            "fixed",
        )
    )
    tests.extend(
        ("fit_" + key, "fit_joint") for key in ("wrong", "lag", "other", "watch", "trigger", "near", "still", "screen")
    )
    score("all", losses, tests)
    for task, err in targets(z, s, idx, deltas, slopes).items():
        compare = [("average", k) for k in err if k != "average"]
        score("all", err, compare, task=task)
    if s != "strict":
        return
    sec = frame.seconds.to_numpy()
    mark = z["mark"][idx]
    any_ = mark.any(1)
    friend = (mark & z["friend"][idx]).any(1)
    enemy = (mark & z["enemy"][idx]).any(1)
    info = (mark & z["contact"][idx]).any(1)
    masks = dict(
        near=any_,
        friend=friend,
        opponent=enemy,
        contact=info,
        unmarked=~any_,
        quiet=any_ & ~info,
        early=sec <= 25,
        mid=(sec > 25) & (sec < 55),
        late=sec >= 55,
        full=z["live"][idx].all(1),
        depleted=~z["live"][idx].all(1),
    )
    for k in frame["map"].unique():
        masks["on_" + k] = frame["map"].eq(k).to_numpy()
        masks["off_" + k] = ~masks["on_" + k]
    for label, mask in masks.items():
        if frame.series[mask].nunique() < 2:
            continue
        score(label, losses, [("average", k) for k in ("joint", "fit_joint", "still", "wrong")], mask)


def main():
    z = get()
    verify_centers(z)
    train_data(z)
    offsets = features(z)
    rows = []
    for s in SPLITS:
        for policy in ("review", "clock"):
            slopes = learn(z, offsets, s, policy)
            deltas = adjusted(offsets, slopes)
            idx, bank, frame = prices(z, deltas, s, policy)
            summarize(rows, z, s, policy, frame, idx, bank, deltas, slopes)
            print(s, policy, flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "ebonycue.csv", index=False, float_format="%.10f")
    print(
        t.query("task=='win' and model=='fit_joint' and ref=='average' and scope=='all'")[
            ["split", "policy", "base", "score", "gain", "series_low", "series_high"]
        ]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
