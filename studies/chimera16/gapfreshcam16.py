"""Second-killer POV at the exact opening tick, offline development only.

Fit a conditional softmax over surviving directed opposing pairs in training
snapshots with a strict second kill. Evaluate at every opener, multiplying
by the original gaplive.history chance of a reply. A role control preserves
all four continuation masses. Use the original exchange rule as a camera
baseline after rescaling to the same total probability. No scene sensors.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from gaplanehold16 import transfer
from gapopener16 import conditional
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts


def inputs(h, t):
    with np.load(OUT / "gaplivecache-local.npz") as archive:
        r, x, lags = archive["r"], archive["x"], archive["lags"]
    np.testing.assert_array_equal(r, np.flatnonzero(t["first_tick"] > 0))
    np.testing.assert_array_equal(lags[-4:], [16, 8, 1, 0])
    rows = np.arange(len(r))
    opener, victim = t["killer"][r], t["victim"][r]
    live = h[r, -1, :, 5] > 0
    live[rows, victim] = False
    side = np.arange(10) // 5
    e, a, b = np.where(live[:, :, None] & live[:, None, :] & (side[:, None] != side))
    role = np.select([a == opener[e], side[a] == side[opener[e]], b == opener[e]], [0, 1, 2], default=3)
    target = (a == t["second_killer"][r[e]]) & (b == t["second_victim"][r[e]])
    np.testing.assert_array_equal(np.bincount(e, target, minlength=len(r)), t["reply"][r] > 0)
    np.testing.assert_array_equal(role[target] + 1, t["reply"][r[e[target]]])
    old = h[r, -1].copy()
    state = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1]
    old[:, :, 8:10] = state[:, :, 1:3]
    # A few slots are missing at lag 8 only. Use lag 16 so this control
    # has no aim information newer than its stated cutoff.
    frames = []
    for lag in (-4, -3, -2, -1):
        pose = x[:, lag, :, :14].copy()
        absent = live & (pose[:, :, 5] <= 0)
        if absent.any():
            assert lag == -3
            pose[absent] = frames[0][absent]
        frames.append(pose)
    quarter, eighth, previous, now = frames
    hit = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    hit = (hit > 0) & (hit <= t["first_tick"][r, None, None])
    context = np.c_[np.eye(4)[role], hit[e, a, b], hit[e, b, a], side[a]]
    peer = np.tile(np.arange(10), (len(r), 1))
    for k in range(4, 0, -1):
        other = 5 * side + (np.arange(10) + k) % 5
        peer = np.where(live[:, other], other, peer)

    def block(pose, past, dt, angles):
        delta = pose[e, b, :3] - pose[e, a, :3]
        distance = np.linalg.norm(delta, axis=1)
        near = np.exp(-distance / 800)
        step = (pose[:, :, :3] - past[:, :, :3]) / (dt * 250)
        speed = np.linalg.norm(step, axis=2).clip(max=1.5)
        closing = ((step[e, a] - step[e, b]) * delta).sum(1) / distance.clip(min=1)
        z = pose.copy()
        z[:, :, 3:5] = angles
        theta = degrees(z)

        def player(i, j):
            hp, armor, value, ammo, reload = pose[e, i, 5:10].T
            angle = theta[e, i, j]
            aim = np.exp(-angle / 15)
            ready = (ammo > 0) & (reload == 0)
            return np.c_[
                hp,
                armor,
                value,
                ammo.clip(0, 40),
                ready,
                reload,
                speed[e, i],
                aim,
                np.exp(-angle / 4),
                aim * near,
                ready * aim,
                aim * (100 - pose[e, j, 5]),
            ]

        return np.c_[
            context,
            distance,
            near,
            abs(delta[:, 2]),
            closing.clip(-2, 2),
            player(a, b),
            player(b, a),
        ]

    models = dict(
        anchor=block(old, h[r, -2], 0.5, old[:, :, 3:5]),
        stale_aim=block(now, quarter, 0.25, old[:, :, 3:5]),
        swapped=block(now, quarter, 0.25, now[rows[:, None], peer, 3:5]),
        prior_tick=block(previous, quarter, 15 / 64, previous[:, :, 3:5]),
        fresh=block(now, quarter, 0.25, now[:, :, 3:5]),
    )
    # Same positions as fresh but aim held 125 ms back.
    models["lag8"] = block(now, quarter, 0.25, eighth[:, :, 3:5])
    assert all(np.isfinite(z).all() for z in models.values())
    return r, e, a, b, role, target, models


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, e, a, b, role, target, models = inputs(h, t)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    event = t["reply"][r] > 0
    output = []
    for split in ("maps", "teams", "extra"):
        use = r >= n if split == "extra" else r < n
        rows = r[use]
        with np.load(OUT / f"gaplive-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], rows)
            rates = f["history"][:, 1:]
        mass = rates.sum(1)
        with np.load(OUT / f"gaplivecam-{split}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], rows)
            baseline = f["exchange_p"]
        scores = {k: np.full(len(e), np.nan) for k in models}
        parts = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        for _, name, tr, te in parts:
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r[e], tr) & event[e], np.isin(r[e], te)
            if not check.any():
                continue
            for key, x in models.items():
                assert np.isnan(scores[key][check]).all()
                scores[key][check] = conditional(x, target, e, train, check)
        sel = use[e]
        pos = np.cumsum(use)[e[sel]] - 1
        weight = scores["fresh"][sel]
        actor = a[sel]
        cases = role[sel]
        group = pos * 4 + cases
        norm = np.bincount(group, weight, minlength=4 * len(rows))
        assert (norm[rates.ravel() > 0] > 0).all()
        probs = {"livecam": baseline * (mass / baseline.sum(1).clip(min=1e-30))[:, None]}
        for key, p in scores.items():
            assert np.array_equal(np.isfinite(p), sel)
            z = np.zeros_like(baseline)
            np.add.at(z, (pos, actor), mass[pos] * p[sel])
            probs[key] = z
        probs["roles"] = np.zeros_like(baseline)
        np.add.at(probs["roles"], (pos, actor), weight * rates[pos, cases] / norm[group])
        for p in probs.values():
            np.testing.assert_allclose(p.sum(1), mass, atol=1e-8)
        np.savez_compressed(
            OUT / f"gapfreshcam-{split}-local.npz",
            r=rows,
            first_tick=t["first_tick"][rows],
            **probs,
        )
        group = pd.factorize(d.series.iloc[rows])[0]
        m = group.max() + 1
        boot = np.random.default_rng(16).multinomial(m, np.ones(m) / m, size=5000)
        shooter = t["second_killer"][rows]
        victim = t["second_victim"][rows]
        gap = t["second_tick"][rows] - t["first_tick"][rows]
        truth = np.eye(11)[shooter + 1]
        pick = {k: p.argmax(1) for k, p in probs.items()}
        loss = {k: ((np.c_[1 - mass, p] - truth) ** 2).sum(1) for k, p in probs.items()}
        avail = mass > 0
        clock = d.seconds.to_numpy()[rows] + t["first_tick"][rows] / 64
        original = choose(rd[use], clock, baseline.max(1) >= 0.2)
        assert (avail == (baseline.sum(1) > 0)).all()
        for key, p in probs.items():
            top = p.max(1)
            chosen = choose(rd[use], clock, top >= 0.2)
            for scope, select in dict(
                all=np.arange(len(rows)),
                live=np.flatnonzero(avail),
                first20=chosen,
                original20=original,
                first40=choose(rd[use], clock, top >= 0.4),
                first50=choose(rd[use], clock, top >= 0.5),
            ).items():
                shoots = pick[key][select] == shooter[select]
                yes = select[shooter[select] >= 0]
                correct = select[shoots]
                likelihood = p[yes, shooter[yes]] / mass[yes]
                rec = dict(
                    split=split,
                    scope=scope,
                    model=key,
                    n=len(select),
                    events=len(yes),
                    hits=len(correct),
                    false_alarms=(avail[select] & ~shoots).sum(),
                    wrong_actor=len(yes) - len(correct),
                    abstained=(~avail[select]).sum(),
                    victim=(pick[key][select] == victim[select]).sum(),
                    precision=shoots.mean(),
                    forecast=top[select].mean(),
                    conditional=len(correct) / len(yes),
                    nll=-np.log(likelihood.clip(min=1e-15)).mean(),
                    brier=loss[key][select].mean(),
                    timely=(gap[correct] >= 64).sum(),
                    lead_s=np.median(gap[correct]) / 64,
                    trades=(t["reply"][rows[correct]] == 3).sum(),
                )
                if scope == "all":
                    for ctrl in ("anchor", "livecam", "stale_aim"):
                        by = np.bincount(group, loss[ctrl] - loss[key])
                        lo, hi = np.quantile((boot @ by) / (boot @ np.bincount(group)), [0.025, 0.975])
                        rec.update({ctrl + "_gain": by.sum() / len(rows), ctrl + "_low": lo, ctrl + "_high": hi})
                output.append(rec)
        print(split, len(rows), flush=True)
    out = pd.DataFrame(output)
    out.to_csv(OUT / "gapfreshcam.csv", index=False)
    print(out.query("scope=='all'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
