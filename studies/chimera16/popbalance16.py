"""Predict which side finishes a flash sequence ahead.

Separate whether anyone dies from which side is ahead. Rival teams can
trade away an apparent advantage. Compare the true joint result to the
independent-death proxy, and a direct team refit to paired player features.
Each orientation of the same scene enters training with half weight.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from fuserisk16 import counts, sets
from gapdouble16 import setup
from gapfresh16 import rotate
from history16 import OUT, development, load_forecasts
from poprisk16 import peak, teams
from popvalue16 import design
from popwin16 import fit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def forms(data):
    x = data["x"]
    with np.load(OUT / "popgrid-local.npz") as z:
        old = z["x"][data["sel"], 4]
    side = np.arange(10) // 5
    foe = side[:, None] != side
    mates = ~foe & ~np.eye(10, dtype=bool)
    hp, armor, cost = x[:, :, 5:8].transpose(2, 0, 1)
    base = [teams(v) for v in (hp, armor, cost, cost >= 3500)]
    base.extend([np.eye(2)[data["who"] // 5], np.tile([1.0, 0.0], (len(x), 1))])
    d = x[:, None, :, :3] - x[:, :, None, :3]
    dist = np.linalg.norm(d, axis=3)
    rad = np.exp(-dist / 750)
    contact = foe & data["wall"] & ~data["smoke"]
    half = x[:, :, :3] - old[:, :, :3]
    close = (half[:, :, None] * d).sum(-1) / dist.clip(1)
    pos = [teams((rad * mates).max(2)), teams(np.linalg.norm(half, axis=2)), peak((rad * foe * close).max(2))]
    ready = (x[:, :, 8] > 0) & (x[:, :, 9] == 0)
    flash = x[:, :, 14].clip(0, 4) / 4

    def score(theta):
        aim = np.exp(-theta / 18)
        direct = aim * contact
        power = direct * (1 - flash[:, :, None]) * ready[:, :, None]
        bridge = aim * rad * foe
        backup = (bridge[:, None] * mates[None, :, :, None]).max(2)
        return [
            teams(flash),
            peak(bridge.max(2)),
            peak(direct.max(2)),
            peak(power.max(2)),
            peak((power * backup).max(2)),
            peak((bridge * flash[:, None, :]).max(2)),
            peak((bridge * backup).max(2)),
            teams(power.max(2)),
        ]

    def stack(values):
        return np.stack(values, axis=2)

    alt = x.copy()
    alt[:, :, 3:5] = old[:, :, 3:5]
    frozen = score(degrees(alt))
    alt[:, :, 3:5] = x[np.arange(len(x))[:, None], rotate(hp > 0), 3:5]
    return dict(
        base=stack(base),
        motion=stack(base + pos),
        full=stack(base + pos + score(data["angle"])),
        peer=stack(base + pos + score(degrees(alt))),
        frozen=stack(base + pos + frozen),
    )


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    data, features = design(d)
    r = data["r"]
    win = d.win.to_numpy(int)[r]
    states = np.diff(np.indices((6, 6)), axis=0).ravel()
    mapping = np.eye(3)[np.sign(states) + 1]
    versions = forms(data)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        with np.load(OUT / f"poprisk-{split}-local.npz") as z:
            np.testing.assert_array_equal([r[use], data["tick"][use]], [z["r"], z["tick"]])
            independent = counts(z["current"]) @ mapping
        with np.load(OUT / f"popvalue-{split}-local.npz") as z:
            basic = z["freeze"]
        for horizon in (2, 5):
            dead = data["lag"] <= 64 * horizon
            net = np.diff(teams(dead), axis=1).ravel()
            y = np.sign(net) + 1
            p = {k: np.full((len(r), 3), np.nan) for k in versions}
            p["two"] = np.full((len(r), 3), np.nan)
            value = np.full((len(r), 3), np.nan)
            for a, b in sets(d, n, r, split):
                for key, v in versions.items():
                    x = np.c_[v[:, 0] - v[:, 1], v.sum(1), data["clock"]]
                    flip = np.c_[v[:, 1] - v[:, 0], v.sum(1), data["clock"]]
                    train = np.vstack((x[a], flip[a]))
                    truth = np.r_[y[a], 2 - y[a]]
                    sc = StandardScaler().fit(train)
                    z = sc.transform(train)
                    zb = sc.transform(x[b])
                    model = LogisticRegression(C=0.0025, max_iter=300).fit(
                        z, truth, sample_weight=np.full(len(truth), 0.5)
                    )
                    p[key][b] = model.predict_proba(zb)
                    if key == "full":
                        dec = truth != 1
                        event = fit(z, dec, 0.00125).predict_proba(zb)[:, 1]
                        ahead = fit(z[dec], truth[dec] == 2, 0.00125).predict_proba(zb)[:, 1]
                        p["two"][b] = np.c_[event * (1 - ahead), 1 - event, event * ahead]
                f = features["freeze"]
                sc = StandardScaler().fit(f[a])
                model = fit(np.c_[sc.transform(f[a]), 3 * (y[a] - 1)], win[a], 0.01)
                for j in range(3):
                    value[b, j] = model.predict_proba(np.c_[sc.transform(f[b]), np.full(b.sum(), 3 * (j - 1))])[:, 1]
            tested = {k: v[use] for k, v in p.items()}
            if horizon == 5:
                tested["independent"] = independent
            for v in tested.values():
                np.testing.assert_allclose(v.sum(1), 1)
            winner = {k: (v * value[use]).sum(1) for k, v in tested.items()}
            winner["freeze"] = basic
            for scope, m in (
                ("all", use),
                ("first", use & np.r_[True, r[1:] != r[:-1]]),
                ("quiet", use & data["quiet"]),
            ):
                diff = setup(d, r[m])
                for task, prob, label in (("edge", tested, np.eye(3)[y[m]]), ("win", winner, win[m, None])):
                    loss = {k: ((v[m[use]].reshape(len(label), -1) - label) ** 2).sum(1) for k, v in prob.items()}
                    for k, l in loss.items():
                        ref = "full" if task == "edge" else "freeze"
                        rows.append(
                            dict(
                                split=split,
                                seconds=horizon,
                                scope=scope,
                                task=task,
                                model=k,
                                ref=ref,
                                n=m.sum(),
                                uneven=(net[m] != 0).sum(),
                                brier=l.mean(),
                                **diff(loss[ref] - l),
                            )
                        )
    report = pd.DataFrame(rows)
    report.round(8).to_csv(OUT / "popbalance.csv", index=False)
    print(report.query("scope=='all' and model in ('full','independent')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
