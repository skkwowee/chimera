"""Predict first damage and current round value from live 5v5 flash ticks.

All inputs end at detonation. This is an offline spectator task. Predict
T-first, CT-first, or neither in the next 128 ticks, then integrate over
these outcomes when forecasting T wins. Realized future labels enter only
the training response, never the test design. One loss per detonation.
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


def inputs():
    with np.load(OUT / "popgrid-local.npz") as z:
        r, tick, clock, who = [z[k] for k in ("r", "tick", "clock", "who")]
        np.testing.assert_array_equal(z["offsets"][:5], [-64, -32, -16, -1, 0])
        x = z["x"][:, :5].copy()
    with np.load(OUT / "popfield-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"], z["tick"]])
        wall, smoke, angle, route = [z[k] for k in ("wall", "smoke", "angle", "route")]
    with np.load(OUT / "popfire-targets-local.npz") as z:
        np.testing.assert_array_equal([r, tick], [z["r"], z["tick"]])
        y, prior = z["cls"], z["prior"]
    i = np.arange(len(x))
    now = x[:, 4]
    x = np.where(x[..., 5:6] > 0, x, now[:, None])
    side = np.arange(10) // 5
    foe = side[:, None] != side
    peer = rotate(now[:, :, 5] > 0)

    def team(v):
        return v.reshape(-1, 2, 5).sum(2)

    def peak(v):
        return v.reshape(-1, 2, 5).max(2)

    hp, armor, price = now[:, :, 5:8].transpose(2, 0, 1)
    base = np.c_[clock, who < 5, team(hp), team(armor), team(price), team(price >= 3500)]
    near = np.exp(-route[:, :, 1] / 900)
    mass = near[:, :, :5].sum(2)
    site = mass.argmax(1)
    press = near[i, site]
    distance = np.linalg.norm(now[:, :, None, :3] - now[:, None, :, :3], axis=3)
    close = np.exp(-distance / 700) * foe
    los = foe & wall & ~smoke
    motion = now[:, :, :3] - x[:, 1, :, :3]
    advance = (motion[:, :, None] * (now[:, None, :, :3] - now[:, :, None, :3])).sum(-1) / distance.clip(min=1)
    position = np.c_[
        base,
        team(press),
        peak(press),
        close.max((1, 2)),
        close.sum((1, 2)),
        los.sum((1, 2)),
        (wall & foe & smoke).sum((1, 2)),
    ]
    move = np.c_[
        position,
        team(np.linalg.norm(motion, axis=2)),
        peak((close * advance).max(2)),
        team(prior[:, :, 0]),
        team(prior[:, :, 1]),
        team(prior[:, :, 2]),
    ]
    models = dict(resources=base, place=position, motion=move)

    def aiming(theta):
        aim = np.exp(-theta / 17)
        return np.c_[move, peak((close * aim).max(2)), peak((los * aim).max(2))]

    models["aim"] = aiming(angle)
    old = now.copy()
    old[:, :, 3:5] = x[:, 0, :, 3:5]
    models["stale"] = aiming(degrees(old))
    old[:, :, 3:5] = now[i[:, None], peer, 3:5]
    models["peer"] = aiming(degrees(old))
    blind = now[:, :, 14].clip(0, 4) / 4

    def onset(v):
        sight = np.exp(-angle / 17) * los
        return np.c_[
            models["aim"],
            team(v),
            peak(v),
            peak((close * v[:, None, :]).max(2)),
            peak((sight * v[:, None, :]).max(2)),
            peak((sight * (1 - v[:, :, None])).max(2)),
        ]

    models["live"] = onset(blind)
    models["prior"] = onset(x[:, 3, :, 14].clip(0, 4) / 4)
    models["swap"] = onset(blind[i[:, None], peer])
    return r, tick, y, models


def fit(x, y, c):
    model = LogisticRegression(C=c, max_iter=300).fit(x, y)
    assert max(model.n_iter_) < 300
    return model


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, y, models = inputs()
    win = d.win.to_numpy(int)[r]
    flag = np.eye(3)[y, 1:]
    first = np.r_[True, r[1:] != r[:-1]]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        got = np.zeros(len(r), int)
        hit = {k: np.zeros((len(r), 3)) for k in models}
        pred = {k: np.zeros(len(r)) for k in [*models, "joint", "short"]}
        for a, b in sets(d, n, r, split):
            got[b] += 1
            for key, z in models.items():
                sc = StandardScaler().fit(z[a])
                train, test = sc.transform(z[a]), sc.transform(z[b])
                hit[key][b] = fit(train, y[a], 0.025).predict_proba(test)
                pred[key][b] = fit(train, win[a], 0.01).predict_proba(test)[:, 1]
                if key in ("live", "resources"):
                    code = "joint" if key == "live" else "short"
                    m = fit(np.c_[train, 4 * flag[a]], win[a], 0.01)
                    values = np.stack(
                        [m.predict_proba(np.c_[test, np.tile(v, (b.sum(), 1))])[:, 1] for v in 4 * np.eye(3)[:, 1:]],
                        axis=1,
                    )
                    if key == "resources":
                        basic = values
                    else:
                        pred[code][b] = (hit["live"][b] * values).sum(1)
                        pred["short"][b] = (hit["live"][b] * basic).sum(1)
        np.testing.assert_array_equal(got, use)
        np.savez_compressed(
            OUT / f"popwin-{split}-local.npz", r=r[use], tick=tick[use], p=hit["live"][use], win=pred["short"][use]
        )
        for scope, m in (("all", use), ("first", use & first)):
            diff = setup(d, r[m])
            for task, f in (("hit", hit), ("win", pred)):
                labels = np.eye(3)[y[m]] if task == "hit" else win[m, None]
                loss = {k: ((v[m].reshape(len(labels), -1) - labels) ** 2).sum(1) for k, v in f.items()}
                refs = dict(
                    resources="resources",
                    place="resources",
                    motion="place",
                    aim="motion",
                    stale="motion",
                    peer="motion",
                    live="aim",
                    prior="aim",
                    swap="aim",
                    joint="live",
                    short="resources",
                )
                for key, l in loss.items():
                    ref = refs[key]
                    rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            model=key,
                            ref=ref,
                            n=m.sum(),
                            brier=l.mean(),
                            **diff(loss[ref] - l),
                        )
                    )
                for ref, key in (
                    ("stale", "aim"),
                    ("peer", "aim"),
                    ("prior", "live"),
                    ("swap", "live"),
                    ("resources", "live"),
                    ("live", "short"),
                ):
                    if key in loss:
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=task,
                                model=key,
                                ref=ref,
                                n=m.sum(),
                                brier=loss[key].mean(),
                                **diff(loss[ref] - loss[key]),
                            )
                        )
    df = pd.DataFrame(rows)
    df.round(8).to_csv(OUT / "popwin.csv", index=False)
    print(df.query("scope=='all' and model in ('live','short','joint')").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
