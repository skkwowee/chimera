"""Will both sides arrive? Compare coordinated and separate movement forecasts.

Predict a T group (two or more movers) and a CT approach (one or more)
to the same cutoff site. Model CT involvement conditional on a T group
using only outer training labels. Average over both possible T outcomes.
Equal snapshot scores, with series resampling. The factorization is a
probability model, not evidence that the Ts moved first. A player anchor
must be alive and have enough path left at cutoff to qualify.
"""

import numpy as np
import pandas as pd
from commitwave16 import data, many, sets, setup
from history16 import OUT, development, load_forecasts
from scipy.special import expit
from sklearn.linear_model import LogisticRegression


def summarize(g):
    path = g["route"]
    n = len(path)
    live = g["live"]
    c = g["carrier"]
    room = live & (path[:, 0] >= 300)
    mass = np.exp(-path / 1200) * live[:, None]
    speed = g["stride"][:, -2:].mean(1)
    step = g["step"][:, :, -1]
    advance = (step[:, 0] - 0.5 * step[:, 1]).clip(-1, 1)
    focus = mass[:, 0]
    stride = (g["step"][:, 0, 0] - 0.5 * g["step"][:, 1, 0]).clip(-1, 1)
    cap = live * (g["health"] + g["gear"]) / 2

    def sides(v):
        return v.reshape(n, 2, 5).sum(2)

    def best(v):
        z = np.sort((v * room).reshape(n, 2, 5), axis=2)
        return np.c_[z[:, 0, -2], z[:, 1, -1]]

    room_count = sides(room)
    possible = room_count >= np.array([2, 1])[None]
    sec = g["clock"] / 100
    state = np.c_[
        sec,
        sec**3,
        sides(live),
        room_count,
        sides(cap),
        sides(focus),
        sides(mass[:, 1]),
        best(focus),
        sides(focus * cap),
        c.any(1),
        (focus * c).sum(1),
        g["confidence"],
    ]
    motion = np.c_[
        state,
        sides(speed * room),
        sides(advance * room),
        best(advance),
        best(stride),
        sides(focus * advance * room),
        sides((advance > 0.45) * room),
        sides(speed * advance * room),
        (advance * c).sum(1),
    ]
    v = g["align"]

    def orientation(k):
        a = v[:, 0, :, k]
        move = v[:, 0, :, 3]
        return np.c_[
            motion,
            sides(a * room),
            best(a),
            sides(a * room * focus),
            sides(v[:, 1, :, k] * room),
            best(move),
            sides(move * room),
            sides((a > 0.7) * room),
            sides(a * speed * room),
        ]

    aim = orientation(0)
    cues = g["signals"][:, 1]
    team = cues.reshape(n, 2, 5, -1).sum(2).reshape(n, -1)
    # Compress step radius, shot proximity, estimated sight and own activity.
    event = cues[:, :, :3].sum(2)
    own = cues[:, :, 3:].sum(2)

    def link(z):
        return np.c_[sides(room * z), sides(room * z * advance)]

    full = np.c_[aim, team, link(event), link(own)]
    return dict(state=state, motion=motion, aim=aim, wrong=orientation(1), lag=orientation(2), full=full), possible


def fitlog(x, y, c=0.04):
    model = LogisticRegression(C=c, solver="newton-cholesky", max_iter=60, tol=2e-6).fit(x, y)
    assert model.n_iter_.max() < 60
    return model


def branch(x, labels, a, b, possible):
    n = len(x[b])
    first, second = labels.T

    def pred(j, y):
        use = a & possible[:, j]
        return fitlog(x[use], y[use]).predict_proba(x[b])[:, 1] * possible[b, j]

    push = pred(0, first)
    guard = pred(1, second)
    use = a & possible[:, 1]
    f = fitlog(np.c_[x[use], first[use] * 3], second[use])
    s = x[b] @ f.coef_[0, :-1] + f.intercept_[0]
    p, q = (expit(s + k * f.coef_[0, -1]) * possible[b, 1] for k in [0, 3])
    joint = np.c_[(1 - push) * (1 - p), push * (1 - q), (1 - push) * p, push * q]
    assert joint.shape == (n, 4)
    return joint, guard


def decode(p):
    return np.c_[p[:, 1] + p[:, 3], p[:, 2] + p[:, 3], p[:, 3]]


def independent(t, b):
    return np.c_[(1 - t) * (1 - b), t * (1 - b), (1 - t) * b, t * b]


def labels(t):
    return np.c_[t["aim"][:, :5].sum(1) >= 2, t["aim"][:, 5:].any(1)]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    g, t = data()
    r = t["r"]
    forms, possible = summarize(g)
    y = labels(t)
    assert not (y & ~possible).any()
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        index = r[use]
        p = {k: np.zeros((len(r), 4)) for k in [*forms, "separate"]}
        for a, b in sets(d, n, r, split):
            for k, x in forms.items():
                p[k][b], guard = branch(x, y, a, b, possible)
                if k == "full":
                    p["separate"][b] = independent(decode(p[k][b])[:, 0], guard)
        bank = {k: v[use] for k, v in p.items()}
        with np.load(OUT / f"commitwave-0-{split}-local.npz") as z:
            np.testing.assert_array_equal(index, z["r"])
            push = many(z["full"])
        with np.load(OUT / f"commitwave-1-{split}-local.npz") as z:
            np.testing.assert_array_equal(index, z["r"])
            guard = 1 - (1 - z["full"]).prod(1)
        bank["players"] = independent(push, guard)
        index_y = y[use] @ np.array([1, 2])
        truth = np.eye(4)[index_y]
        for q in bank.values():
            np.testing.assert_allclose(q.sum(1), 1)
            assert not ((decode(q)[:, :2] > 1e-10) & ~possible[use]).any()
        np.savez(OUT / f"commitjoint-{split}-local.npz", r=index, **bank)
        diff = setup(d, index)
        controls = [
            ("motion", "state"),
            ("aim", "motion"),
            ("aim", "wrong"),
            ("aim", "lag"),
            ("full", "aim"),
            ("full", "motion"),
            ("full", "players"),
            ("full", "separate"),
            ("separate", "players"),
        ]
        for k, ctrl in controls:
            for j, task in enumerate(["push", "reinforce", "both", "joint"]):

                def outcome(v, j=j):
                    return v if j == 3 else decode(v)[:, j : j + 1]

                actual = outcome(truth)
                forecast = outcome(bank[k])
                loss = ((forecast - actual) ** 2).sum(1)
                ref = ((outcome(bank[ctrl]) - actual) ** 2).sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        n=len(index),
                        model=k,
                        ref=ctrl,
                        rate=actual.mean() if j < 3 else None,
                        forecast=forecast.mean() if j < 3 else None,
                        brier=loss.mean(),
                        base=ref.mean(),
                        **diff(ref - loss),
                    )
                )
        print(split, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitjoint.csv", index=False)
    print(df.query("split=='maps' and task=='joint'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
