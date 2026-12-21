"""Release-time prediction of fast C4 transfers between teammates.

The first pickup must be by another player within the next two seconds,
before subsequent drops, planting or round end. No pickup, self-pickup
and late pickup share the residual branch. Fit binary transfer and
conditional recipient probabilities, then score the six outcomes jointly.
Use current survivors for all historical controls. Development only.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from recoverrace16 import binary, joint, rank
from social16 import peer_index


def releases():
    with np.load(OUT / "tossgrid-local.npz") as z:
        np.testing.assert_array_equal(z["lags"], [64, 32, 1, 0])
        r, tick, x, who, clock, present = [z[k] for k in ["r", "tick", "x", "who", "clock", "present"]]
    i = np.arange(len(r))
    live = x[:, -1, :, 5] > 0
    assert live[i, who].all()
    # Missing histories imply zero added displacement for current survivors.
    for j in [0, 1, 2]:
        lost = live & ~present[:, j]
        x[:, j][lost] = x[:, -1][lost]
    mates = live.copy()
    mates[:, 5:] = False
    mates[i, who] = False
    return r, tick, x, who, clock, live, mates[:, :5]


def labels():
    with np.load(OUT / "tossgrid-local.npz") as z:
        c, w, p = z["who"], z["wait"], z["picker"]
    assert ((w > 0) == (p >= 0)).all()
    return (w > 0) & (w <= 128) & (c != p), w, p


def unit(degrees):
    a = np.deg2rad(degrees)
    return np.stack([np.cos(a), np.sin(a)], axis=-1)


def inputs(x, c, t, live, ok):
    i = np.arange(len(c))
    dist = x[:, -1, :5, :3] - x[i, -1, c, :3][:, None]
    d = np.linalg.norm(dist, axis=2)
    direct = dist[:, :, :2] / np.linalg.norm(dist[:, :, :2], axis=2, keepdims=True).clip(min=1)
    near = np.exp(-d / 250)
    clock = np.c_[t, np.minimum(t, 12), t <= 10, np.maximum(t - 80, 0), live[:, :5].sum(1), live[:, 5:].sum(1)]
    peer = peer_index(np.c_[ok, live[:, 5:]])[:, :5]
    neighbor = np.where(ok, d, np.inf).argmin(1)

    def block(*a):
        return np.stack(a, axis=2) * ok[:, :, None]

    def pool(z):
        return np.c_[z.max(1), z.sum(1), z[i, neighbor]]

    location = block(np.log1p(d), near, np.exp(-d / 90), abs(dist[:, :, 2]).clip(max=200) / 100)
    base = np.c_[clock, pool(location)]
    recent = x[:, -1, :5, :2] - x[:, 1, :5, :2]
    prior = x[:, 1, :5, :2] - x[:, 0, :5, :2]

    def face(a):
        gaze = unit(a)
        cosine = (gaze[:, None] * direct).sum(2)
        marker = dist[:, :, :2] - 120 * gaze[:, None]
        gap = np.linalg.norm(marker, axis=2)
        return block(cosine, np.exp((cosine - 1) * 8) * near, np.exp(-gap / 125))

    release = face(x[i, -1, c, 3])
    angle = face(x[i, -2, c, 3])

    def behavior(v, yaw):
        approach = -(direct * v).sum(2) / 125
        toward = -(direct * unit(yaw)).sum(2)
        speed = np.linalg.norm(v, axis=2).clip(max=150) / 125
        return np.stack([approach.clip(-1, 1), speed, toward], axis=2)

    def relative(q):
        # Hold receiver position fixed, vary movement and heading assignment.
        w = release[:, :, 1]
        return np.concatenate([near[:, :, None] * q, w[:, :, None] * q], axis=2) * ok[:, :, None]

    current = behavior(recent, x[:, -1, :5, 3])
    prior_q = behavior(prior, x[:, 1, :5, 3])
    shifted = behavior(recent[i[:, None], peer], x[i[:, None], -1, peer, 3])

    def owner(a):
        return np.concatenate([location, a], axis=2)

    def extend(q):
        return owner(np.concatenate([release, relative(q)], axis=2))

    individual = dict(
        distance=location,
        release=owner(release),
        before=owner(angle),
        lag=owner(face(x[i, 1, c, 3])),
        wrong=owner(face(x[i, -1, neighbor, 3])),
        move=extend(current),
        old_move=extend(prior_q),
        other_move=extend(shifted),
    )
    team = dict(clock=clock, distance=base)
    for k, z in individual.items():
        if k != "distance":
            team[k] = np.c_[base, pool(z[:, :, location.shape[2] :])]
    assert all(np.isfinite(v).all() for v in [*team.values(), *individual.values()])
    return team, individual


def predict(d, n, r, team, individual, ok, y, p, split):
    use = (r >= n) == (split == "extra")
    prob = {k: np.full(len(r), np.nan) for k in team}
    ids = {k: np.full((len(r), 5), np.nan) for k in individual}
    active = ok.any(1)
    assert ok[np.flatnonzero(y), p[y]].all()
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr) & active, np.isin(r, te) & active
        if not b.any():
            continue
        assert np.isnan(prob["distance"][b]).all()
        for key, x in team.items():
            prob[key][b] = binary(x, y, a, b)
        for key, x in individual.items():
            ids[key][b] = rank(x, p, ok, a & y, b)
    for v in [*prob.values(), *ids.values()]:
        assert np.array_equal(np.isfinite(v).reshape(len(r), -1).all(1), use & active)
        v[~active] = 0
    cond = {k: v[use] for k, v in ids.items()}
    cond["clock"] = ok[use] / ok[use].sum(1, keepdims=True).clip(min=1)
    pred = {k: joint(v[use], cond[k]) for k, v in prob.items()}
    for v in pred.values():
        np.testing.assert_allclose(v.sum(1), 1)
        assert not v[:, 1:][~ok[use]].any()
    return use, pred


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, x, c, t, live, ok = releases()
    y, w, p = labels()
    team, individual = inputs(x, c, t, live, ok)
    rows = []
    for split in ("maps", "teams", "extra"):
        use, v = predict(d, n, r, team, individual, ok, y, p, split)
        idx = r[use]
        np.savez_compressed(OUT / f"tosschoice-{split}-local.npz", r=idx, tick=tick[use], **v)
        a = np.where(y[use], 1 + p[use], 0)
        for scope, m in dict(
            all=idx >= 0,
            early=t[use] <= 10,
            later=t[use] > 10,
            late=t[use] >= 40,
            multiple=ok[use].sum(1) >= 2,
            ten=live[use].all(1),
        ).items():
            diff = setup(d, idx[m])
            chosen = m & (a > 0) & (ok[use].sum(1) >= 2)
            for task in ("joint", "any"):
                truth = np.eye(6)[a[m]]
                loss = {
                    k: ((z[m] - truth) ** 2).sum(1) if task == "joint" else (z[m, 0] - truth[:, 0]) ** 2
                    for k, z in v.items()
                }
                for k, z in v.items():
                    row = dict(
                        split=split,
                        scope=scope,
                        task=task,
                        model=k,
                        n=m.sum(),
                        events=(a[m] > 0).sum(),
                        choices=chosen.sum(),
                        rate=(a[m] > 0).mean(),
                        forecast=1 - z[m, 0].mean(),
                        brier=loss[k].mean(),
                        accuracy=(a[m] == z[m].argmax(1)).mean(),
                        top=(z[chosen, 1:].argmax(1) == p[use][chosen]).mean()
                        if k != "clock"
                        else (1 / ok[use][chosen].sum(1)).mean(),
                    )
                    for ref in ("distance", "release", "lag", "wrong", "move", "other_move"):
                        row.update({ref + "_" + key: b for key, b in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
        print(split, len(idx), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tosschoice.csv", index=False)
    print(df.query("split=='maps' and scope=='all' and task=='joint'").iloc[:, :15].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
