"""Predict a pickup and the survivor who gets it at carrier death.

All retained death ticks enter the six-way score. The recipient fit
uses only successful pickups on training series and assigns probabilities
to every living attacker on held series. Non-pickup before the horizon
includes round endings. No future player state is used for eligibility.
Predicted travel axes end at the last living carrier pose. Development.
"""

import numpy as np
import pandas as pd
from gapdouble16 import setup
from gaplanehold16 import transfer
from history16 import OUT, development, folds, load_forecasts
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from social16 import peer_index


def design():
    with np.load(OUT / "recovergrid-local.npz") as z:
        r, tick, who, clock, x = [z[k] for k in ("r", "tick", "who", "clock", "x")]
    with np.load(OUT / "recoverfield-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        np.testing.assert_array_equal(z["tick"], tick)
        pos, site, line, route, wall, smoke, angle, live, _ = [
            z[k] for k in ("poses", "site", "line", "route", "wall", "smoke", "angle", "live", "marker")
        ]
    rows = np.arange(len(r))
    count = live.reshape(-1, 2, 5).sum(2)
    now = x[:, -1]
    stats = (now[:, :, 5:8] * live[:, :, None]).reshape(-1, 2, 5, 3).sum(2)
    core = np.c_[clock, (clock - 80).clip(min=0), count, stats[:, 0] - stats[:, 1]]
    state = np.c_[core, np.exp(-site / 900)]
    visible = wall & ~smoke
    gaze = np.exp(-angle / 22)
    sees = visible[rows, :, who] * live
    watches = gaze[rows, :, who] * sees
    step = pos[:, -1] - pos[:, 1]
    speed = np.linalg.norm(step, axis=2)
    speed0 = np.linalg.norm(pos[:, 1] - pos[:, 0], axis=2)
    walk = ((line[:, 1] - line[:, -1]) / 125).clip(-1, 1)
    old = ((line[:, 0] - line[:, 1]) / 125).clip(-1, 1)
    health = now[:, :, 5] / 100
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    peer = peer_index(live)
    dr = route[:, -1]
    dl = line[:, -1]
    distance = np.linalg.norm(pos[:, -1, :, None] - pos[:, -1, None], axis=3)
    rivals = live[:, None, :] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    threat = (np.exp(-distance / 1000) * visible.transpose(0, 2, 1) * gaze.transpose(0, 2, 1) * rivals).max(2)
    contact = (np.exp(-distance / 1000) * visible * rivals).max(2)

    def player(*items):
        return np.stack(items, axis=2) * live[:, :, None]

    def location(d):
        return player(np.log1p(d), np.exp(-d / 220), np.exp(-d / 900))

    place = location(dr)
    move = player(walk, speed.clip(max=130) / 130)
    combat = player(health, ready, watches, sees, threat, contact)

    def combine(*parts):
        return np.concatenate(parts, axis=2)

    def wrong(p):
        return p[rows[:, None], peer]

    offer = dict(
        line=location(dl),
        route=place,
        earlier=location(route[:, 0]),
        move=combine(place, move),
        lag=combine(place, player(old, speed0.clip(max=130) / 130)),
        other_move=combine(place, wrong(move)),
        combat=combine(place, move, combat),
        other=combine(place, move, wrong(combat)),
    )

    def pressure(l):
        near = np.exp(-l / 650) * live
        tight = np.exp(-l / 180) * live
        t, b = near[:, :5], near[:, 5:]
        return np.c_[state, t.max(1), t.sum(1), b.max(1), b.sum(1), tight[:, :5].max(1), tight[:, 5:].max(1)]

    base = pressure(dr)
    w = np.exp(-dr / 700) * live

    def pool(a):
        v = w[:, :, None] * a
        return np.c_[v[:, :5].sum(1), v[:, 5:].sum(1)]

    motion = np.c_[base, pool(move)]
    scope = dict(
        roster=core,
        status=state,
        route=base,
        line=pressure(dl),
        earlier=pressure(route[:, 0]),
        ally=base[:, list(range(state.shape[1])) + [-6, -5, -2]],
        move=motion,
        lag=np.c_[base, pool(player(old, speed0.clip(max=130) / 130))],
        other_move=np.c_[base, pool(wrong(move))],
        combat=np.c_[motion, pool(combat)],
        other=np.c_[motion, pool(wrong(combat))],
    )
    assert all(np.isfinite(x).all() for x in [*offer.values(), *scope.values()])
    return r, tick, live, scope, {k: z[:, :5] for k, z in offer.items()}


def labels():
    with np.load(OUT / "recovergrid-local.npz") as z:
        wait, who = z["wait"], z["picker"]
    np.testing.assert_array_equal(who >= 0, wait > 0)
    return wait, who


def binary(x, y, a, b):
    sc = StandardScaler().fit(x[a])
    fit = LogisticRegression(C=0.04, max_iter=300).fit(sc.transform(x[a]), y[a])
    assert fit.n_iter_.max() < 300
    return fit.predict_proba(sc.transform(x[b]))[:, 1]


def rank(x, who, ok, a, b):
    sc = StandardScaler().fit(x[a][ok[a]])
    values = sc.transform(x.reshape(-1, x.shape[2])).reshape(x.shape)
    train = values[a]
    i = np.arange(len(train))
    assert ok[a][i, who[a]].all()

    def objective(beta):
        p = softmax(np.where(ok[a], train @ beta, -np.inf), axis=1)
        loss = -np.log(p[i, who[a]]).sum() + 3 * (beta @ beta)
        p[i, who[a]] -= 1
        return loss, np.einsum("ij,ijk->k", p, train) + 6 * beta

    fit = minimize(objective, np.zeros(x.shape[2]), method="L-BFGS-B", jac=True)
    assert fit.success
    return softmax(np.where(ok[b], values[b] @ fit.x, -np.inf), axis=1)


def predict(d, n, r, live, team, individual, wait, who, seconds, split):
    target = (wait > 0) & (wait <= 64 * seconds)
    use = (r >= n) == (split == "extra")
    prob = {k: np.full(len(r), np.nan) for k in team}
    ids = {k: np.full((len(r), 5), np.nan) for k in individual}
    ok = live[:, :5]
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        assert np.isnan(prob["route"][b]).all() and np.isnan(ids["route"][b]).all()
        for k, x in team.items():
            prob[k][b] = binary(x, target, a, b)
        for k, x in individual.items():
            ids[k][b] = rank(x, who, ok, a & target, b)
    assert all(np.array_equal(np.isfinite(x), use) for x in prob.values())
    for v in ids.values():
        assert np.array_equal(np.isfinite(v).all(1), use)
        np.testing.assert_allclose(v[use].sum(1), 1)
        assert not v[use][~ok[use]].any()
    ids["uniform"] = ok / ok.sum(1, keepdims=True)
    ids["swap"] = ids["combat"][np.arange(len(r))[:, None], peer_index(live)[:, :5]]
    return use, target[use], {k: v[use] for k, v in prob.items()}, {k: v[use] for k, v in ids.items()}


def joint(p, s):
    return np.c_[1 - p, s * p[:, None]]


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    r, tick, live, team, individual = design()
    wait, who = labels()
    rows = []
    for split in ("maps", "teams", "extra"):
        saved = {}
        for seconds in (2, 5, 10, 20, 115):
            use, target, p, s = predict(d, n, r, live, team, individual, wait, who, seconds, split)
            idx = r[use]
            y = np.where(target, who[use] + 1, 0)
            choices = target & (live[use, :5].sum(1) > 1)
            diff = setup(d, idx)
            for k, v in p.items():
                saved[f"p{seconds}_" + k] = v
            for k, v in s.items():
                saved[f"s{seconds}_" + k] = v
            for task in ("pickup", "joint", "recipient"):
                if task == "pickup":
                    score = p
                    loss = {k: (a - target) ** 2 for k, a in p.items()}
                else:
                    fixed = task == "recipient"
                    score = {k: joint(p["combat" if fixed or k not in p else k], v) for k, v in s.items()}
                    loss = {k: ((a - np.eye(6)[y]) ** 2).sum(1) for k, a in score.items()}
                for k, v in score.items():
                    row = dict(
                        split=split,
                        seconds=seconds,
                        task=task,
                        model=k,
                        n=len(idx),
                        events=target.sum(),
                        choices=choices.sum(),
                        rate=target.mean(),
                        brier=loss[k].mean(),
                    )
                    if task == "pickup":
                        row["forecast"] = v.mean()
                    else:
                        row["accuracy"] = (v.argmax(1) == y).mean()
                        row["top"] = (s[k][choices].argmax(1) == who[use][choices]).mean()
                        row["best"] = s[k][choices].max(1).mean()
                        if k == "uniform":
                            row["top"] = row["best"]
                    for ref in ["roster", "ally", "line", "route", "move", "other", "uniform"]:
                        if ref in loss:
                            row.update({ref + "_" + b: c for b, c in diff(loss[ref] - loss[k]).items()})
                    rows.append(row)
        np.savez_compressed(OUT / f"recoverrace-{split}-local.npz", r=idx, tick=tick[use], **saved)
        print(split, len(idx), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "recoverrace.csv", index=False)
    print(out.query("split=='maps' and seconds==5 and task=='pickup'").iloc[:, :14].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
