"""Forecast a plant after the observed kill and value it in round odds.

Score all preplant windows with survivors on both teams. The two
objectives come from fixed map metadata. A missing live carrier has
no imputed location. Keep a separate indicator for carrier death this
tick. Pair teammates and defenders with the same region or exchange
the two defense assignments. Evaluate straight-line, old position,
movement and wrong-carrier refits on identical clocks. Development.
"""

import numpy as np
import pandas as pd
from gapcornerval16 import scenarios
from gapdouble16 import setup
from gapfresh16 import rotate
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, t):
    with np.load(OUT / "gapradar-local.npz") as z:
        r, dist, live = z["r"], z["dist"], z["live"]
        np.testing.assert_array_equal(z["lags"], [128, 64, 32, 0])
    with np.load(OUT / "gapcarrier-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        carrier = z["carrier"]
        plant = z["planted"][:, -1]
        zone = (carrier[:, -1] & z["zone"][:, -1]).any(1)
        proxy = z["planting"][:, -1].any(1)
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        now = z["x"][:, -1]
        fire = z["fire"].sum(1)
    np.testing.assert_array_equal(live, now[..., 5] > 0)
    np.testing.assert_array_equal(plant, now[..., 13].max(1) > 0)
    rows = np.arange(len(r))
    count = live.reshape(-1, 2, 5).sum(2)
    active = ~plant & (count.min(1) > 0)
    c = carrier[:, -1]
    assert not (c & ~live).any() and not c[:, 5:].any()
    known = c.sum(1) == 1
    who = c.argmax(1)
    died = carrier[rows, 0, t["victim"][r]]
    state, survivors = scenarios(r)
    np.testing.assert_array_equal(survivors, live)
    clock = d.seconds.to_numpy()[r] + t["first_tick"][r] / 64
    # On this subset the phase is constant and the original killer is observable.
    x = np.c_[clock, (clock - 80).clip(min=0), t["killer"][r] // 5, state[:, 0]]
    ids = np.c_[x, known, died, zone, proxy]
    other = rotate(live)[rows, who]
    assert (live[rows[known], other[known]]).all()

    def profile(pos, owner, flip=False):
        # Pool by site without using the future site to order features.
        close = np.exp(-pos / 850) * live[:, None, :]
        near = close[:, :, :5].sum(2)
        guard = close[:, :, 5:].sum(2)
        front = close[:, :, :5].max(2)
        counter = close[:, :, 5:].max(2)
        if flip:
            guard, counter = guard[:, ::-1], counter[:, ::-1]
        hold = close[rows, :, owner] * known[:, None]
        length = pos[rows, :, owner].min(1) * known
        margin = near - guard
        team = np.c_[
            front.max(1), near.max(1), near.min(1), guard.max(1), guard.min(1), margin.max(1), (front - counter).max(1)
        ]
        link = np.c_[
            length, hold.max(1), hold.min(1), (hold * near).sum(1), (hold * guard).sum(1), (hold * counter).sum(1)
        ]
        return team, link

    pos = dist[:, :, -1, :, 0]
    team, link = profile(pos, who)

    def full(p, slot, swap=False):
        return np.column_stack([ids, *profile(p, slot, swap)])

    route = np.c_[ids, team, link]

    def movement(from_id, to_id, owner):
        delta = (dist[:, :, from_id, :, 0] - dist[:, :, to_id, :, 0]).clip(-250, 250) / 250
        weight = live[:, None, :] * np.exp(-pos / 1000)
        attack = (delta[:, :, :5] * weight[:, :, :5]).sum(2)
        guard = (delta[:, :, 5:] * weight[:, :, 5:]).sum(2)
        focus = weight[rows, :, owner] * known[:, None]
        return np.c_[
            (focus * delta[rows, :, owner]).sum(1),
            (focus * attack).sum(1),
            (focus * guard).sum(1),
            attack.max(1),
            guard.max(1),
            (attack - guard).max(1),
        ]

    progress = movement(1, 3, who)
    # Pressure on the region closest to the observed carrier.
    priority = pos[rows, :, who].argmin(1)
    focus = np.exp(-pos[rows, priority] / 900) * live * known[:, None]
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        seen = z["possible"][:, -1].any(2)
        sound = z["step"].any((1, 2))
        blind = z["flash"][:, -1] > 0
        smoke = z["smoke"][:, -1].any(2)

    def actions(peer):
        values = []
        for q in (seen, sound, fire > 0, blind, smoke):
            v = focus * q[rows[:, None], peer]
            values.extend([v[:, :5].sum(1), v[:, 5:].sum(1)])
        return np.column_stack(values)

    forms = dict(
        roster=x,
        status=ids,
        team=np.c_[ids, team],
        link=np.c_[ids, link],
        route=route,
        straight=full(dist[:, :, -1, :, 1], who),
        earlier=full(dist[:, :, 0, :, 0], who),
        wrong=full(pos, other),
        opposite=full(pos, who, True),
        move=np.c_[route, progress],
        prior_move=np.c_[route, movement(0, 1, who)],
        other_move=np.c_[route, movement(1, 3, other)],
        cues=np.c_[route, progress, actions(np.broadcast_to(np.arange(10), live.shape))],
        swapped=np.c_[route, progress, actions(rotate(live))],
    )
    assert all(np.isfinite(v).all() for v in forms.values())
    info = dict(known=known, zone=zone, died=died, first=count.sum(1) == 9, proxy=proxy, clock=clock, live=live)
    return r[active], {k: v[active] for k, v in forms.items()}, {k: v[active] for k, v in info.items()}


def labels(d, r, t):
    # Label creation is separate from design. Match to raw tick deltas.
    with np.load(OUT / "plantregion-local.npz") as z:
        delay = z["delay"][r] - t["first_tick"][r] / 64
    assert (delay > 0).all()
    return delay, d.win.to_numpy()[r]


def pair_fit(x, label, y, a, b):
    x = x[:, np.ptp(x[a], axis=0) > 0]
    sc = StandardScaler().fit(x[a])
    train = sc.transform(x[a])
    test = sc.transform(x[b])

    def fit(u, z, v):
        model = LogisticRegression(C=0.03, max_iter=500).fit(u, z)
        assert model.n_iter_.max() < 500
        return model.predict_proba(v)[:, 1]

    p = fit(train, label[a], test)
    direct = fit(train, y[a], test)
    # Let the same state have two values depending on which branch occurs.
    values = fit(
        np.c_[train, label[a] * 3], y[a], np.vstack((np.c_[test, np.zeros(b.sum())], np.c_[test, np.full(b.sum(), 3)]))
    )
    return np.c_[p, direct, values.reshape(2, -1).T]


def estimate(d, n, r, forms, delay, y, split, seconds=20):
    use = (r >= n) == (split == "extra")
    table = {k: np.full((len(r), 4), np.nan) for k in forms}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        a, b = np.isin(r, tr), np.isin(r, te)
        if not b.any():
            continue
        for k, v in table.items():
            assert np.isnan(v[b]).all()
            v[b] = pair_fit(forms[k], delay <= seconds, y, a, b)
    assert all(np.array_equal(np.isfinite(z).all(1), use) for z in table.values())
    return {k: v[use] for k, v in table.items()}


def mixture(v, prob):
    return v[:, 2] * (1 - prob) + v[:, 3] * prob


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r, forms, _ = design(d, t)
    delay, y = labels(d, r, t)
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        idx = r[use]
        table = estimate(d, n, r, forms, delay, y, split)
        np.savez_compressed(OUT / f"gapmarch-{split}-local.npz", r=idx, **table)
        with np.load(OUT / f"gapobject-{split}-local.npz") as z:
            pos = np.searchsorted(z["r"], idx)
            np.testing.assert_array_equal(z["r"][pos], idx)
            base = z["roster_direct"][pos]
            old = z["roster_actual"][pos]
        diff = setup(d, idx)
        for task in ("plant", "direct", "joint", "fixed"):
            target = (delay[use] <= 20) if task == "plant" else y[use]
            pred = {}
            for k, v in table.items():
                p, direct = v[:, :2].T
                pred[k] = dict(plant=p, direct=direct, joint=mixture(v, p), fixed=mixture(table["roster"], p))[task]
            if task != "plant":
                pred.update(existing=base, victim=old)
            loss = {k: (v - target) ** 2 for k, v in pred.items()}
            for key, v in pred.items():
                row = dict(
                    split=split,
                    task=task,
                    model=key,
                    n=len(idx),
                    brier=loss[key].mean(),
                    rate=target.mean(),
                    forecast=v.mean(),
                )
                for ref in (
                    "roster",
                    "status",
                    "team",
                    "route",
                    "wrong",
                    "opposite",
                    "move",
                    "swapped",
                    "existing",
                    "victim",
                ):
                    if ref in loss:
                        row.update({ref + "_" + k: w for k, w in diff(loss[ref] - loss[key]).items()})
                rows.append(row)
        print(split, len(idx), flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gapmarch.csv", index=False)
    print(out.query("split=='maps' and task=='plant'").iloc[:, :15].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
