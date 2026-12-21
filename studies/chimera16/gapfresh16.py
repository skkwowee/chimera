"""Resolve the next two seconds at the end of the opening kill tick.

Use fresh replay state for every survivor. Pool directed pair features
within each of four roles. Keep the original identity and through-kill
hit history fixed. Reassign facing among live teammates while keeping
position fixed. Lagged poses use today's surviving roster. The stale
reference replicates gaplive16. No future inputs for end-of-tick forecasts.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapdouble16 import setup
from gaplanehold16 import transfer
from gaplive16 import design
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def roles(live, killer):
    slots = np.arange(10)[None, :]
    mine = live & (slots // 5 == killer[:, None] // 5)
    leader = slots == killer[:, None]
    ally = mine & ~leader
    opponent = live & ~mine
    assert (leader <= live).all()
    return [
        u[:, :, None] & v[:, None, :]
        for u, v in [(leader, opponent), (ally, opponent), (opponent, leader), (opponent, ally)]
    ]


def rotate(live):
    slots = np.arange(10)
    peer = np.broadcast_to(slots, live.shape).copy()
    for n in range(4, 0, -1):
        other = 5 * (slots // 5) + (slots + n) % 5
        peer = np.where(live[:, other], other, peer)
    return peer


def maximum(masks, *args):
    return np.column_stack([(a * mask).max((1, 2)) for mask in masks for a in args])


def geometry(masks, x, orient):
    tmp = x.copy()
    tmp[:, :, 3:5] = orient
    align = np.exp(-degrees(tmp) / 15)
    pos = x[:, :, :3]
    near = np.exp(-np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3) / 700)
    return maximum(masks, near, align, align * near)


def fresh(d, h, t, r):
    prev, allowed = design(d, h, t, r)
    old = prev["history"]
    with np.load(OUT / "gaplivecache-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        x, fire, lag = z["x"], z["fire"], z["lags"]
    live = h[r, -1, :, 5] > 0
    k = np.arange(len(r))
    live[k, t["victim"][r]] = False

    # No interpolation from a later pose for missing lagged frames.
    last = np.maximum.accumulate(np.where(x[..., 5] > 0, np.arange(len(lag))[None, :, None], -1), axis=1)

    def sample(age):
        j = np.flatnonzero(lag == age).item()
        cached = last[:, j]
        assert (cached[live] >= 0).all()
        assert (lag[cached[live]] >= age).all()
        print("ticks before opening", age, "older survivor poses", int((live & (cached != j)).sum()), flush=True)
        return x[k[:, None], cached.clip(min=0), np.arange(10)]

    now = sample(0)
    a = t["killer"][r]
    mask = roles(live, a)
    assert np.array_equal(np.column_stack([m.any((1, 2)) for m in mask]), allowed[:, 1:])
    wrong = rotate(live)
    heading = now[:, :, 3:5]
    other = heading[k[:, None], wrong]
    ready = (now[:, :, 8] > 0) & (now[:, :, 9] == 0)
    hp = now[:, :, 5]
    role_state = []
    for m in mask:
        actors = m.any(2)
        role_state.extend([(actors * hp).sum(1), (actors * (hp < 50)).sum(1), (actors * ready).sum(1)])
    status = np.c_[old, *role_state, hp[k, a], now[k, a, 8], now[k, a, 9], now[:, :, 13].max(1)]
    real = geometry(mask, now, heading)
    weapons = maximum(
        mask,
        fire[:, -2:].sum(1)[:, :, None],
        fire.sum(1)[:, :, None],
        (fire.sum(1) > 0)[:, :, None] * ready[:, :, None],
    )
    forms = dict(
        history=old,
        status=status,
        current=np.c_[status, real],
        wrong=np.c_[status, geometry(mask, now, other)],
        recent_fire=np.c_[status, real, weapons],
    )
    for age in (1, 8, 16, 32, 64):
        then = sample(age)
        yaw = then[:, :, 3:5]
        forms[f"stale{age}"] = np.c_[status, geometry(mask, then, yaw)]
        forms[f"turn{age}"] = np.c_[status, geometry(mask, now, yaw)]
    with np.load(OUT / "gapliveview-local.npz") as z:
        np.testing.assert_array_equal(z["r"], r)
        wall = z["wall"][:, -1]
        view = z["view"][:, -1]
        possible = z["possible"]
        flash = z["flash"][:, -1]
        smoke = z["smoke"][:, -1]
        foot = z["step"].any(1).transpose(0, 2, 1)
        available = z["available"]
    aim = np.exp(-degrees(now) / 15)
    now_view = possible[:, -1]

    def sight(v):
        return maximum(mask, v, v * aim, v * aim * ready[:, :, None])

    see = sight(now_view)
    forms.update(
        walls=np.c_[status, real, sight(wall)],
        field=np.c_[status, real, sight(view)],
        sight=np.c_[status, real, see],
        combined=np.c_[status, real, see, weapons],
    )
    utility = maximum(mask, view * smoke, flash[:, :, None], possible[:, :-1].mean(1))
    sound = maximum(mask, foot, foot * aim)
    peer = foot[k[:, None], wrong]
    forms.update(
        effects=np.c_[status, real, see, utility],
        steps=np.c_[status, real, see, available, sound],
        listener=np.c_[status, real, see, available, maximum(mask, peer, peer * aim)],
        all=np.c_[status, real, see, utility, weapons, available, sound],
    )
    assert all(np.isfinite(v).all() for v in forms.values())
    return forms, allowed


def predict(d, n, r, reply, forms, allowed, split):
    test = (r >= n) == (split == "extra")
    pred = {k: np.full((len(r), 5), np.nan) for k in forms}
    for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
        assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
        assert not name or name not in set(d["map"].iloc[tr])
        train = allowed[:, 1] & np.isin(r, tr)
        check = np.isin(r, te)
        if not check.any():
            continue
        assert np.isnan(pred["history"][check]).all()
        for key, x in forms.items():
            scale = StandardScaler().fit(x[train])
            m = LogisticRegression(C=0.03, max_iter=500).fit(scale.transform(x[train]), reply[train])
            assert m.n_iter_.max() < 500
            np.testing.assert_array_equal(m.classes_, np.arange(5))
            v = m.predict_proba(scale.transform(x[check])) * allowed[check]
            pred[key][check] = v / v.sum(1, keepdims=True)
    assert all(np.array_equal(np.isfinite(v).all(1), test) for v in pred.values())
    out = {k: v[test] for k, v in pred.items()}
    with np.load(OUT / f"gaplive-{split}-local.npz") as old:
        np.testing.assert_array_equal(old["r"], r[test])
        np.testing.assert_allclose(old["history"], out["history"], atol=1e-6)
    return test, out


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    t = timeline(h)
    r = np.flatnonzero(t["killer"] >= 0)
    reply = t["reply"][r]
    forms, allowed = fresh(d, h, t, r)
    records = []
    for split in ("teams", "maps", "extra"):
        test, pred = predict(d, n, r, reply, forms, allowed, split)
        idx = r[test]
        np.savez_compressed(OUT / f"gapfresh-{split}-local.npz", r=idx, **pred)
        diff = setup(d, idx)
        err = {k: p - np.eye(5)[reply[test]] for k, p in pred.items()}
        for model, v in err.items():
            row = dict(split=split, model=model, n=len(idx), brier=(v**2).sum(1).mean())
            for key in ("history", "status", "current", "sight"):
                delta = (err[key] ** 2 - v**2).sum(1)
                row.update({key + "_" + k: a for k, a in diff(delta).items()})
            records.append(row)
    table = pd.DataFrame(records)
    table.to_csv(OUT / "gapfresh.csv", index=False)
    print(table.query("split=='maps'").iloc[:, :15].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
