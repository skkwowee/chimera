"""At each strict first opposing death within a 3s snapshot window,
predict round win as of that death tick. Not necessarily the first death
of the round. No labels after that tick enter the input. Pre-opener
position, phase, gear, and HP are the snapshot's, up to 3 seconds old.
Post roster removes the observed casualty, without refreshing survivor HP.
Contact means first positive damage per direction through the death,
not damage amount. Wrong cycles both identities to live same-side peers
(singletons stay fixed). Equal events, series bootstrap at frozen scores.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapdouble16 import setup
from gaplanehold16 import transfer
from gapreplytiming16 import timeline
from history16 import OUT, development, folds, load_forecasts
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, h):
    t = timeline(h)
    r = np.flatnonzero(t["killer"] >= 0)
    a, b, delay = [t[k][r] for k in ("killer", "victim", "first_tick")]
    ix = np.arange(len(r))
    x = h[r, -1]
    hp = x[:, :, 5]
    live = hp > 0
    assert live[ix, a].all() and live[ix, b].all()
    phase = x[:, 0, 13]
    clock = d.seconds.to_numpy()[r] + delay / 64
    side = 1 - 2 * (a // 5)
    basic = np.c_[side, phase, clock, delay, phase * clock, side * phase]
    kind, ammo, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    ready = (kind >= 4) & (ammo > 0) & (reload == 0)
    pos = x[:, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    near = np.exp(-dist / 800)
    aim = np.exp(-degrees(x) / 15)
    seen = np.load(OUT / "pastview-local.npz")["possible"][r, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, -1] > 0
    moved = np.linalg.norm(pos - h[r, -2, :, :3], axis=2).clip(max=125)
    opp = np.arange(10)[:, None] // 5 != np.arange(10)[None] // 5
    raw = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r]
    by = (raw > 0) & (raw <= delay[:, None, None, None])
    contact = by.any(3)

    def diff(z):
        return z[:, :5].sum(1) - z[:, 5:].sum(1)

    def roster(mask):
        count = mask.reshape(-1, 2, 5).sum(2)
        return np.c_[
            count,
            count == 1,
            count == 0,
            count * phase[:, None],
            *[diff(mask * v) for v in (hp, x[:, :, 6], x[:, :, 7], ready)],
        ]

    def activity(mask):
        valid = opp & mask[:, :, None] & mask[:, None, :]
        return np.c_[
            diff(moved * mask),
            diff(fire * mask),
            *[diff((v * valid).max(2)) for v in (aim, aim * near, seen, aim * seen, near * ready[:, :, None] * aim)],
        ]

    pre = np.c_[basic, roster(live)]

    def cycle(k):
        peer = k.copy()
        for off in range(4, 0, -1):
            u = k // 5 * 5 + (k + off) % 5
            good = live[ix, u]
            peer[good] = u[good]
        return peer

    def roles(i, j):
        left = live.copy()
        left[ix, j] = False
        post = np.c_[pre, roster(left)]
        rest = left.copy()
        rest[ix, i] = False
        endpoint = np.c_[
            *[side * v[ix, i] for v in (hp, x[:, :, 7], ready, fire, moved)],
            side * fire[ix, j],
            side * moved[ix, j],
            side * aim[ix, i, j],
            side * aim[ix, j, i],
            side * seen[ix, i, j],
            side * seen[ix, j, i],
            side * near[ix, i, j],
        ]
        players = np.c_[post, endpoint, activity(rest), activity(left)]
        residual = contact & left[:, :, None] & left[:, None, :]
        harm = np.c_[
            diff(residual.sum(2)),
            diff(residual.any(2)),
            diff(residual.any(1)),
            diff(residual.any(1) * hp),
            diff(residual.any(1) * x[:, :, 7]),
            side * contact[ix, i, j],
            side * contact[ix, j, i],
            side * contact[ix, :, i].any(1),
            side * by[ix, i, j, 0],
            side * contact[ix, :, j].sum(1),
            side * residual[ix, i].sum(1),
            diff((by[:, :, :, 0] & residual).sum(2)),
        ]
        return post, players, harm

    post, players, harm = roles(a, b)
    wrong, peers, misassigned = roles(cycle(a), cycle(b))
    survivor = live.copy()
    survivor[ix, b] = False
    active = survivor.reshape(-1, 2, 5).any(2).all(1)
    forms = dict(
        side=basic,
        pre=pre,
        post=post,
        wrong_post=wrong,
        pooled=np.c_[pre, activity(live)],
        players=players,
        peers=peers,
        damage=np.c_[post, harm],
        new=np.c_[players, harm],
        wrong=np.c_[peers, misassigned],
        wrong_damage=np.c_[players, misassigned],
    )
    return r, forms, active


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, forms, active = design(d, h)
    y = d.win.to_numpy()[r]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            if not check.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler()
                model = LogisticRegression(C=0.03, max_iter=300).fit(sc.fit_transform(x[train]), y[train])
                assert model.n_iter_.max() < 300 and np.isnan(pred[key][check]).all()
                pred[key][check] = model.predict_proba(sc.transform(x[check]))[:, 1]
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        np.savez_compressed(OUT / f"gaplivewin-{split}-local.npz", r=r[test], **{k: v[test] for k, v in pred.items()})
        for scope, ok in dict(all=test, active=test & active).items():
            diff = setup(d, r[ok])
            truth = y[ok]
            compare = [
                ("side", "side"),
                ("pre", "side"),
                ("post", "pre"),
                ("post", "wrong_post"),
                ("pooled", "pre"),
                ("players", "post"),
                ("players", "peers"),
                ("damage", "post"),
                ("new", "post"),
                ("new", "players"),
                ("new", "damage"),
                ("new", "wrong"),
                ("new", "wrong_damage"),
                ("new", "pooled"),
            ]
            for model, ref in compare:
                p = pred[model][ok]
                loss = (p - truth) ** 2
                slope = LogisticRegression(C=1e6).fit(logit(p)[:, None], truth).coef_[0, 0]
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=model,
                        ref=ref,
                        n=ok.sum(),
                        win=truth.mean(),
                        forecast=p.mean(),
                        slope=slope,
                        brier=loss.mean(),
                        **diff((pred[ref][ok] - truth) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplivewin.csv", index=False)
    print(out.query("scope=='all'").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
