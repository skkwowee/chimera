"""Can defender-only history flag a move to that CT's farther site?

Reuse the development sample with a live C4 carrier and >=2 CTs for
endpoint availability. Eligibility therefore still uses spectator data.
Neither the site definition nor the models use enemy coordinates,
inventory, actions or the carrier's identity. Consider every defender
who moved <60 units over the previous second. Test teammate shots,
health loss and deaths against totals and lagged assignment. The
activity is from demos. Availability to a player is not assumed.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdouble16 import setup
from rotateroute16 import OUT, anchors, development, folds, geometry, load_forecasts, outcome, transfer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def design(d, h):
    r = anchors(h)
    live, _, chosen, dist, nav = geometry(d, h, r)
    # Restore fixed site order first.
    idx = np.arange(len(r))
    rev = np.c_[chosen, 1 - chosen]
    dist = dist[idx[:, None], rev]
    nav = nav[idx[:, None], rev]
    with np.load(OUT / "radargrid-local.npz") as grid:
        np.testing.assert_array_equal(dist, grid["dist"][r])
    poses = h[r, -5:, 5:, :]
    walk = np.linalg.norm(np.diff(poses[..., :3], axis=1), axis=-1)
    i, k = np.where(live[:, 5:] & (walk[:, -2:].sum(1) < 60))
    j = k + 5
    target = dist[i, :, -1, j, 0].argmax(1)
    labels = []
    for s in [0, 1]:
        order = [s, 1 - s]
        labels.append(outcome(d, h, r, i, j, np.full(len(r), s), dist[:, order], nav[:, order])[0])
    y = np.where(target == 0, *labels)
    assert not (labels[0] & labels[1]).any()
    with np.load(OUT / "rotateroute-maps-local.npz") as z:
        a = z["start"] & z["far"]
        b = (target == chosen[i]) & (r[i] < len(load_forecasts()[0]))
        np.testing.assert_array_equal(np.c_[r[i][b], j[b], y[b]], np.c_[z["r"][a], z["j"][a], z["y"][a]])
    order = np.c_[target, 1 - target]
    track = dist[i[:, None], order, :, j[:, None], 0]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][r, :, 5:]
    position = poses[i, -1, k]
    present = live[i, 5:]
    other = present & (np.arange(5) != k[:, None])
    km = np.arange(len(i))
    ct = dist[i, target, -1, 5:, 0]
    alt = dist[i, 1 - target, -1, 5:, 0]
    weight = np.exp(-ct / 900) * other
    rival = np.exp(-alt / 900) * other
    relative = (dist[i, target, -3, 5:, 0] - ct).clip(-250, 250) * other
    # Aiming and motion only reference own past poses or CT teammates.
    turns = abs((np.diff(poses[i, :, k, 3], axis=1) + 180) % 360 - 180)
    own = np.c_[
        d.seconds.to_numpy()[r[i]],
        present.sum(1),
        position[:, 5:8],
        position[:, 11],
        track[:, :, -1],
        np.diff(track, axis=2).reshape(len(k), -1).clip(-240, 240),
        walk[i, :, k],
        turns,
        fire[i, :, k].sum(1),
        weight.max(1),
        weight.sum(1),
        rival.max(1),
        rival.sum(1),
        relative.sum(1),
        (relative * weight).sum(1),
        (poses[i, -1, :, 5] * other).sum(1),
    ]

    def events(t):
        hp0 = poses[i, t - 1, :, 5]
        hp1 = poses[i, t + 1, :, 5]
        fired = fire[i, t : t + 2].sum(1) > 0 if t == -4 else fire[i, -2:].sum(1) > 0
        ally = np.arange(5) != k[:, None]
        hurt = hp0 > hp1
        died = (hp0 > 0) & (hp1 == 0)
        features = np.stack([fired, hurt, died], axis=2)
        totals = (features * ally[:, :, None]).sum(1)
        # Positions are available for current survivors in radargrid.
        action = np.stack([fired, hurt], axis=2)
        link = (weight[:, :, None] * action).sum(1)
        flip = (rival[:, :, None] * action).sum(1)
        return np.c_[totals, features[km, k]], link, flip

    now, near, flip = events(-2)
    old, lag, _ = events(-4)
    totals = np.c_[own, now, old]
    forms = dict(
        motion=own,
        team=totals,
        local=np.c_[totals, near],
        swap=np.c_[totals, flip],
        lag=np.c_[totals, lag],
        no_shot=np.c_[totals, near[:, 1]],
        no_damage=np.c_[totals, near[:, 0]],
        fresh=np.c_[own, now],
        earlier=np.c_[own, old],
    )
    assert all(np.isfinite(x).all() for x in forms.values())
    return r[i], j, target, y, forms, near, now, chosen[i]


def main():
    d, h, *_ = development()
    n = len(load_forecasts()[0])
    r, j, target, y, forms, near, now, chosen = design(d, h)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    clock = d.seconds.to_numpy()[r]
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in transfer(d, n) if split == "extra" else folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, x in forms.items():
                sc = StandardScaler().fit(x[a])
                fit = LogisticRegression(C=0.03, solver="newton-cholesky", max_iter=100).fit(sc.transform(x[a]), y[a])
                assert fit.n_iter_.max() < 100 and np.isnan(pred[key][b]).all()
                pred[key][b] = fit.predict_proba(sc.transform(x[b]))[:, 1]
        assert all(np.array_equal(np.isfinite(v), use) for v in pred.values())
        np.savez_compressed(
            OUT / f"rotatehelp-{split}-local.npz",
            r=r[use],
            j=j[use],
            target=target[use],
            y=y[use],
            near=near[use],
            now=now[use],
            **{k: p[use] for k, p in pred.items()},
        )
        for scope, ok in dict(
            all=use,
            favored=use & (target == chosen),
            other=use & (target != chosen),
            quiet=use & (now[:, 0] == 0),
            no_nuke=use & (d["map"].to_numpy()[r] != "nuke"),
        ).items():
            diff = setup(d, r[ok])
            loss = {k: (p[ok] - y[ok]) ** 2 for k, p in pred.items()}
            for k, p in pred.items():
                row = dict(
                    split=split,
                    scope=scope,
                    model=k,
                    n=ok.sum(),
                    events=y[ok].sum(),
                    rate=y[ok].mean(),
                    forecast=p[ok].mean(),
                    brier=loss[k].mean(),
                )
                for ref in ["motion", "team", "swap", "lag", "no_shot", "no_damage", "earlier"]:
                    row.update({ref + "_" + a: v for a, v in diff(loss[ref] - loss[k]).items()})
                if scope == "all":
                    # Highest probability among all eligible CTs at the first crossing.
                    a = np.argsort(-p, kind="stable")
                    call = a[choose(rd[a], clock[a], ok[a] & (p[a] >= 0.1))]
                    row.update(calls=len(call), hits=y[call].sum(), precision=y[call].mean(), confidence=p[call].mean())
                rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "rotatehelp.csv", index=False)
    print(out.query("scope=='all' and model in ('motion','team','local')").iloc[:, :16].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
