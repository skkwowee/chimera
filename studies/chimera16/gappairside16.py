"""Who lands the first gun hit in a specific pair, if either does?

Train only on untied pair events from the outer training split. Predict
every scored pair. Multiply by the frozen gaplanes16 probability of any
damage in the next three seconds. Split the 17 simultaneous outcomes
equally in the three-class Brier, omit them from conditional scoring.
No inference of player attention or causal influence. Development only.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gaplanes16 import calls
from gapvoice16 import steps
from history16 import DEST, OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def pairs(h, n):
    live = h[:, -1, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    labels = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    tick = np.c_[labels[r, i, j, 0], labels[r, j, i, 0]]
    tick = np.where((tick > 0) & (tick <= 192), tick, 193)
    # Extra-pool observations never enter test, so keep only fitting examples there.
    keep = (r < n) | (tick[:, 0] != tick[:, 1])
    return r[keep], i[keep], j[keep], tick[keep]


def directional(h, r, i, j):
    x = h[:, -1]
    prev = h[:, -2]
    aim = np.exp(-degrees(x) / 15)
    before = np.exp(-degrees(prev) / 15)
    live = x[:, :, 5] > 0
    vel = (x[:, :, :3] - prev[:, :, :3]) / 125
    speed = np.linalg.norm(vel, axis=2)
    delta = x[r, j, :3] - x[r, i, :3]
    dist = np.linalg.norm(delta, axis=1)
    direction = delta / dist[:, None].clip(min=1)
    near = np.exp(-dist / 800)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    obs = np.load(DEST / "observed_local.npy", mmap_mode="r")
    with np.load(OUT / "pastview-local.npz") as data:
        sight = data["possible"][:, -5:]
        flash = data["flash"][:, -1]
        smoke = data["smoke"][:, -1]
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    with np.load(OUT / "demosound-local.npz") as data:
        step = steps(h, np.arange(len(h)), data["events"][:, -4:, :, 1])
    # Assign a different living recipient on the same team, or no cue if solo.
    order = np.arange(10)
    offset = (order[None, :] - order[:, None]) % 5
    peer = (order[None, :] // 5 == order[:, None] // 5) & (offset > 0)
    valid = live[:, None, :] & peer[None]
    other = np.where(valid, offset, 6).argmin(2)
    has_peer = valid.any(2)

    def player(a, b, ray, sign):
        v = aim[r, a, b]
        w = before[r, a, b]
        observed = sight[r, -1, a, b].astype(float)
        approach = (vel[r, a] * direction).sum(1) * sign
        height = x[r, a, 2] - x[r, b, 2]
        basic = np.c_[
            x[r, a, 5],
            x[r, a, 6],
            x[r, a, 7],
            x[r, a, 11],
            obs[r, -1, a, 2],
            speed[r, a],
            approach,
            height.clip(-300, 300),
            v,
            w,
            v * near,
            v * speed[r, a],
        ]
        vision = np.c_[
            observed,
            observed * v,
            sight[r, :-1, a, b].mean(1),
            flash[r, a].clip(0, 2),
            smoke[r, a, b],
            fire[r, -1, a],
            fire[r, :-1, a].sum(1),
            h[r, -5, a, 5] - x[r, a, 5],
            sight[r, -1, a].sum(1),
        ]

        def cue(recipient, valid):
            age = step[r, :, b, recipient]
            return np.c_[
                ((age > 0) & (age < 32)).any(1) & valid,
                (age >= 32).any(1) & valid,
                (age > 0).sum(1) * valid,
                v * (age > 0).any(1) * valid,
            ]

        sound = cue(a, live[r, a])
        wrong = cue(other[r, a], has_peer[r, a])

        # Observer holds position, opponent moves straight or at +/-45 degrees.
        def paths(k):
            p = grid[r, ray, k, :, 0, 1:]
            return np.c_[p[:, :, 0], p.mean(2), p.any((1, 2)) * v, p[:, :, 0].any(1) * v]

        return [basic, vision, sound, wrong, paths(0), paths(1)]

    blocks = zip(player(i, j, 5 * i + j - 5, 1), player(j, i, 5 * j + i, -1), strict=True)
    base, see, sound, wrong, forward, reverse = [a.astype("f") - b.astype("f") for a, b in blocks]
    phase = x[r, 0, 13]
    count = live[:, :5].sum(1) - live[:, 5:].sum(1)
    direct = np.c_[base, phase, count[r].astype("f")]
    return dict(
        geometry=direct,
        sight_fire=np.c_[direct, see],
        steps=np.c_[direct, see, sound],
        wrong_listener=np.c_[direct, see, wrong],
        forward=np.c_[direct, see, sound, forward],
        reverse=np.c_[direct, see, sound, reverse],
        lanes_no_steps=np.c_[direct, see, forward],
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, tick = pairs(h, n)
    forms = directional(h, r, i, j)
    refs = dict(
        geometry=["geometry"],
        sight_fire=["geometry"],
        steps=["sight_fire"],
        wrong_listener=["sight_fire"],
        forward=["steps"],
        reverse=["steps"],
        lanes_no_steps=["sight_fire"],
    )
    out = evaluate(d, n, r, i, j, tick, forms, refs, "gappairside")
    out.to_csv(OUT / "gappairside.csv", index=False)
    print(out.query("split=='maps' and task=='first_side'").round(6).to_string(index=False))


def evaluate(d, n, r, i, j, tick, forms, refs, profile):
    use = r < n
    a, b = tick.T
    hit = tick.min(1) <= 192
    untied = a != b
    target = a < b
    assert use.sum() == 201238 and hit[use].sum() == 4121 and untied[use].sum() == 4104
    assert all(np.isfinite(x).all() for x in forms.values())
    group = pd.factorize(d.series.to_numpy()[r[use]])[0]
    assert group.max() == 15
    w = np.random.default_rng(16).multinomial(16, np.ones(16) / 16, size=5000)
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r[use]]
    seconds = d.seconds.to_numpy()[r[use]]
    rows = []
    for split in ("teams", "maps"):
        with np.load(OUT / f"gaplanes-{split}-local.npz") as data:
            for key, arr in [("r", r), ("i", i), ("j", j)]:
                np.testing.assert_array_equal(data[key], arr[use])
            p = data["forward"]
            q = data["quiet_forward"]
        pred = {key: np.full(len(r), np.nan) for key in forms}
        for _, name, tr, te in folds(d, split == "maps"):
            train = np.isin(r, tr) & untied
            test = np.isin(r, te)
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            for key, x in forms.items():
                sc = StandardScaler().fit(x[train])
                model = LogisticRegression(C=0.03, max_iter=400).fit(sc.transform(x[train]), target[train])
                assert model.n_iter_.max() < 400 and np.isnan(pred[key][test]).all()
                pred[key][test] = model.predict_proba(sc.transform(x[test]))[:, 1]
        assert all(np.array_equal(np.isfinite(v), use) for v in pred.values())
        pred = {k: v[use] for k, v in pred.items()}
        if profile != "gappairside":
            with np.load(OUT / f"gappairside-{split}-local.npz") as prior:
                np.testing.assert_allclose(pred["forward"], prior["forward"], atol=1e-6)
        np.savez_compressed(OUT / f"{profile}-{split}-local.npz", r=r[use], i=i[use], j=j[use], **pred)
        calls50 = calls(rd, seconds, p, q, 0.5)
        first = np.zeros(len(p), bool)
        first[calls50] = True
        truth = target[use].astype(float)
        neutral = np.where(untied[use], truth, 0.5)
        t_mass = hit[use] * neutral
        c_mass = hit[use] * (1 - neutral)
        side = {k: (v - truth) ** 2 for k, v in pred.items()}
        joint = {k: (p - hit[use]) ** 2 + (p * v - t_mass) ** 2 + (p * (1 - v) - c_mass) ** 2 for k, v in pred.items()}
        for scope, mask in dict(all=p >= 0, quiet=q, first=first).items():
            for task, loss in dict(first_side=side, joint=joint).items():
                u = mask & untied[use] if task == "first_side" else mask
                g = group[u]
                den = w @ np.bincount(g, minlength=16)
                for key, err in loss.items():
                    for ref in refs[key]:
                        delta = loss[ref][u] - err[u]
                        series = np.bincount(g, delta, minlength=16)
                        lo, hi = np.quantile((w @ series) / den, [0.025, 0.975])
                        acc = ((pred[key][u] >= 0.5) == truth[u]).sum() if task == "first_side" else np.nan
                        rows.append(
                            dict(
                                split=split,
                                scope=scope,
                                task=task,
                                model=key,
                                ref=ref,
                                n=u.sum(),
                                T_first=target[use][u].sum(),
                                correct=acc,
                                brier=err[u].mean(),
                                gain=delta.mean(),
                                low=lo,
                                high=hi,
                                improved=(series > 0).sum(),
                                **(
                                    dict(vs_geometry=loss["geometry"][u].mean() - err[u].mean())
                                    if "geometry" in loss
                                    else {}
                                ),
                            )
                        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
