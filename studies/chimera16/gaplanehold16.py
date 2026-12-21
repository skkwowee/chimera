"""Would a fixed crosshair cover the opening angle? Development spectators.

Of the originally obstructed rays, find each route's first clear torso ray.
Static motion stops permanently at the first obstruction in pathgrid16.
Thus at first opening, the moving endpoint completed every preceding step.
Score angular error using the same yaw and pitch at either that hypothetical
endpoint or the current one. Do not infer a planned peek or actual sight.
"""

import numpy as np
import pandas as pd
from gaplanes16 import calls
from gaplanesmoke16 import design
from history16 import OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def paths(h, r, i, j):
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    x = h[r, -1]
    idx = np.arange(len(r))
    item, ammo, reloading = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1].transpose(2, 0, 1)
    ready = (item >= 4) & (ammo > 0) & (reloading == 0)
    t, c = ready[idx, i].astype(float), ready[idx, j].astype(float)
    active = np.c_[t + c, t * c, (item[idx, i] == 4) | (item[idx, j] == 4)]

    def role(observer, mover, edge):
        shift = x[idx, mover, :3] - h[r, -2, mover, :3]
        shift[:, 2] = 0
        shift *= np.minimum(1, 125 / np.linalg.norm(shift, axis=1).clip(min=1))[:, None]
        perp = shift[:, [1, 0, 2]].copy()
        perp[:, 0] *= -1
        opts = np.stack([shift, (shift + perp) * 0.70710678, (shift - perp) * 0.70710678], 1)
        lines = grid[r, edge, 0, :, 0, 1:]
        opened = lines.any(1)
        steps = 1 + lines.argmax(1)
        movement = opts * steps[..., None]
        assert (np.linalg.norm(movement, axis=-1)[opened] > 0).all()

        def facing(a, b, diff):
            delta = x[idx, b, :3] - x[idx, a, :3]
            delta[:, 2] += 45 - 14 * x[idx, b, 11] - (64 - 18 * x[idx, a, 11])
            yaw, pitch = np.deg2rad(x[idx, a, 3:5]).T
            aim = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]

            def align(q):
                dot = (aim[:, None] * q).sum(2) / np.linalg.norm(q, axis=2).clip(min=1)
                return np.exp(-np.degrees(np.arccos(dot.clip(-1, 1))) / 10) * opened

            return align(delta[:, None]), align(delta[:, None] + diff)

        return opened, facing(observer, mover, movement), facing(mover, observer, -movement)

    left = role(i, j, 5 * i + j - 5)
    right = role(j, i, 5 * j + i)
    assert (left[0] | right[0]).any(1).all()

    def summary(k):
        hold = np.c_[left[1][k], right[1][k]]
        moving = np.c_[left[2][k], right[2][k]]
        holds = np.c_[left[1][k] * t[:, None], right[1][k] * c[:, None]]
        moves = np.c_[left[2][k] * c[:, None], right[2][k] * t[:, None]]
        return np.column_stack([v.max(1) for v in [hold, moving, holds, moves, holds * moves]])

    return active, summary(0), summary(1)


def transfer(d, n):
    """For the extra pool, exclude its two team names from the scored training set."""
    teams = {s: set(f.pair.str.split("|", regex=False).explode()) for s, f in d.groupby("series")}
    assert all(len(t) == 2 for t in teams.values())
    groups = {}
    for s in d.series.iloc[n:].unique():
        allow = tuple(k for k in d.series.iloc[:n].unique() if teams[k].isdisjoint(teams[s]))
        groups.setdefault(allow, []).append(s)
    for allow, held in groups.items():
        tr = np.flatnonzero(d.series.isin(allow))
        te = np.flatnonzero(d.series.isin(held))
        assert (tr < n).all() and (te >= n).all()
        yield None, None, tr, te


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, i, j, _, fields, _, masks = design(d, h)
    active, static, future = paths(h, r, i, j)
    current = fields["current"]
    base = np.c_[current, active]
    forms = dict(
        same=fields["same_features"],
        smoke=current,
        gear=base,
        static=np.c_[base, static],
        projected=np.c_[base, future],
        both=np.c_[base, static, future],
    )
    refs = dict(same="same", smoke="same", gear="smoke", static="gear", projected="static", both="static")
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where(times > 0, times, 193).min(1)
    y = tick <= 192
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r]
    rows = []
    for split in ("teams", "maps", "extra"):
        test = r >= n if split == "extra" else r < n
        quiet = masks["quiet"] & test
        series = pd.factorize(d.series.to_numpy()[r[quiet]])[0]
        size = series.max() + 1
        draws = np.random.default_rng(16).multinomial(size, np.ones(size) / size, size=5000)
        mass = draws @ np.bincount(series)
        partitions = transfer(d, n) if split == "extra" else folds(d, split == "maps")
        pred = {k: np.full(len(r), np.nan) for k in forms}
        for _, name, tr, te in partitions:
            train, check = np.isin(r, tr), np.isin(r, te)
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            assert not name or name not in set(d["map"].iloc[tr])
            if not check.any():
                continue
            for k, x in forms.items():
                sc = StandardScaler()
                fit = LogisticRegression(C=0.1, max_iter=200, tol=1e-5).fit(sc.fit_transform(x[train]), y[train])
                assert fit.n_iter_.max() < 200 and np.isnan(pred[k][check]).all()
                pred[k][check] = fit.predict_proba(sc.transform(x[check]))[:, 1]
        loss = {k: (p[quiet] - y[quiet]) ** 2 for k, p in pred.items()}
        if split != "extra":
            old = pd.read_csv(OUT / "gaplanesmoke.csv").query(
                "split==@split and kind=='pairs' and scope=='quiet' and model=='current'"
            )
            np.testing.assert_allclose(loss["smoke"].mean(), old.iloc[0].brier, atol=1e-9)
        np.savez_compressed(
            OUT / f"gaplanehold-{split}-local.npz",
            r=r[test],
            i=i[test],
            j=j[test],
            quiet=quiet[test],
            **{k: p[test] for k, p in pred.items()},
        )
        for k, p in pred.items():
            assert np.array_equal(np.isfinite(p), test)
            delta = loss[refs[k]] - loss[k]
            totals = np.bincount(series, delta)
            lo, hi = np.quantile((draws @ totals) / mass, [0.025, 0.975])
            net = loss["same"] - loss[k]
            nl, nh = np.quantile((draws @ np.bincount(series, net)) / mass, [0.025, 0.975])
            ix = calls(rd, time, p, quiet, 0.5)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    ref=refs[k],
                    pairs=quiet.sum(),
                    brier=loss[k].mean(),
                    gain=delta.mean(),
                    low=lo,
                    high=hi,
                    improved=(totals > 0).sum(),
                    calls=len(ix),
                    hits=y[ix].sum(),
                    misses=(~y[ix]).sum(),
                    early=((tick[ix] >= 64) & y[ix]).sum(),
                    precision=y[ix].mean(),
                    score=p[ix].mean(),
                    vs_same=net.mean(),
                    same_low=nl,
                    same_high=nh,
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "gaplanehold.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
