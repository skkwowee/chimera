"""Offline spectator replay only. Forecast a named T-CT firearm exchange.

One row per living cross-team pair per snapshot. Either direction of
firearm damage within three seconds counts once, regardless of other
fights. The five-second sampling gap prevents overlapping label windows.
The pathgrid16 cache projects only past motion. Freeze one observer and
move the opponent straight or +/-45 degrees for 0.5, 1 and 1.5 seconds.
Repeat with reversed motion. A new lane requires all eight current rays
obstructed. The projected torso rays ignore future utility and perception.

Use equal pair-window weights. Series bootstrap intervals concern Brier
differences on fixed development predictions. For alerts, select the
highest scoring eligible pair at the first threshold crossing per round.
Never use these projections or spectator scores as player information.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from gapcall16 import choose
from history16 import DEST, OUT, development, folds, load_forecasts
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler


def inputs(d, h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    r, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    j += 5
    assert (np.diff(25 * r + 5 * i + j - 5) > 0).all()
    assert np.unique(r).size == len(d)
    sight = np.load(OUT / "sight-local.npy", mmap_mode="r")
    clear = sight[r, -1, i, j].any(1) | sight[r, -1, j, i].any(1)
    with np.load(OUT / "pastview-local.npz") as archive:
        view = archive["possible"]
        smoke = archive["smoke"][:, -1]
    seen = view[r, -1, i, j] | view[r, -1, j, i]
    assert not (seen & ~clear).any()
    recent = view[:, -5:-1].any(1)
    past = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:].any(1)
    contact = past[r, i, j] | past[r, j, i]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:, -1]
    firing = (fire[r, i] > 0) | (fire[r, j] > 0)
    quiet = ~contact & ~firing
    delta = x[r, j, :3] - x[r, i, :3]
    distance = np.linalg.norm(delta, axis=1)
    near = np.exp(-distance / 800)
    step = (x[:, :, :2] - h[:, -2, :, :2]) / 125
    speed = np.linalg.norm(step, axis=2).clip(max=1.5)
    bearing = delta[:, :2] / np.linalg.norm(delta[:, :2], axis=1, keepdims=True).clip(min=1)
    closing = ((step[r, i] - step[r, j]) * bearing).sum(1).clip(-2, 2)
    angle = np.exp(-degrees(x) / 15)
    a, b = angle[r, i, j], angle[r, j, i]
    aim = np.maximum(a, b)
    base = np.column_stack(
        [
            d.seconds.to_numpy()[r] / 100,
            x[r, 0, 13],
            live.sum(1)[r],
            distance / 1000,
            near,
            abs(delta[:, 2]) / 100,
            aim,
            np.minimum(a, b),
            aim * near,
            speed[r, i],
            speed[r, j],
            closing,
            closing * near,
            clear,
            seen,
            aim * clear,
            smoke[r, i, j] | smoke[r, j, i],
            recent[r, i, j] | recent[r, j, i],
            contact,
            firing,
        ]
    )
    assert np.isfinite(base).all()
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    outgoing = 5 * i + j - 5
    incoming = 5 * j + i
    for edge, u, v in ((outgoing, i, j), (incoming, j, i)):
        np.testing.assert_array_equal(grid[r, edge, 0, 0, 0, 0], sight[r, -1, u, v, 0])
    paths = grid[r, outgoing, :, :, 0, 1:] | grid[r, incoming, :, :, 0, 1:]
    paths[clear] = False
    masks = dict(all=np.ones(len(r), bool), current=clear, blocked=~clear, quiet=~clear & quiet)
    models = {"base": base}
    for s, key in enumerate(("forward", "reverse")):
        p = paths[:, s]
        masks[key] = p.any((1, 2))
        models[key] = np.c_[base, masks[key], p[:, :, 0], p.mean(2), masks[key] * aim]
    masks["quiet_forward"] = masks["forward"] & quiet
    masks["forward_only"] = masks["forward"] & ~masks["reverse"]
    masks["reverse_only"] = masks["reverse"] & ~masks["forward"]
    return r, models, masks


def calls(rd, time, scores, eligible, level):
    # For each round sort first by time, then descending pair score.
    pick = np.flatnonzero(eligible & (scores >= level))
    order = np.lexsort((pick, -scores[pick], time[pick], rd[pick]))
    ordered = pick[order]
    return ordered[np.unique(rd[ordered], return_index=True)[1]]


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    keys = ["series", "demo", "round"]
    gap = d.sort_values(keys + ["seconds"]).groupby(keys).seconds.diff().dropna()
    assert gap.min() >= 5
    r, models, masks = inputs(d, h)
    test = r < n
    assert test.sum() == 201238
    # Label only after feature construction. Reconstruct each pair in the
    # same canonical T-then-CT order for direction-independent first damage.
    live = h[:, -1, :, 5] > 0
    rows, i, j = np.where(live[:, :5, None] & live[:, None, 5:])
    np.testing.assert_array_equal(r, rows)
    j += 5
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")
    times = np.c_[gun[r, i, j, 0], gun[r, j, i, 0]]
    tick = np.where(times > 0, times, 999).min(1)
    y = tick <= 192
    rd = d.groupby(keys).ngroup().to_numpy()[r]
    time = d.seconds.to_numpy()[r]
    series = pd.factorize(d.series.iloc[r[test]])[0]
    count = series.max() + 1
    bootstrap = np.random.default_rng(16).multinomial(count, np.ones(count) / count, size=5000)
    output = []
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in models}
        for f, name, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            if name:
                assert name not in set(d["map"].iloc[tr])
            train, check = np.isin(r, tr), np.isin(r, te)
            for key, z in models.items():
                sc = StandardScaler()
                data = sc.fit_transform(z[train])
                fit = LogisticRegression(C=0.1, max_iter=200, tol=1e-5).fit(data, y[train])
                assert fit.n_iter_.max() < 200 and np.isnan(pred[key][check]).all()
                pred[key][check] = fit.predict_proba(sc.transform(z[check]))[:, 1]
            print(split, f, name, flush=True)
        assert all(np.array_equal(np.isfinite(p), test) for p in pred.values())
        np.savez_compressed(
            OUT / f"gaplanes-{split}-local.npz",
            r=r[test],
            i=i[test],
            j=j[test],
            quiet_forward=masks["quiet_forward"][test],
            **{k: p[test] for k, p in pred.items()},
        )
        for scope, mask in masks.items():
            use = mask & test
            group = series[mask[test]]
            mass = bootstrap @ np.bincount(group, minlength=count)
            for model, p in pred.items():
                loss = (p[use] - y[use]) ** 2
                for ctrl in ["base", "reverse"] if model == "forward" else ["base"]:
                    delta = (pred[ctrl][use] - y[use]) ** 2 - loss
                    by = np.bincount(group, delta, minlength=count)
                    low, high = np.quantile((bootstrap @ by) / mass, [0.025, 0.975])
                    output.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=model,
                            ref=ctrl,
                            pairs=use.sum(),
                            events=y[use].sum(),
                            rate=y[use].mean(),
                            mean=p[use].mean(),
                            brier=loss.mean(),
                            gain=delta.mean(),
                            low=low,
                            high=high,
                            improved=(by > 0).sum(),
                            ap=average_precision_score(y[use], p[use]),
                        )
                    )
                if scope not in ("all", "blocked", "quiet", "forward", "quiet_forward"):
                    continue
                for level in (0.3, 0.5, 0.7):
                    idx = calls(rd, time, p, use, level)
                    assert len(idx) == len(choose(rd, time, use & (p >= level)))
                    hits = idx[y[idx]]
                    output.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=model,
                            level=level,
                            rounds=np.unique(rd[test]).size,
                            eligible=np.unique(rd[use]).size,
                            calls=len(idx),
                            hits=len(hits),
                            misses=len(idx) - len(hits),
                            rate=y[idx].mean() if len(idx) else np.nan,
                            mean=p[idx].mean() if len(idx) else np.nan,
                            lead_s=np.median(tick[hits]) / 64 if len(hits) else np.nan,
                            at_least_1s=(tick[hits] >= 64).sum(),
                            projected=masks["forward"][idx].sum(),
                        )
                    )
    df = pd.DataFrame(output)
    df.to_csv(OUT / "gaplanes.csv", index=False)
    print(df.query("split == 'maps' and model == 'forward'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
