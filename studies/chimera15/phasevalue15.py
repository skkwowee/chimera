"""Measure elapsed objective time and team access after a recorded event."""

from pathlib import Path

import numpy as np
import pandas as pd
from checksubstitute15 import interval
from sklearn.linear_model import LogisticRegression
from swing15 import DEST, load_forecasts, partition, round_weights, weights
from territory15 import graph


def distances(d, h, obs):
    results = np.full((len(d), 5, 10, 2), np.nan, np.float32)
    for name, group in d.groupby("map"):
        tree, paths = graph(Path.home() / ".awpy/navs" / f"de_{name}.json")
        ix = group.index.to_numpy()
        xyz = h[ix, ::4, :, :3]
        event = obs[ix, 1:]
        err, node = tree.query(xyz)
        gap, goal = tree.query(event)
        route = paths[node, goal[:, None, None]]
        direct = np.linalg.norm(xyz - event[:, None, None], axis=-1)
        trusted = (err < 180) & (gap[:, None, None] < 180) & np.isfinite(route)
        results[ix] = np.stack([direct, np.where(trusted, np.maximum(route, direct), direct)], 3) / 1500
    assert np.isfinite(results).all()
    return results


def access(z, h, elapsed):
    # Only observations from the current phase, with earlier observations
    # replaced by the earliest eligible sample.
    available = (elapsed[:, None] >= np.arange(4, -1, -1) * 2) & (h[:, ::4, 0, 13] > 0)
    assert available[:, -1].all()
    valid = h[:, ::4, :, 5] > 0
    v = np.where(valid, z.clip(0, 4), 4).reshape(len(z), 5, 2, 5)
    ordered = np.sort(v, axis=-1)
    first = ordered[..., 0]
    second = ordered[..., 1]
    margin = first[:, :, ::-1] - second
    nearest = np.concatenate([first, second, margin, (v < 0.5).sum(3)], 2)
    start = available.argmax(1)
    current = nearest[:, -1]
    change = current - nearest[np.arange(len(z)), start]
    delta = v[np.arange(len(z)), start] - v[:, -1]
    delta = np.where(valid[:, -1].reshape(-1, 2, 5), delta, 0)
    return current, np.column_stack([change, delta.max(2), delta.min(2), delta.sum(2)])


def main():
    from features14 import development, make_blocks

    d, h, r, _ = development()
    dev, _, m = load_forecasts()
    obs = np.load(DEST / "clock_local.npy")
    mask = (h[:, -1, 0, 13] > 0) & (obs[:, 1:] != 0).any(1)
    take = np.flatnonzero(mask)
    data = d.iloc[take].reset_index(drop=True)
    history = h[take]
    observed = obs[take]
    n = mask[: len(dev)].sum()
    y = data.win.to_numpy()
    elapsed = observed[:, 0]
    blocks = make_blocks(data, history, r[take])
    baseline = np.column_stack([blocks[k] for k in ("state", "phase", "route", "economy")])
    counts = (history[:, -1, :, 5] > 0).reshape(-1, 2, 5).sum(2)
    clock = np.column_stack([baseline, elapsed, elapsed**2, counts * elapsed[:, None]])
    dist = distances(data, history, observed)
    parts = {"ordinary": baseline, "clock": clock}
    for k, tag in enumerate(("direct", "route")):
        now, delta = access(dist[..., k], history, elapsed)
        parts[tag] = np.column_stack([clock, now, now * elapsed[:, None]])
        parts[tag + "_history"] = np.column_stack([parts[tag], delta])
    ref = m["candidate"]["win"][:, 1]
    subset = dev.iloc[take[:n]]
    sw = weights(subset)
    w = weights(dev)[take[:n]]
    base = ref[take[:n]]
    rows = []
    maps = []
    for split in ("teams", "maps"):
        pred = {k: np.full(n, np.nan) for k in parts}
        for fold in range(8):
            train, test = partition(d, fold)
            tr = np.flatnonzero(np.isin(take, train))
            te = np.flatnonzero(np.isin(take, test))
            for name in sorted(data.iloc[te]["map"].unique()) if split == "maps" else [None]:
                fit = tr if name is None else tr[data.iloc[tr]["map"].to_numpy() != name]
                ev = te if name is None else te[data.iloc[te]["map"].to_numpy() == name]
                a = round_weights(data.iloc[fit])
                for key, x in parts.items():
                    z = ((x - x[fit].mean(0)) / x[fit].std(0).clip(min=1e-4)).clip(-5, 5)
                    clf = LogisticRegression(C=0.01, max_iter=500).fit(z[fit], y[fit], sample_weight=a / a.mean())
                    pred[key][ev] = clf.predict_proba(z[ev])[:, 1]
        assert all(np.isfinite(v).all() for v in pred.values())
        for share in [1, 0.25] if split == "teams" else [1]:
            scores = {k: ((1 - share) * base + share * v - y[:n]) ** 2 for k, v in pred.items()}
            if split == "teams":
                scores["pool18"] = (base - y[:n]) ** 2
            pairs = [("ordinary", k) for k in parts if k != "ordinary"] + [
                ("clock", "route"),
                ("direct", "route"),
                ("route", "route_history"),
            ]
            if split == "teams":
                pairs.extend(("pool18", k) for k in parts)
            for ctrl, key in pairs:
                diff = scores[ctrl] - scores[key]
                aggregate = interval(subset, w, diff)
                rows.append(
                    dict(
                        split=split,
                        share=share,
                        control=ctrl,
                        recipe=key,
                        windows=n,
                        reference=sw @ scores[ctrl],
                        brier=sw @ scores[key],
                        global_gain=w @ diff,
                        global_lo=aggregate["lower"],
                        global_hi=aggregate["upper"],
                        global_wins=aggregate["improved"],
                        **interval(subset, sw, diff),
                    )
                )
                for name in sorted(subset["map"].unique()):
                    use = subset["map"].to_numpy() == name
                    maps.append(
                        dict(
                            split=split,
                            share=share,
                            control=ctrl,
                            recipe=key,
                            map=name,
                            windows=use.sum(),
                            global_gain=w[use] @ diff[use],
                        )
                    )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(DEST / "phasevalue.csv", index=False)
    pd.DataFrame(maps).to_csv(DEST / "phasevalue_maps.csv", index=False)


if __name__ == "__main__":
    main()
