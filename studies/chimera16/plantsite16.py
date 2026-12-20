"""Nuke only. Audit site IDs against the prior objective regions and floor.

Treat site IDs as arbitrary within a demo. Match two earlier site IDs
one-to-one to the two historical groups, minimizing average distance from
each site's previous plants. Score current events only after that assignment.
Prior floor medians give a separate check. No current plant is a predictor.
"""

import numpy as np
import pandas as pd
from fireclock16 import DemoParser, sources
from forkpath16 import regions
from history16 import DEST, OUT, development, load_forecasts


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix = np.flatnonzero(d["map"].to_numpy() == "nuke")
    assert (ix < n).all()
    d = d.iloc[ix].reset_index(drop=True)
    h = h[ix]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix].astype(bool)
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    labels = np.load(OUT / "plantregion-local.npz")
    lab = labels["region"][ix]
    anchored = np.load(OUT / "plantfloor-local.npz")["region"][ix]
    delay = labels["delay"][ix]
    trusted = labels["trusted"][ix]
    paths = np.load(OUT / "forkpath-local.npz")
    source = paths["source"][ix]
    carrier = inv.argmax(1)
    route = paths["dist"][ix, :, -1, carrier, 0].argmin(1)
    names = d.series.astype(str) + "/" + d.demo
    logs = {}
    audit = []
    for path, name in sources():
        if name not in set(names):
            continue
        key = name.replace("/", "_")
        ev = DemoParser(str(path)).parse_event("bomb_planted", player=["X", "Y", "Z"])
        bounds = np.load(OUT / "smokecenters_local" / (key + ".npz"))["rounds"]
        log = np.load(DEST / "clock_local" / (key + ".npy"))
        ids = np.full(len(log), -1, int)
        for k, (s, e) in enumerate(bounds):
            f = ev[(ev.tick >= s) & (ev.tick < e)]
            assert len(f) == int(np.isfinite(log[k, 0]))
            if len(f):
                np.testing.assert_allclose(
                    log[k], f[["tick", "user_X", "user_Y", "user_Z"]].iloc[0].to_numpy() - [s, 0, 0, 0]
                )
                ids[k] = int(f.site.iloc[0])
        logs[name] = (ids, log[:, 1:])
        audit.append([len(ev), (ids >= 0).sum(), len(np.unique(ids[ids >= 0]))])
    assert len(logs) == names.nunique()
    rows = []
    for _, tree, _, use, num, groups in regions(d, h, zone, inv):
        assert (source[use] == num - 1).all()
        ids, xyz = logs[names.iloc[use[0]]]
        past = np.arange(num - 1)
        history = past[ids[past] >= 0]
        keys = np.unique(ids[history])
        if not np.isfinite(delay[use]).any():
            continue
        assert len(keys) <= 2
        roots = [tree.__class__(tree.data[k]) for k in groups]
        available = len(keys) == 2
        if available:
            points = [xyz[history[ids[history] == s]] for s in keys]
            costs = np.array([[t.query(v)[0].mean() for t in roots] for v in points])
            mapping = np.array([0, 1]) if costs.trace() <= costs[:, ::-1].trace() else np.array([1, 0])
            floor = np.array([np.median(v[:, 2]) for v in points])
            pure = costs.argmin(1)[0] != costs.argmin(1)[1]
        cur = num - 1
        actual = ids[cur]
        assigned = np.argmin([t.query(xyz[cur])[0] for t in roots])
        if available:
            assert actual in keys
            real = mapping[np.flatnonzero(keys == actual)[0]]
        for k in use[delay[use] <= 20]:
            assert assigned == lab[k]
            rows.append(
                dict(
                    round_id=(names.iloc[k], num),
                    trusted=trusted[k],
                    far=assigned != route[k],
                    both_prior=available,
                    distinct=available and pure,
                    correct=available and assigned == real,
                    anchored_correct=available and anchored[k] == real,
                    changed=anchored[k] != assigned,
                    floor_correct=available and keys[abs(floor - xyz[cur, 2]).argmin()] == actual,
                    route_site=available and route[k] == real,
                    margin_z=abs(np.diff(floor)[0]) if available else np.nan,
                )
            )
    z = pd.DataFrame(rows)
    stats = np.array(audit)
    assert len(z) == 182 and z.far.sum() == 31
    out = []
    for name, mask in dict(
        all=z.index >= 0,
        trusted=z.trusted,
        ambiguous=~z.trusted,
        far=z.far,
        far_trusted=z.far & z.trusted,
        distinct=z.distinct,
    ).items():
        for unit, f in [("windows", z[mask]), ("rounds", z[mask].drop_duplicates("round_id"))]:
            out.append(
                dict(
                    scope=name,
                    unit=unit,
                    demos=len(logs),
                    parsed=stats[:, 0].sum(),
                    aligned=stats[:, 1].sum(),
                    two_ids=(stats[:, 2] == 2).sum(),
                    total=len(f),
                    prior_both=f.both_prior.sum(),
                    distinct=f.distinct.sum(),
                    xyz_correct=f.correct.sum(),
                    anchored_correct=f.anchored_correct.sum(),
                    changed=f.changed.sum(),
                    floor_correct=f.floor_correct.sum(),
                    route_site_correct=f.route_site.sum() if unit == "windows" else np.nan,
                    min_floor_gap=f.margin_z.min(),
                )
            )
    pd.DataFrame(out).to_csv(OUT / "plantsite.csv", index=False)


if __name__ == "__main__":
    main()
