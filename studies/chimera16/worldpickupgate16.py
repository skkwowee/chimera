"""Audit reference holder deaths and linked C4 recovery. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit, folds, load_forecasts, panel
from worldchain16 import paths
from worldemission16 import signals
from worldinertia16 import OFF, angles, hits
from worldmany16 import outcomes, race
from worldrays16 import rays
from worldsupportgate16 import support
from worldturngate16 import read


def main():
    d, meta, r, g, u, s, v, rev, keep, _, _, x, _, ctx, _, _, _, opener = panel()
    t = core()
    n = len(g)
    ix = np.arange(n)
    old = t["x"][:, -1]
    now = read(d, t, 2)
    keep &= ((old[:, :, 5] > 0) == (now[:, :, 5] > 0)).all(1) & ~now[:, :, 13].any(1)
    mid = read(d, t, 1)
    assert OFF[-3] == -8
    prior = t["x"][:, -3]
    keep &= ~t["miss"][:, -3] & ((old[:, :, 5] > 0) == (mid[:, :, 5] > 0)).all(1)
    hurt = hits(d, r, t, u, s, v)
    dt = outcomes(d, r, t, u, s, v)
    assert (dt[keep[u]] > 16).all()

    def group(p):
        return np.bincount(u, p, minlength=n)

    stamp = np.full(n, 999)
    np.minimum.at(stamp, u, dt)
    first = (dt == stamp[u]) & (dt <= 128)
    first &= group(first)[u] == 1

    data = angles(old, now, mid, prior, u, s, v, rev, x, hurt)
    _, wall, _, ready = rays(d, r, t, old, mid, now, u, s, v)

    def add(z, visible):
        return np.c_[z, visible[:, 1:], visible[rev, 2], ready, visible[:, 2] * ready]

    dry = add(data["full"], wall)
    cue, avail = signals(d, t, r)
    keep &= avail
    designs = support(old, now, u, s, v, rev, wall, ready, cue, data["full"][:, -2], dry)
    i, j, role, second = paths(u, s, v, dt, first)
    edge = designs["context"]
    live = old[:, :, 5] > 0
    held = old[:, :, 15].sum(1) == 1
    owner = old[:, :, 15].argmax(1)
    carrier = old[u, v, 15] > 0
    target = group((dt <= 128) * carrier) > 0
    lead = group((dt <= 128) * carrier * dt).astype(int)
    drop = np.zeros(n, bool)
    earlier = np.zeros(n, bool)
    transfer = np.zeros(n, bool)
    ambiguous = np.zeros(n, bool)
    delay = np.full(n, 99999)
    short = np.zeros(n, bool)
    from collections import Counter

    counts = Counter()
    with np.load(OUT / "breachgrid-local.npz") as f:
        loc = pd.Index(f["r"]).get_indexer(r)
        assert (loc >= 0).all()
        plant = f["delay"][loc] * 64 - t["lag"]
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        z = np.load(OUT / "forkdrops_local" / f"{series}_{demo}.npy")
        start = np.load(OUT / "smokecenters_local" / f"{series}_{demo}.npz")["rounds"][:, 0]
        with np.load(OUT / "riebeckite_local" / "crocoiteeuclasegaledrop" / f"{series}_{demo}.npz") as f:
            rawdrops = f["bomb_dropped"][:, 0]
            rawpick = f["bomb_pickup"][:, 0]
        for k in ids[target[ids] & keep[ids]]:
            rd = d["round"].iat[r[k]]
            death = t["tick"][k] - start[rd - 1] + lead[k]
            same = (z[:, 0] == rd) & (z[:, 2] == owner[k])
            before = same & (z[:, 1] < death) & (z[:, 1] > death - lead[k])
            earlier[k] = before.any()
            transfer[k] = (
                before & (z[:, 4] > 0) & (z[:, 6] == 0) & (z[:, 5] != owner[k]) & (z[:, 1] + z[:, 4] < death)
            ).any()
            matched = z[same & (z[:, 1] == death) & (z[:, 3] == 1)]
            tick = t["tick"][k] + lead[k]
            if not len(matched):
                off = rawdrops - tick
                reason = "other"
                if plant[k] <= lead[k]:
                    reason = "plant"
                elif t["remaining"][k] == lead[k] and (off == 0).any():
                    reason = "terminal_raw_drop"
                elif (off == 0).any():
                    reason = "raw"
                elif (abs(off) <= 3).any():
                    reason = "offset" + str(off[abs(off).argmin()])
                elif ((off < 0) & (off > -lead[k])).any():
                    reason = "earlier_drop"
                counts[reason] += 1
            if len(matched):
                assert (rawdrops == tick).any()
                timely = (rawpick > tick) & (rawpick <= min(tick + 128, t["tick"][k] + t["remaining"][k] - 1))
                assert timely.any() == (0 < matched[0, 4] <= 128)
                if matched[0, 4] > 0:
                    assert (rawpick == tick + matched[0, 4]).any()
                assert len(matched) == 1
                drop[k] = True
                row = matched[0]
                ambiguous[k] = row[6] > 0
                short[k] = row[7] <= 128
                if row[4] > 0:
                    assert row[5] != owner[k]
                    delay[k] = row[4]
    print(counts)
    assert set(counts) <= {"plant", "terminal_raw_drop"}
    exact = drop & ~ambiguous
    recover = exact & (delay <= 128)
    miss = exact & ~recover
    print(
        "deaths drops ambiguous earlier transfer unmatched",
        sum(keep & target),
        drop.sum(),
        ambiguous.sum(),
        sum(earlier & ~drop),
        sum(transfer & ~drop),
        sum(target & keep & ~drop & ~earlier),
        flush=True,
    )
    print(
        "recover short_end_unrecovered within5 median_ticks",
        recover.sum(),
        sum(short & miss),
        sum(exact & (delay <= 320)),
        np.median(delay[recover]),
        flush=True,
    )
    allies = live[:, :5] & (np.arange(5) != owner[:, None])
    dist = np.linalg.norm(now[:, :5, :3] - now[ix, owner, None, :3], axis=2)
    proximity = np.exp(-dist / 500) * allies
    near = proximity.max(1)
    site = t["dist"][ix, 0, :, owner].min(1)
    base = np.c_[np.ones(n), allies.sum(1), live[:, 5:].sum(1), t["clock"] / 115]
    enhanced = np.c_[base, near, proximity.sum(1)]
    designs = dict(count=base, near=enhanced, site=np.c_[enhanced, np.exp(-site / 900)])
    train = first[i]
    h, grp = np.unique(i[train], return_inverse=True)
    rows = []
    alerts = []
    ref = pd.read_csv(OUT / "worldsurvivorgate16.csv")
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        tr, te = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(te.sum(0), use)
        assert not (tr & te).any()
        use = use & keep
        fold = te.argmax(0)
        w = (tr & keep) / np.bincount(g[keep], minlength=len(meta))[g].clip(min=1)
        p = race(edge, first, u, w, fold)
        coef = np.vstack(
            [fit(edge[j[train]], second[j[train]], grp, w[b : b + 6, u[h]], True, pen=32) for b in range(0, len(w), 6)]
        )
        rate = np.exp((edge * coef[fold[u]]).sum(1))[j]
        stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
        joint = stop[i] * rate
        np.testing.assert_allclose(stop + np.bincount(i, joint, minlength=len(p)), p)
        risk = group(carrier * (p + np.bincount(j, joint, minlength=len(p))))
        pred = {}
        conditional = {}
        for name, features in designs.items():
            b = fit(features, recover * 0.998 + 0.001, ix, w * exact, True, pen=12)[fold]
            q = expit((features * b).sum(1))
            conditional[name] = ((q - recover) ** 2)[:, None]
            pred[name] = risk * (1 - q)
        # Fit a competing endpoint for the reference death ending the round or following a plant.
        gate = np.c_[base, allies.sum(1) == 0, allies.sum(1) == 1]
        b = fit(gate, exact * 0.998 + 0.001, ix, w * target, True, pen=12)[fold]
        prob = expit((gate * b).sum(1))
        for k in ["count", "near", "site"]:
            pred["stage_" + k] = pred[k] * prob
        pred["raw"] = risk
        ok = use & held & ~ambiguous
        compare(
            rows,
            meta,
            g,
            use & exact,
            16,
            "drop",
            split,
            conditional,
            [("near", "count"), ("site", "near")],
            ["pickup"],
        )
        compare(
            rows,
            meta,
            g,
            ok,
            16,
            "held",
            split,
            {k: ((val - miss) ** 2)[:, None] for k, val in pred.items()},
            [
                ("near", "count"),
                ("site", "near"),
                ("near", "raw"),
                ("stage_near", "near"),
                ("stage_near", "stage_count"),
                ("stage_site", "stage_near"),
            ],
            ["unrecovered"],
        )
        prior = ref.query("split==@split and scope=='held' and design=='forecast_vs_mean'")
        check = []
        compare(
            check,
            meta,
            g,
            use & held,
            16,
            "held",
            split,
            {"a": ((risk - target) ** 2)[:, None], "b": np.zeros((n, 1))},
            [("a", "b")],
            ["carrier"],
        )
        np.testing.assert_allclose(prior.one, check[0]["one"], atol=1e-8)
        for name, val in pred.items():
            for cutoff in [0, 0.25, 0.5]:
                flag = ok & (val >= cutoff)
                good = flag & miss
                alerts.append(
                    dict(
                        split=split,
                        model=name,
                        cutoff=cutoff,
                        windows=ok.sum(),
                        events=(ok & miss).sum(),
                        flags=flag.sum(),
                        expected=val[flag].sum(),
                        hits=good.sum(),
                        false=(flag & ~miss).sum(),
                        lead_s=np.median(lead[good] - 16) / 64 if good.any() else np.nan,
                    )
                )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldpickupgate16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldpickupgate16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
