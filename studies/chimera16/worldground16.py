"""Unresolved C4 events at the +16 read. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldmargin16 import main as run


def events(d, r, tick):
    data = np.zeros((len(r), 10))
    for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
        key = f"{series}_{demo}.npz"
        with np.load(OUT / "smokecenters_local" / key) as f:
            bounds = f["rounds"][d.iloc[r[ids]]["round"].to_numpy() - 1]
        with np.load(OUT / "riebeckite_local" / "crocoiteeuclasegaledrop" / key) as f:
            drops = f["bomb_dropped"]
            pickups = f["bomb_pickup"][:, 0]
        for i, (start, end) in zip(ids, bounds, strict=True):
            cut = tick[i] + 16
            a = drops[(drops[:, 0] >= start) & (drops[:, 0] <= cut)]
            p = pickups[(pickups >= start) & (pickups <= cut)]
            data[i, 6] = np.any(p > tick[i])
            data[i, 7] = np.any(a[:, 0] > tick[i])
            if not len(a):
                continue
            stamp = a[:, 0].max()
            last = a[a[:, 0] == stamp]
            if np.any(p > stamp):
                continue
            if len(last) != 1 or np.any(p == stamp):
                data[i, 8] = 1
                continue
            data[i, 0] = 1
            data[i, 1] = (cut - stamp) / 64
            point = last[0, 1:]
            if np.isfinite(point).all() and np.linalg.norm(point) > 1:
                data[i, 2:5] = point
                data[i, 5] = 1
            # Label only. Do not require the round to last five seconds.
            after = pickups[(pickups > cut) & (pickups < end) & (pickups <= cut + 320)]
            if len(after):
                data[i, 9] = (after.min() - cut) / 64
    return data


def main():
    rows = []
    counts = []
    calls = []
    t = core()

    def plant(
        split,
        meta,
        g,
        use,
        w,
        fold,
        prob,
        target,
        goal,
        y,
        winner,
        context,
        extra,
        paths,
        parts,
        focus,
        delay,
        tick,
        sets,
        live,
        carrier,
        now,
        u,
        s,
        v,
        wall,
        ready,
        aim,
        d,
        r,
    ):
        ix = np.arange(len(g))
        e = events(d, r, tick)
        ground = e[:, 0] > 0
        valid = e[:, 5] > 0
        wait = e[:, 9]
        pickup = wait > 0
        missing = ~(carrier & live).any(1)
        mask = use & valid
        counts.append(
            dict(
                split=split,
                reads=use.sum(),
                missing=(missing & use).sum(),
                drops=e[use, 7].sum(),
                pickups=e[use, 6].sum(),
                ambiguous=e[use, 8].sum(),
                ground=(use & ground).sum(),
                known=mask.sum(),
                ground_with_tag=(ground & use & ~missing).sum(),
                recovered=(mask & pickup).sum(),
            )
        )
        old = t["x"][:, -1, :, :3]
        point = e[:, None, 2:5]
        dist = np.linalg.norm(now[:, :, :3] - point, axis=2)
        velocity = now[:, :, :3] - old
        peer = rotate(live)
        reach = np.exp(-dist / 600) * live
        state = np.c_[ground, valid, np.log1p(e[:, 1]), e[:, 6:8]]

        def blocks(x):
            return np.c_[x[:, :5].max(1), x[:, 5:].max(1), x[:, :5].sum(1), x[:, 5:].sum(1)]

        base = np.c_[state, blocks(reach) * valid[:, None]]

        def motion(speed):
            approach = np.clip((np.linalg.norm(now[:, :, :3] - speed - point, axis=2) - dist) / 65, -1, 1)
            return np.c_[
                base,
                blocks(reach * approach.clip(min=0)) * valid[:, None],
                blocks(reach * (-approach).clip(min=0)) * valid[:, None],
            ]

        models = {"clock": state, "near": base, "move": motion(velocity), "swap": motion(velocity[ix[:, None], peer])}
        losses = {}
        scores = {}
        for name, z in models.items():
            x = np.c_[context, z]
            coeff = fit(x, pickup, ix, w * valid, True, pen=24)[fold]
            q = expit((x * coeff).sum(1))
            scores[name] = ((q - pickup) ** 2)[:, None]
            for cutoff in [0.5, 0.75]:
                a = np.flatnonzero(mask & (q >= cutoff))
                seq = a[np.argsort(tick[a], kind="stable")]
                _, j = np.unique(g[seq], return_index=True)
                sel = seq[j]
                good = sel[pickup[sel]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        rounds=len(np.unique(g[mask])),
                        calls=len(sel),
                        expected=q[sel].sum(),
                        hits=len(good),
                        errors=len(sel) - len(good),
                        median_s=np.median(wait[good]) if len(good) else np.nan,
                        one_s=(wait[good] >= 1).sum(),
                    )
                )
            for label, train, test in [(name, x, x), (name + "_pickup", np.c_[x, valid * pickup], np.c_[x, valid * q])]:
                co = fit(np.c_[train, extra[ix, target]], y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
                k = test.shape[1]
                eta = (test * co[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, co[:, k:])
                if label != name:
                    eta -= test[:, [-1]] * co[:, [k - 1]]
                    p = expit(eta) + test[:, [-1]] * (expit(eta + co[:, [k - 1]]) - expit(eta))
                else:
                    p = expit(eta)
                losses[label] = (((p * prob).sum(1) - y) ** 2)[:, None]
        losses["site"] = ((winner - y) ** 2)[:, None]
        checks = [("near", "clock"), ("move", "near"), ("move", "swap")]
        compare(rows, meta, g, mask, 16, "ground", split, scores, checks, ["pickup"])
        for scope, eligible in [("all", use), ("ground", mask)]:
            compare(
                rows,
                meta,
                g,
                eligible,
                16,
                scope,
                split,
                losses,
                checks + [(k, "site") for k in losses if k != "site"] + [(k + "_pickup", k) for k in models],
                ["winner"],
            )
        print(counts[-1], flush=True)

    run(plant)
    for suffix, table in [("", rows), ("_counts", counts), ("_calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("worldground16" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
