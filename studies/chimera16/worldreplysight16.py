"""Sight and damage in timed replies at observed kills. Development only."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from sight16 import TriangleMesh, clear, rtcore_scene
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, development, fit
from worldrefresh16 import main as run


def contacts(row, p, q, tick, delta, current, after, designs):
    t = core()
    d = development()[0]
    r = t["r"]
    np.testing.assert_array_equal(tick, t["tick"] + delta)
    frame = d.iloc[r].reset_index(drop=True)
    eye = current[:, :, :3].copy()
    eye[:, :, 2] += 64 - 18 * current[:, :, 11]
    body = current[:, :, :3].copy()
    body[:, :, 2] += 45 - 14 * current[:, :, 11]
    wall = np.zeros(len(row), bool)
    for name, ids in frame.groupby("map").indices.items():
        tri = np.fromfile(Path.home() / ".awpy" / f"tris/de_{name}.tri", dtype="<f4").reshape(-1, 3, 3)
        scene = rtcore_scene.EmbreeScene()
        mesh = TriangleMesh(scene, tri)
        sel = np.flatnonzero(np.isin(row, ids))
        k = row[sel]
        origin = eye[k, p[sel]]
        wall[sel] = clear(scene, origin, eye[k, q[sel]]) | clear(scene, origin, body[k, q[sel]])
        del mesh, scene, tri
    fog = obscured(clouds(frame.assign(seconds=t["clock"] + delta / 64)), row, eye[row, p], body[row, q])
    line = wall & ~fog
    # Flash duration is a conservative proxy, not a perception measurement.
    ready = current[row, p, 14] < 0.1
    index = np.full((len(r), 10, 10), -1)
    index[row, p, q] = np.arange(len(row))
    rev = index[row, q, p]
    peer = rotate(after)
    other = index[row, p, peer[row, q]]
    assert (rev >= 0).all() and (other >= 0).all()
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    damage = np.zeros((len(r), 10, 10, 2))
    for k in np.unique(row):
        lo, hi = np.searchsorted(log[:, 0], [key[k], key[k] + 1])
        _, stamp, s, v, gun, kind, hp = log[lo:hi].T
        age = tick[k] - stamp
        hit = (age >= 0) & (age < 32) & (s >= 0) & (v >= 0) & (gun == 1) & (kind == 0) & (hp > 0)
        np.add.at(damage[k], (s[hit], v[hit], (age[hit] >= 8).astype(int)), hp[hit] / 100)
    hurt = damage[row, p, q]
    aim = designs["update"][:, -14]

    def both(z):
        return np.c_[z, z[rev]]

    dry = both(np.c_[wall, wall * aim])
    sight = both(np.c_[line, line * aim])
    flash = both(np.c_[line * ready, line * ready * aim])
    hit = both(hurt)
    full = np.c_[flash, hit]
    return {
        "update": np.empty((len(row), 0)),
        "dry": dry,
        "sight": sight,
        "flash": flash,
        "hit": hit,
        "full": full,
        "peer": full[other],
        "older": np.c_[flash, both(hurt[:, 1])],
        "recent": np.c_[flash, both(hurt[:, 0])],
    }


def main(mix=None, prefix="worldreplysight16", audit=None):
    cache = {}
    rows = []
    calls = []

    def study(
        split,
        meta,
        g,
        mask,
        w,
        fold,
        clocks,
        h,
        row,
        p,
        q,
        actor,
        dead,
        after,
        current,
        role,
        designs,
        second,
        lookup,
        tick,
        delta,
        delay,
        trade,
        y,
        context,
        extra,
        target,
        forecast,
    ):
        n = len(g)
        ix = np.arange(n)
        eligible = mask & (delta <= 96)
        weights = w * (delta <= 96)
        left = np.log(np.maximum(97 - delta[row], 1) / 64)
        late = second & (delay[row] >= 0.5)
        early = second & ~late
        slow = (delay >= 0.5) & (trade > 0)
        losses = {}

        def total(x):
            return np.bincount(row, x, minlength=n)

        def rates(x, label, train, pen=32):
            beta = np.vstack(
                [fit(x, label, h, train[l : l + 5, clocks], True, pen=pen) for l in range(0, len(train), 5)]
            )[fold[row]]
            return np.exp((x * beta).sum(1))

        def assess(name, fast, slowp):
            allp = fast + slowp
            assert np.isfinite(allp).all() and (allp >= 0).all() and (total(allp) <= 1 + 1e-7).all()
            risk = total(slowp * role[:, 1])
            side = np.zeros(extra.shape[:2])
            side[ix, 1 + dead] = 1 - total(allp)
            np.add.at(side, (row, lookup[dead[row], q]), allp)
            win = forecast(extra, prob=side)
            null = (total(allp) - total(second)) ** 2
            loss = total((fast - early) ** 2 + (slowp - late) ** 2) + null
            losses[name] = np.c_[
                loss,
                total((fast - early) ** 2) + (total(fast) - total(early)) ** 2,
                total((slowp - late) ** 2) + (total(slowp) - total(late)) ** 2,
                total((allp - second) ** 2) + null,
                (risk - slow) ** 2,
                (win - y) ** 2,
            ]
            for cutoff in [0.05, 0.1, 0.2]:
                cand = np.flatnonzero(eligible & (risk >= cutoff))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, ind = np.unique(g[seq], return_index=True)
                sel = seq[ind]
                good = sel[slow[sel]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        rounds=len(np.unique(g[eligible])),
                        calls=len(sel),
                        hits=len(good),
                        too_soon=int(trade[sel].sum()) - len(good),
                        errors=len(sel) - len(good),
                        expected=risk[sel].sum(),
                        median_s=np.median(delay[good]) if len(good) else np.nan,
                        one_s=(delay[good] >= 1).sum(),
                    )
                )

        if not cache:
            cache.update(contacts(row, p, q, tick, delta, current, after, designs))
        observed = np.flatnonzero(second)
        estimates = {}
        for name, z in cache.items():
            if (mix is not None or audit is not None) and name not in ("update", "full", "peer", "flash", "hit"):
                continue
            x = np.c_[designs["update"], z]
            raw = rates(x, second, w)
            pred = raw / (1 + total(raw)[row])
            feat = np.c_[np.ones(len(row)), left, role, designs["update"][:, -16:], z]
            beta = fit(
                feat[observed], late[observed], np.arange(len(observed)), weights[:, row[observed]], True, pen=32
            )[fold[row]]
            frac = expit((feat * beta).sum(1))
            estimates[name] = (pred * (1 - frac), pred * frac)
            if audit is None:
                assess(name, *estimates[name])
        if audit is not None:
            return audit(split, meta, g, eligible, row, p, q, early, delay, tick, cache, estimates, total)
        tests = (
            [(key, "update") for key in cache if key != "update"]
            + [("sight", "dry"), ("flash", "sight")]
            + [("full", key) for key in ["flash", "hit", "peer", "older", "recent"]]
        )
        if mix is not None:
            tests = mix(estimates, assess, total, row, cache, designs, rates, weights, early, late, left)
        compare(
            rows,
            meta,
            g,
            eligible,
            16,
            "timing",
            split,
            losses,
            tests,
            ["timed_edge", "early_edge", "late_edge", "edge", "late_trade", "winner"],
        )
        print(split, eligible.sum(), slow[eligible].sum(), flush=True)

    run(study)
    if audit is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / f"{prefix}.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / f"{prefix}_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
