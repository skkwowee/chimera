"""Separate planting from destination, including carrier exposure. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldmargin16 import main as run


def main():
    rows = []
    calls = []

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
        n = len(g)
        ix = np.arange(n)
        planted = goal.any(1)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=core()["clock"] + 0.25)), u, eye[u, s], body[u, v]
        )
        visible = wall[:, 2] & ready & ~fog
        peer = rotate(live)

        def exposure(tag):
            active = tag & live
            z = np.zeros((n, 10))
            np.maximum.at(z, (u, s), aim * visible * active[u, v])
            threat = z @ (~sets).T
            dead = active.astype(float) @ sets.T
            health = (active * now[:, :, 5] / 100).sum(1)
            return np.stack([dead, threat * (1 - dead), np.broadcast_to(health[:, None], dead.shape)], 2)

        swapped = np.zeros_like(carrier)
        a, b = np.where(carrier & live)
        swapped[a, peer[a, b]] = True
        # Symmetric read features, with changes under each hypothetical casualty set.
        route = np.concatenate([parts.max(2), (parts * focus[:, :, :, None]).sum(2)], 2)

        def stage(z):
            return np.concatenate([np.broadcast_to(z[:, :1], z.shape), z - z[:, :1]], 2)

        delta = extra[:, :, :3]

        def fitpath(z, label, weight=w):
            x = np.c_[context, z[ix, target]]
            beta = fit(x, label, ix, weight, True, pen=32)[fold]
            k = context.shape[1]
            return expit((context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", z, beta[:, k:]))

        # Mirror A and B to avoid a site-index intercept.
        diff = stage(parts[:, :, 0] - parts[:, :, 1])
        x = diff[ix, target]
        coef = fit(
            np.c_[np.ones(2 * n), np.r_[x, -x]],
            np.r_[goal[:, 0], goal[:, 1]],
            np.arange(2 * n),
            np.tile(w * planted, (1, 2)) * 0.5,
            True,
            pen=32,
        )[fold, 1:]
        choose = expit(np.einsum("npf,nf->np", diff, coef))
        allocation = np.stack([choose, 1 - choose], 2)
        old = paths / paths.sum(2, keepdims=True)
        # Same outcome head for every marginalization.
        z = np.c_[context, extra[ix, target], planted]
        beta = fit(z, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        k = context.shape[1]
        eta = (context * beta[:, :k]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, k:-1])
        absent = expit(eta)
        gain = expit(eta + beta[:, [-1]]) - absent
        losses = {}

        def evaluate(name, mass, share):
            est = (prob[:, :, None] * mass[:, :, None] * share).sum(1)
            err = est - goal
            win = (prob * (absent + mass * gain)).sum(1)
            assert np.allclose(est.sum(1), (prob * mass).sum(1))
            losses[name] = np.c_[(err**2).sum(1) + err.sum(1) ** 2, err.sum(1) ** 2, (win - y) ** 2]
            for cutoff in [0.5, 0.65, 0.8]:
                cand = np.flatnonzero(use & (est.max(1) >= cutoff))
                seq = cand[np.argsort(tick[cand], kind="stable")]
                _, j = np.unique(g[seq], return_index=True)
                a = seq[j]
                good = a[goal[a, est[a].argmax(1)]]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        rounds=len(np.unique(g[use])),
                        plants=len(np.unique(g[use & planted])),
                        calls=len(a),
                        hits=len(good),
                        expected=est.max(1)[a].sum(),
                        errors=len(a) - len(good),
                        no_plant=(~planted[a]).sum(),
                        median_s=np.median(delay[good]) if len(good) else np.nan,
                        five_s=(delay[good] >= 5).sum(),
                    )
                )

        evaluate("assign", paths.sum(2), old)
        evaluate("choice", paths.sum(2), allocation)
        base = np.concatenate([delta, stage(route)], 2)
        chance = fitpath(base, planted)
        evaluate("chance", chance, old)
        evaluate("split", chance, allocation)
        for name, tag in [("carrier", carrier), ("peer", swapped)]:
            features = np.concatenate([base, stage(exposure(tag))], 2)
            evaluate(name, fitpath(features, planted), allocation)
        tests = (
            [("split", k) for k in ["assign", "choice", "chance"]]
            + [("carrier", k) for k in ["assign", "split", "peer"]]
            + [("chance", "assign"), ("choice", "assign")]
        )
        compare(rows, meta, g, use, 16, "routes", split, losses, tests, ["destination", "plant", "winner"])
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "round",
            split,
            {**{k: v[:, 2:] for k, v in losses.items()}, "site": ((winner - y) ** 2)[:, None]},
            [(k, "site") for k in ["assign", "split", "carrier"]],
            ["winner"],
        )
        print(split, flush=True)

    run(plant)
    pd.DataFrame(rows).to_csv(OUT / "worldplant16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldplant16_rounds.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
