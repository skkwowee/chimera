"""Separate team damage totals from survivor allocation. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from worldbroad16 import OUT, compare, fit
from worldchip16 import main as run


def main():
    rows = []

    def budget(
        split,
        meta,
        g,
        use,
        w,
        fold,
        prob,
        target,
        y,
        winner,
        extra,
        context,
        dist,
        sets,
        live,
        hp,
        truth,
        full,
        side,
        carrier,
    ):
        n = len(g)
        ix = np.arange(n)
        alive = live[:, None, :] & ~sets[None]
        cap = alive * (hp[:, None, :] / 100)

        def teams(z):
            return z.reshape(*z.shape[:-1], 2, 5).sum(-1)

        capacity = teams(cap)
        actual = teams(truth)
        assert (actual[use] <= capacity[ix, target][use] + 1e-6).all()
        h, k = np.where(alive[ix, target])
        frac = truth[h, k] * 100 / np.maximum(1, hp[h, k])

        def individual(pen):
            beta = fit(full[h, k], frac, np.arange(len(h)), w[:, h], True, pen=pen)
            return expit(np.einsum("npf,nf->np", full, beta[fold]))

        local = individual(32)
        regular = individual(256)
        # Fit each side's fraction of remaining HP lost conditional on casualties.
        livecount = teams(alive)
        x = np.stack(
            [
                np.ones_like(capacity),
                capacity,
                livecount,
                livecount[:, :, ::-1],
                capacity[:, :, ::-1],
                teams(alive * full[:, None, :, 5]),
                teams(alive * full[:, None, :, 8]),
                teams(alive * full[:, None, :, 3]),
                teams(alive * full[:, None, :, 6]),
                teams(alive * full[:, None, :, 7]),
            ],
            -1,
        )
        den = capacity[ix, target]
        a, b = np.where(den > 0)
        beta = fit(x[a, target[a], b], actual[a, b] / den[a, b], np.arange(len(a)), w[:, a], True, pen=32)
        pooled = capacity * expit(np.einsum("npsf,nf->nps", x, beta[fold]))
        fixed = teams(cap * regular[:, None, :])
        # Rotate fractions only among surviving teammates within each casualty path.
        peer = local[:, None, :] + np.zeros_like(cap)
        slots = np.arange(10)
        for step in range(4, 0, -1):
            other = 5 * (slots // 5) + (slots + step) % 5
            peer = np.where(alive[:, :, other], local[:, None, other], peer)

        def allocate(amount, weight):
            available = cap.reshape(n, len(sets), 2, 5)
            assigned = np.zeros_like(available, dtype=float)
            pref = np.broadcast_to(weight, cap.shape).reshape(available.shape)
            for _ in range(5):
                free = available - assigned
                z = free * pref
                left = np.maximum(0, amount - assigned.sum(-1))
                part = left[..., None] * z / np.maximum(z.sum(-1, keepdims=True), 1e-20)
                assigned += np.minimum(free, part)
            np.testing.assert_allclose(assigned.sum(-1), amount, atol=1e-7)
            return assigned.reshape(cap.shape)

        # Weight each player's distance to the sites by the attacking side's current alignment.
        close = np.exp(-dist / 850) * live[:, None, :]
        focus = softmax(close[:, :, :5].sum(2) + 3 * (close * carrier[:, None, :]).sum(2), axis=1)
        access = (focus[:, :, None] * close).sum(1)
        fragility = 1 - hp / 100
        weights = np.stack([np.broadcast_to(side, hp.shape), access * side, fragility * side], 2)
        observed = np.einsum("ni,nif->nf", truth, weights)
        values = {"site": ((winner - y) ** 2)[:, None]}
        losses = {}

        def head(features):
            z = np.c_[context, extra[ix, target], features]
            beta = fit(z, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
            c = context.shape[1]
            e = c + extra.shape[2]
            raw = (context * beta[:, :c]).sum(1)[:, None] + np.einsum("npf,nf->np", extra, beta[:, c:e])

            def value(z):
                pred = (prob * expit(raw + np.einsum("npf,nf->np", z, beta[:, e:]))).sum(1)
                return ((pred - y) ** 2)[:, None]

            return value

        role = head(observed)
        plain = head(observed[:, :1])
        values["zero"] = role(np.zeros((n, 1, 3)))
        direct = np.c_[
            context, extra[:, 0], np.einsum("npf,p->nf", full, side), np.einsum("npf,np->nf", full, access * side)
        ]
        beta = fit(direct, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
        values["direct"] = ((expit((direct * beta).sum(1)) - y) ** 2)[:, None]
        for name, z in [
            ("raw", cap * local[:, None, :]),
            ("regular", cap * regular[:, None, :]),
            ("fixed", allocate(fixed, local[:, None, :])),
            ("peer", allocate(fixed, peer)),
            ("uniform", allocate(fixed, 1.0)),
            ("pooled", allocate(pooled, local[:, None, :])),
        ]:
            assert (z >= -1e-7).all() and (z <= cap + 1e-7).all()
            est = np.einsum("np,npi->ni", prob, z)
            path = np.einsum("npi,nif->npf", z, weights)
            err = np.einsum("np,npf->nf", prob, path) - observed
            losses[name] = np.c_[((est - truth) ** 2).sum(1), ((teams(est) - actual) ** 2).sum(1), err**2]
            values[name] = role(path)
            values[name + "_plain"] = plain(path[:, :, :1])
        for key in ["peer", "uniform", "regular"]:
            np.testing.assert_allclose(values["fixed_plain"], values[key + "_plain"], atol=1e-8)
        pairs = [("fixed", k) for k in ["raw", "regular", "peer", "uniform", "pooled"]] + [("pooled", "raw")]
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "survivor",
            split,
            losses,
            pairs,
            ["individual", "team", "balance", "access", "fragile"],
        )
        compare(
            rows,
            meta,
            g,
            use,
            16,
            "round",
            split,
            values,
            pairs + [(a, b) for a in ["fixed", "pooled", "raw"] for b in [a + "_plain", "zero", "site", "direct"]],
            ["winner"],
        )
        print(split, flush=True)

    run(budget)
    pd.DataFrame(rows).to_csv(OUT / "worldbudget16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
