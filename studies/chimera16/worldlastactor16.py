"""Condition round value on the last shooter in the two-kill tree. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldrotategate16 import main as run


def main():
    rows = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        idx = np.arange(n)
        live = old[:, :, 5] > 0

        def group(z):
            return np.bincount(u, z, minlength=n)

        def pair(z):
            return np.bincount(u[i], z, minlength=n)

        def actor(a, b, dead):
            peer = b.copy()
            for k in range(4, 0, -1):
                alt = 5 * (b // 5) + (b + k) % 5
                peer = np.where(live[a, alt] & (alt != dead), alt, peer)
            assert (live[a, peer] & (peer != dead) & (peer // 5 == b // 5)).all()
            return peer

        peer1 = actor(u, s, -1)
        peer2 = actor(u[i], s[j], v[i])
        assert (s[j] != v[i]).all()
        one = first & (group(second)[u] == 0)
        both = first[i] & second[j]
        np.testing.assert_array_equal(group(one) + pair(both), group(first))

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            assert (live[use] == (now[use, :, 5] > 0)).all()
            stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
            joint = stop[i] * rate
            key = lookup[v[i], v[j]]
            design = np.c_[context, extra[idx, target]]
            signs = np.where(np.arange(10) < 5, 1.0, -1.0)
            state = (
                np.stack(
                    [now[:, :, 5] / 100, now[:, :, 6] / 100, old[:, :, 15], np.exp(-dist.min(1) / 850), ready_by_slot],
                    2,
                )
                * signs[None, :, None]
            )

            def truth(z):
                return np.array(
                    [group(col[u, s] * one) + pair(col[u[i], s[j]] * both) for col in z.transpose(2, 0, 1)]
                ).T

            def solve(z):
                b = fit(np.c_[design, truth(z)], y * 0.998 + 0.001, idx, w, True, pen=30)[fold]
                k = context.shape[1]
                raw = (context * b[:, :k]).sum(1)[:, None] + np.einsum(
                    "nmk,nk->nm", extra, b[:, k : k + extra.shape[2]]
                )
                value = np.einsum("nsk,nk->ns", z, b[:, design.shape[1] :])

                def predict(t1, t2):
                    return (
                        prob[:, 0] * expit(raw[:, 0])
                        + group(stop * expit(raw[u, 1 + v] + value[u, t1]))
                        + pair(joint * expit(raw[u[i], key] + value[u[i], t2]))
                    )

                return predict(s, s[j]), predict(peer1, peer2)

            baseline = winner
            role, check = solve(np.broadcast_to(signs[None, :, None], (n, 10, 1)))
            np.testing.assert_allclose(role, check)
            actual, wrong = solve(np.concatenate([np.broadcast_to(signs[None, :, None], (n, 10, 1)), state], 2))
            assert np.all((actual >= 0) & (actual <= 1))
            scores = {
                name: ((pred - y) ** 2)[:, None]
                for name, pred in [("site", baseline), ("side", role), ("actor", actual), ("swap", wrong)]
            }
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "all",
                split,
                scores,
                [("actor", "site"), ("actor", "side"), ("actor", "swap"), ("side", "site")],
                ["win"],
            )

        ready_by_slot = np.zeros((n, 10))
        ready_by_slot[u, s] = ready
        return score

    run(chain=chain)
    pd.DataFrame(rows).to_csv(OUT / "worldlastactor16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
