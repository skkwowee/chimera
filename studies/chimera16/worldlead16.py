"""Does early damage precede a fast first kill and a different second attack? Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, fit
from worldtargetchoice16 import main as run


def main():
    rows = []
    calls = []

    def clock(
        u,
        s,
        v,
        first,
        second,
        dt,
        stamp,
        hit,
        edge,
        i,
        j,
        lookup,
        access,
        projected,
        aim,
        near,
        shot,
        step,
        rev,
        ready,
        now,
        wrong,
    ):
        n = len(now)
        early = dt < 48
        damage = stamp < 48
        role = np.c_[np.ones(len(i)), s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5]
        train = first[i]
        ids, grp = np.unique(i[train], return_inverse=True)

        def total(z):
            return np.bincount(u, z, minlength=n)

        def group(z):
            return np.bincount(i, z, minlength=len(u))

        trade = total(group(train & second[j] & (s[i] == v[j])))
        local = np.c_[
            np.ones(len(u)), near, aim, access, access * aim, ready, shot, step, now[u, s, 5] / 100, shot * aim
        ]
        static = np.c_[local, local[rev, 1:]]
        projected_x = np.c_[projected, projected * aim, projected[rev], projected[rev] * aim[rev]]
        full = np.c_[static, projected_x]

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
            assert not (use[u] & first & early & ~damage).any()

            def binary(x, mask, label):
                a = np.flatnonzero(mask)
                b = fit(x[a], label[a], np.arange(len(a)), w[:, u[a]], True, pen=32)
                return expit((x * b[fold[u]]).sum(1))

            def continuation(with_roles):
                extra_role = role[train] if with_roles else role[train, :1]
                x = np.c_[edge[j[train]], extra_role * (2.0 * early[i[train], None] - 1)]
                b = np.vstack(
                    [fit(x, second[j[train]], grp, w[k : k + 6, u[ids]], True, pen=32) for k in range(0, len(w), 6)]
                )
                cut = edge.shape[1]
                raw = (edge * b[fold[u], :cut]).sum(1)[j]
                move = np.zeros(len(i))
                for k in range(extra_role.shape[1]):
                    move += role[:, k] * b[fold[u[i]], cut + k]
                return np.exp(raw + move), np.exp(raw - move)

            r1, r0 = continuation(True)
            timing = {}
            scores = {}

            def evaluate(name, gate, yes=r1, no=r0):
                pos = p * gate
                neg = p * (1 - gate)
                a = pos / (1 + group(yes))
                b = neg / (1 + group(no))
                joint = a[i] * yes + b[i] * no
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(p)
                np.add.at(q, (u, 1 + v), a + b)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                win = forecast(extra, prob=q)
                if name == "site":
                    np.testing.assert_allclose(win, winner)
                err = np.bincount(j, joint, minlength=len(u)) - second
                scores[name] = np.c_[
                    total(err**2) + total(err) ** 2,
                    (total(err)) ** 2,
                    (total(group(joint * role[:, 2])) - trade) ** 2,
                    (win - y) ** 2,
                ]
                if name == "site":
                    return

                def loss(z):
                    return total(z**2) + total(z) ** 2

                timing[name] = np.c_[
                    total(first * (gate - early) ** 2), loss(pos - first * early), loss(neg - first * ~early)
                ]
                peak = np.zeros(n)
                np.maximum.at(peak, u, neg)
                pick = np.full(n, len(u))
                np.minimum.at(pick, u, np.where(neg == peak[u], np.arange(len(u)), len(u)))
                for cutoff in [0.05, 0.1, 0.2]:
                    flag = use & (peak >= cutoff)
                    pos0 = pick[flag]
                    ok = pos0[first[pos0] & ~early[pos0]]
                    lead = (dt[ok] - 16) / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            first=(use[u] & first).sum(),
                            fast=(use[u] & first & early).sum(),
                            hurt=(use[u] & first & damage).sum(),
                            calls=len(pos0),
                            expected=peak[flag].sum(),
                            hits=len(ok),
                            errors=len(pos0) - len(ok),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            second_s=(lead >= 1).sum(),
                        )
                    )

            evaluate("site", np.zeros(len(u)), rate, rate)
            direct = binary(full, first, early)
            convert = binary(full, first & damage, early)
            gated = binary(full, first, damage) * convert
            evaluate("gated", gated)
            evaluate("direct", direct)
            evaluate("edge", binary(edge, first, early))
            edge_convert = binary(edge, first & damage, early)
            evaluate("edge_gate", binary(edge, first, damage) * edge_convert)
            evaluate("edge_transfer", binary(edge, hit, damage) * edge_convert)
            evaluate("transfer", binary(full, hit, damage) * convert)
            evaluate("wrong", binary(np.c_[static, projected_x[wrong]], first, damage) * convert)
            evaluate("static", binary(static, first, damage) * binary(static, first & damage, early))
            evaluate("shared", gated, *continuation(False))
            tests = [("gated", k) for k in ["direct", "transfer", "edge", "wrong", "static"]]
            tests += [("edge_gate", "edge"), ("edge_gate", "edge_transfer"), ("edge", "direct")]
            compare(rows, meta, g, use, 16, "timing", split, timing, tests, ["conditional", "early", "late"])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "transition",
                split,
                scores,
                tests + [("gated", "shared"), ("gated", "site"), ("direct", "site")],
                ["second", "two", "trade", "winner"],
            )
            print(split, flush=True)

        return score

    run(clock=clock)
    pd.DataFrame(rows).to_csv(OUT / "worldlead16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldlead16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
