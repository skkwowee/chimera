"""Split fixed first-hit mass by learned timing, first alert per round. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldhazard16 import main as run


def main():
    rows = []
    calls = []
    calibration = []
    tick = core()["tick"]

    def partition(
        split,
        meta,
        g,
        use,
        w,
        fold,
        train,
        u,
        s,
        v,
        hit,
        stamp,
        legal,
        designs,
        shot,
        access,
        projected,
        group,
        noearly,
    ):
        n = len(g)
        early = hit & (stamp < 48)
        late = hit & (stamp >= 48)
        fresh = ~shot & ~access
        x = designs["rank"]
        anyhit = train(x, hit)
        before = train(x, early)
        after = train(x, late, legal & noearly) * (1 - group(before))
        order = after / (after + before)
        wt = w[:, u[hit]]
        prior = ((wt @ late[hit]) / wt.sum(1))[fold[u]]

        def total(z):
            return np.bincount(u, z, minlength=n)

        def loss(z):
            err = z * legal
            return total(err**2) + (np.bincount(10 * u + s, err, minlength=10 * n).reshape(n, 10) ** 2).sum(1)

        losses = {}

        def evaluate(name, pr, mass=anyhit):
            q = mass * pr
            pre = mass * (1 - pr)
            np.testing.assert_allclose(q + pre, mass, atol=1e-9)
            assert (group(q + pre) <= 1 + 1e-8).all()
            losses[name] = np.c_[
                loss(q - late),
                loss(pre - early),
                loss(q + pre - hit),
                total(hit * (pr - late) ** 2),
                loss((q - late) * fresh),
            ]
            for scope, mask in [("all", np.ones(len(u), bool)), ("fresh", fresh)]:
                risk = q * mask
                peak = np.zeros(n)
                np.maximum.at(peak, u, risk)
                pick = np.full(n, len(u))
                np.minimum.at(pick, u, np.where(risk == peak[u], np.arange(len(u)), len(u)))
                event = use & (total(late & mask) > 0)
                for cutoff in [0.05, 0.1, 0.2, 0.35]:
                    cand = np.flatnonzero(use & (peak >= cutoff))
                    seq = cand[np.argsort(tick[cand], kind="stable")]
                    _, idx = np.unique(g[seq], return_index=True)
                    selected = seq[idx]
                    assert len(selected) == len(np.unique(g[selected]))
                    pos = pick[selected]
                    good = pos[late[pos]]
                    lead = (stamp[good] - 16) / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            scope=scope,
                            threshold=cutoff,
                            rounds=len(np.unique(g[use])),
                            eligible=len(np.unique(g[event])),
                            calls=len(pos),
                            hits=len(good),
                            errors=len(pos) - len(good),
                            early=early[pos].sum(),
                            expected=risk[pos].sum(),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            second_s=(lead >= 1).sum(),
                        )
                    )
                    if cutoff == 0.05:
                        for lo, hi in zip([0.05, 0.1, 0.2, 0.35], [0.1, 0.2, 0.35, 1.01], strict=True):
                            b = pos[(risk[pos] >= lo) & (risk[pos] < hi)]
                            calibration.append(
                                dict(
                                    split=split,
                                    model=name,
                                    scope=scope,
                                    lower=lo,
                                    calls=len(b),
                                    hits=late[b].sum(),
                                    expected=risk[b].sum(),
                                    early=early[b].sum(),
                                )
                            )

        evaluate("ordered", order, before + after)
        evaluate("ratio", order)
        evaluate("prior", prior)
        for name, z in [
            ("rank", x),
            ("static", designs["static"]),
            ("wrong", designs["wrong"]),
            ("simple", x[:, [0, 1, 2, 4, 6, 9, 15, 16, 17]]),
        ]:
            coef = fit(z[hit], late[hit], np.arange(hit.sum()), wt, True, pen=32)
            pr = expit((z * coef[fold[u]]).sum(1))
            evaluate(name, pr)
        tests = [("rank", k) for k in ["ordered", "ratio", "prior", "static", "wrong", "simple"]] + [
            ("ratio", "ordered"),
            ("simple", "ordered"),
        ]
        compare(
            rows, meta, g, use, 16, "timing", split, losses, tests, ["late", "early", "all", "conditional", "fresh"]
        )
        print(split, flush=True)

    run(partition)
    pd.DataFrame(rows).to_csv(OUT / "worldsplit16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldsplit16_calls.csv", index=False, float_format="%.6f")
    pd.DataFrame(calibration).to_csv(OUT / "worldsplit16_calibration.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
