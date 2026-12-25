"""Competing first damage including no hit and nearer rivals. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, fit
from worldtargetchoice16 import main as run


def main(timing=None):
    rows = []
    calls = []

    def priority(
        u, s, v, rev, now, ready, access, projected, aim, near, shot, step, wrong, hit, stamps, first, i, j, lookup
    ):
        n = len(now)
        key = u * 10 + s
        order = np.argsort(key, kind="stable")
        ids, grp = np.unique(key[order], return_inverse=True)
        h = ids // 10

        def total(z):
            return np.bincount(u, z, minlength=n)

        def group(z):
            return np.bincount(key, z, minlength=n * 10)[key]

        def obs(z):
            return np.bincount(key, z, minlength=n * 10).reshape(n, 10)

        def rival(mask):
            # Max aim among strictly closer, different opponents with estimated access.
            close = np.zeros(len(u))
            any_other = np.zeros(len(u))
            for offset in range(1, 5):
                for sign in [-1, 1]:
                    r = np.roll(order, offset * sign)
                    ok = (key[order] == key[r]) & mask[r]
                    any_other[order] = np.maximum(any_other[order], aim[r] * ok)
                    close[order] = np.maximum(close[order], aim[r] * ok * (near[r] > near[order]))
            return np.c_[any_other, close, close * mask, close * aim]

        base = np.c_[
            np.ones(len(u)),
            near,
            aim,
            aim[rev],
            access,
            access[rev],
            access * aim,
            access[rev] * aim[rev],
            ready,
            shot,
            step,
            shot[rev],
            step[rev],
            now[u, s, 5] / 100,
            now[u, v, 5] / 100,
            shot * aim,
        ]
        motion = np.c_[projected, projected * aim, projected[rev], projected[rev] * aim[rev]]
        comp = np.c_[rival(access), rival(projected)]
        designs = {
            "static": base,
            "project": np.c_[base, motion],
            "rank": np.c_[base, motion, comp],
            "wrong": np.c_[base, motion, comp[wrong]],
            "other": np.c_[base, motion, comp[:, [0, 4]]],
        }
        seen = access | projected
        multiple = group(seen) > 1
        contested = total(multiple) > 0
        stamp = stamps[u, s, v]
        ties = (stamp < 999) & (stamp == stamps.min(2)[u, s]) & ~hit
        legal = group(ties) == 0

        if timing is not None:
            return timing(u, s, v, hit, stamp, legal, designs, shot, access, projected, i, j, lookup)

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
            losses = {}
            wins = {"base": ((winner - y) ** 2)[:, None]}
            for name, x in designs.items():
                weights = w[:, h] * legal[order[np.unique(grp, return_index=True)[1]]]
                coef = np.vstack(
                    [fit(x[order], hit[order], grp, weights[k : k + 4], True, pen=32) for k in range(0, len(w), 4)]
                )
                raw = np.exp((x * coef[fold[u]]).sum(1))
                pr = raw / (1 + group(raw))
                err = (pr - hit) * legal
                conditional = raw / group(raw)
                losses[name] = np.c_[
                    total(err**2) + (obs(err) ** 2).sum(1),
                    (obs(err) ** 2).sum(1),
                    total((conditional - hit) ** 2 * group(hit)),
                    total(err**2 * multiple) + (obs(err * multiple) ** 2).sum(1),
                ]
                # Preserve first-killer identity probabilities, changing only victim shares.
                a = group(p) * conditional
                np.testing.assert_allclose(obs(a), obs(p), atol=1e-9)
                stop = a / (1 + np.bincount(i, rate, minlength=len(a)))
                joint = stop[i] * rate
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                wins[name] = ((forecast(extra, prob=q) - y) ** 2)[:, None]
                peak = np.zeros(n)
                np.maximum.at(peak, u, pr)
                pick = np.full(n, len(u))
                np.minimum.at(pick, u, np.where((pr == peak[u]), np.arange(len(u)), len(u)))
                for threshold in [0.2, 0.35, 0.5]:
                    flag = use & (peak >= threshold)
                    pos = pick[flag]
                    good = pos[hit[pos]]
                    lead = (stamp[good] - 16) / 64
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=threshold,
                            reads=use.sum(),
                            ties=(use & (total(ties) > 0)).sum(),
                            events=(use & (total(hit) > 0)).sum(),
                            choices=(use[u] & hit & multiple).sum(),
                            nearer=(use[u] & hit & multiple & (comp[:, 1] > 0)).sum(),
                            calls=len(pos),
                            expected=peak[flag].sum(),
                            hits=len(good),
                            errors=len(pos) - len(good),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            half_s=(lead >= 0.5).sum(),
                        )
                    )
            tests = [("rank", k) for k in ["static", "project", "wrong", "other"]] + [("project", "static")]
            compare(rows, meta, g, use, 16, "damage", split, losses, tests, ["pair", "any", "given_hit", "multiple"])
            compare(
                rows,
                meta,
                g,
                use & contested,
                16,
                "access",
                split,
                {k: z[:, 3:] for k, z in losses.items()},
                tests,
                ["multiple"],
            )
            compare(
                rows, meta, g, use, 16, "winner", split, wins, tests + [("rank", "base"), ("project", "base")], ["win"]
            )
            print(split, flush=True)

        return score

    run(priority)
    if timing is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldpriority16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldpriority16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
