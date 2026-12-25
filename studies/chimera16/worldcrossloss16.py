"""Does losing angular support change the forecast second gun kill? Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def main():
    rows = []
    calls = []
    t = core()

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        live = old[:, :, 5] > 0
        peer = rotate(live)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25)), u, eye[u, s], body[u, v]
        )
        line = wall[:, 2] & ready & ~fog
        index = np.full((n, 10, 10), -1)
        index[u, s, v] = np.arange(len(u))
        ally = 5 * (s[:, None] // 5) + np.arange(5)
        helper = index[u[:, None], ally, v[:, None]]
        ok = (helper >= 0) & (ally != s[:, None])
        ray = eye[u, s] - body[u, v]
        ray /= np.linalg.norm(ray, axis=1, keepdims=True).clip(1)
        spread = np.sqrt(np.clip((1 - (ray[:, None] * ray[helper]).sum(2)) / 2, 0, 1))
        cover = ok * line[helper]
        cross = cover * (0.25 + 0.75 * aim[helper]) * spread
        raw = np.stack([cover, cross], 2).astype("f")
        total = raw.sum(1)
        global_x = np.c_[total, total[rev]]
        role = np.stack([s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5], 1).astype("f")
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)
        loss = {}

        def removed(k, dead):
            return raw[k, dead % 5] * (s[k, None] // 5 == dead[:, None] // 5)

        def changes(dead):
            return np.column_stack([removed(j, dead), removed(rev[j], dead)])

        lost = changes(v[i])
        wrong = changes(peer[u[i], v[i]])
        assert (lost <= global_x[j] + 1e-5).all()

        def group(z):
            return np.bincount(u, z, minlength=n)

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            second_rate,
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
            def evaluate(name, base, add, rate=None):
                if rate is None:
                    mat = np.c_[base[j[train]], add[train]]
                    co = np.vstack(
                        [fit(mat, second[j[train]], grp, w[l : l + 6, u[h]], True, pen=32) for l in range(0, len(w), 6)]
                    )
                    k = base.shape[1]
                    logit = (base * co[fold[u], :k]).sum(1)[j]
                    for f in range(add.shape[1]):
                        logit += add[:, f] * co[:, k + f][fold[u[i]]]
                    rate = np.exp(logit)
                stop = p / (1 + np.bincount(i, rate, minlength=len(p)))
                joint = stop[i] * rate
                dist = np.zeros_like(prob)
                dist[:, 0] = 1 - group(p)
                np.add.at(dist, (u, 1 + v), stop)
                np.add.at(dist, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(dist.sum(1), 1)
                if name == "site":
                    np.testing.assert_allclose(dist, prob)
                win = forecast(extra, prob=dist)
                if name == "site":
                    np.testing.assert_allclose(win, winner)

                def mass(q):
                    return np.bincount(u[i], q, minlength=n)

                truth = train & second[j]
                trade = mass(joint * role[:, 1])
                repeat = mass(joint * role[:, 0])
                expected = mass(truth * role[:, 1])
                actual = mass(truth * role[:, 0])
                # Full path Brier includes no kill, single edges and ordered pairs.
                single = first & ~(group(second)[u] > 0)
                pair = (
                    mass(joint**2 - 2 * truth * joint)
                    + group(stop**2 - 2 * single * stop)
                    + (dist[:, 0] - (group(first) == 0)) ** 2
                    + group(first)
                )
                loss[name] = np.c_[
                    pair,
                    (trade - expected) ** 2,
                    (repeat - actual) ** 2,
                    1 + (dist**2).sum(1) - 2 * dist[np.arange(n), target],
                    (win - y) ** 2,
                ]
                for kind, q, label in [("trade", trade, expected), ("repeat", repeat, actual)]:
                    for threshold in [0.05, 0.1]:
                        a = np.flatnonzero(use & (q >= threshold))
                        seq = a[np.argsort(t["tick"][a], kind="stable")]
                        _, idx = np.unique(g[seq], return_index=True)
                        sel = seq[idx]
                        good = sel[label[sel] > 0]
                        delay = (group(dt * second)[good] - 16) / 64
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                event=kind,
                                threshold=threshold,
                                rounds=len(np.unique(g[use])),
                                calls=len(sel),
                                hits=len(good),
                                errors=len(sel) - len(good),
                                expected=q[sel].sum(),
                                median_s=np.median(delay) if len(delay) else np.nan,
                                one_s=(delay >= 1).sum(),
                            )
                        )

            x = np.c_[edge, global_x]
            evaluate("site", edge, role, second_rate)
            evaluate("role", edge, role)
            evaluate("frozen", x, role)
            evaluate("lines", x, np.c_[role, lost[:, ::2]])
            evaluate("cross", x, np.c_[role, lost])
            evaluate("peer", x, np.c_[role, wrong])
            tests = [("role", "site"), ("frozen", "role"), ("lines", "frozen")] + [
                ("cross", key) for key in ["site", "role", "frozen", "lines", "peer"]
            ]
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "sequence",
                split,
                loss,
                tests,
                ["path", "trade", "repeat", "casualties", "winner"],
            )
            print(
                split,
                int((train & second[j] & use[u[i]] & (s[i] == v[j])).sum()),
                int((train & second[j] & use[u[i]] & (s[i] == s[j])).sum()),
                flush=True,
            )

        return score

    run(chain=chain)
    pd.DataFrame(rows).to_csv(OUT / "worldcrossloss16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldcrossloss16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
