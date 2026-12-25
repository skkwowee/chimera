"""Does removing the only current observer predict the next attack? Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def main():
    rows = []
    alerts = []
    named = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        t = core()
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        fog = obscured(
            clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25)), u, eye[u, s], body[u, v]
        )
        seen = ready & wall[:, 2] & ~fog
        looking = seen & (aim >= np.exp(-1))
        peer = rotate(old[:, :, 5] > 0)

        def matrix(z):
            m = np.zeros((n, 10, 10), bool)
            m[u, s, v] = z
            return m

        def coverage(z):
            m = matrix(z)
            unique = m & (m.sum(1)[:, None, :] == 1)
            return m, unique

        view, sole = coverage(looking)
        wide, only = coverage(seen)
        # Loss for any surviving opponent, or for a player other than the killer.
        loss = sole[u, v].any(1)
        other = (sole[u, v] & (np.arange(10) != s[:, None])).any(1)
        role = np.stack([s[i] == s[j], s[i] == v[j], s[i] // 5 == s[j] // 5], 1)
        train = first[i]
        h, grp = np.unique(i[train], return_inverse=True)

        def group(z):
            return np.bincount(u, z, minlength=n)

        def aggregate(z):
            return np.bincount(i, z, minlength=len(u))

        def actor(z):
            return np.bincount(u * 10 + s, z, minlength=n * 10).reshape(n, 10)

        labels = actor(second)
        repeat = group(aggregate(first[i] & second[j] & role[:, 0]))
        reply = group(aggregate(first[i] & second[j] & role[:, 1]))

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
            scores = {}
            cond = {}
            for key, signal in [("sole", loss), ("outside", other)]:
                risk = group(p * signal)
                event = group(first & signal) > 0
                lead = group(first * dt)
                for threshold in [0.1, 0.2, 0.35]:
                    flag = use & (risk >= threshold)
                    hit = flag & event
                    alerts.append(
                        dict(
                            split=split,
                            model=key,
                            threshold=threshold,
                            reads=use.sum(),
                            events=(event & use).sum(),
                            calls=flag.sum(),
                            hits=hit.sum(),
                            errors=(flag & ~hit).sum(),
                            expected=risk[flag].sum(),
                            median_s=np.median((lead[hit] - 16) / 64) if hit.any() else np.nan,
                            half_s=(hit & (lead >= 48)).sum(),
                        )
                    )
            # Name a victim and an opponent they alone cover at the read.
            for key, exclude in [("sole", False), ("outside", True)]:
                possible = sole[u, v] & ((np.arange(10) != s[:, None]) if exclude else True)
                risk = np.zeros((n, 10, 10))
                actual = np.zeros_like(risk)
                np.add.at(risk, (u, v), possible * p[:, None])
                np.add.at(actual, (u, v), possible * first[:, None])
                pick = risk.reshape(n, 100).argmax(1)
                confidence = risk.reshape(n, 100).max(1)
                correct = actual.reshape(n, 100)[np.arange(n), pick] > 0
                event = actual.any((1, 2))
                np.testing.assert_array_equal(event, group(first * (other if exclude else loss)) > 0)
                for threshold in [0.1, 0.2, 0.35, 0.5]:
                    index = np.flatnonzero(use & (confidence >= threshold))
                    order = index[np.argsort(t["tick"][index], kind="stable")]
                    _, idx = np.unique(g[order], return_index=True)
                    called = order[idx]
                    hit = called[correct[called]]
                    times = (lead[hit] - 16) / 64
                    named.append(
                        dict(
                            split=split,
                            model=key,
                            threshold=threshold,
                            rounds=len(np.unique(g[use])),
                            eligible=len(np.unique(g[event & use])),
                            calls=len(called),
                            expected=confidence[called].sum(),
                            hits=len(hit),
                            errors=len(called) - len(hit),
                            median_s=np.median(times) if len(hit) else np.nan,
                            half_s=(times >= 0.5).sum(),
                            second_s=(times >= 1).sum(),
                        )
                    )

            def evaluate(name, b):
                norm = 1 / (1 + aggregate(b))
                stop = p * norm
                joint = stop[i] * b
                q = np.zeros_like(prob)
                q[:, 0] = 1 - group(p)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                win = forecast(extra, prob=q)
                if name == "base":
                    np.testing.assert_allclose(win, winner)
                pred = np.bincount(j, joint, minlength=len(u))
                err = pred - second
                scores[name] = np.c_[
                    group(err**2) + group(err) ** 2,
                    ((actor(pred) - labels) ** 2).sum(1) + group(err) ** 2,
                    (group(aggregate(joint * role[:, 0])) - repeat) ** 2,
                    (group(aggregate(joint * role[:, 1])) - reply) ** 2,
                    (win - y) ** 2,
                ]
                err2 = b[train] * norm[i[train]] - second[j[train]]
                cond[name] = (
                    np.bincount(u[i[train]], err2**2, minlength=n)[:, None]
                    + np.bincount(u[i[train]], err2, minlength=n)[:, None] ** 2
                )

            evaluate("base", rate)
            for name, signals in [
                ("role", []),
                ("view", [view]),
                ("sole", [view, sole]),
                ("wide", [wide, only]),
                ("peer", [view, sole]),
                ("reverse", [view, sole]),
            ]:
                victim = peer[u, v] if name == "peer" else v
                parts = [role]
                for m in signals:
                    if name == "reverse":
                        m = m.transpose(0, 2, 1)
                    parts.append(
                        np.stack([m[u[i], victim[i], s[j]], m[u[i], victim[i], v[j]], m[u[i], victim[i], s[i]]], 1)
                    )
                z = np.concatenate(parts, 1)
                x = np.c_[edge[j[train]], z[train]]
                co = np.vstack(
                    [fit(x, second[j[train]], grp, w[k : k + 6, u[h]], True, pen=32) for k in range(0, len(w), 6)]
                )
                cut = edge.shape[1]
                raw = (edge * co[fold[u], :cut]).sum(1)[j]
                for col in range(z.shape[1]):
                    raw += z[:, col] * co[fold[u[i]], cut + col]
                evaluate(name, np.exp(raw))
            pairs = [("sole", k) for k in ["base", "role", "view", "wide", "peer", "reverse"]] + [("role", "base")]
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "forecast",
                split,
                scores,
                pairs,
                ["second", "actor", "repeat", "reply", "winner"],
            )
            for name, mask in [("first", first), ("lost", first & loss)]:
                test = use & (group(mask) > 0)
                print(split, name, test.sum(), flush=True)
                compare(rows, meta, g, test, 16, name, split, cond, pairs, ["second"])

        return score

    run(chain=chain)
    pd.DataFrame(rows).to_csv(OUT / "worldlane16.csv", index=False, float_format="%.10f")
    pd.DataFrame(named).to_csv(OUT / "worldlane16_named.csv", index=False, float_format="%.6f")
    pd.DataFrame(alerts).to_csv(OUT / "worldlane16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
