"""Identify the first teammate damaging a predicted killer. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, fit
from worldreturn16 import main as run


def main(conversion=None):
    rows = []
    alerts = []

    def study(
        keys,
        events,
        t,
        kill_tick,
        kill_actor,
        kill_victim,
        answer_tick,
        first,
        u,
        s,
        v,
        i,
        j,
        local,
        common,
        cover,
        old,
        now,
        sets,
        lookup,
        second,
        dt,
    ):
        n = len(keys)
        who = np.full(n, -1)
        quiet = np.ones((n, 10), bool)
        silent = np.zeros(n, bool)
        ties = np.zeros(n, bool)
        for h0, key in enumerate(keys):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = events[lo:hi].T
            delta = stamp - t["tick"][h0]
            fire = (kind == 2) & (gun == 1) & (src >= 0)
            quiet[h0, src[fire & (delta <= 16) & (delta > 16 - 64)]] = False
            if answer_tick[h0] > 128:
                continue
            valid = (
                (kind == 0)
                & (gun == 1)
                & (src >= 0)
                & (src != kill_victim[h0])
                & (dst == kill_actor[h0])
                & (src // 5 != dst // 5)
                & (dmg > 0)
                & (delta == answer_tick[h0])
            )
            a = np.unique(src[valid])
            assert len(a) > 0
            if len(a) > 1:
                ties[h0] = True
                continue
            who[h0] = a[0]
            silent[h0] = not np.any(fire & (src == a[0]) & (delta <= kill_tick[h0]) & (delta > kill_tick[h0] - 64))
        reply = s[i] == v[j]
        left, right = i[reply], j[reply]
        r = u[left]
        actor = s[right]
        train = first[left] & ~ties[r]
        ids, grp = np.unique(left[train], return_inverse=True)
        truth = first[left] & (actor == who[r])
        assert truth.sum() == (who >= 0).sum()

        def total(z):
            return np.bincount(r, z, minlength=n)

        def group(z):
            return np.bincount(left, z, minlength=len(u))

        count = group(np.ones(len(left)))
        # Rotate within the legal candidates for each possible first kill.
        _, start, size = np.unique(left, return_index=True, return_counts=True)
        assert (np.diff(left) >= 0).all()
        peer = np.arange(len(left)) + 1
        peer[start + size - 1] = start
        assert (left[peer] == left).all() and (actor[peer] != v[left]).all()
        pos = now[r, actor, :3] - now[r, v[left], :3]
        near = np.exp(-np.linalg.norm(pos, axis=1) / 500)
        active = ~quiet[r, actor]
        state = np.c_[common[left], cover[left]]
        individual = np.c_[local[right], near, active, now[r, actor, 8] > 0, now[r, actor, 9]]
        designs = {
            "match": np.c_[state, individual],
            "peer": np.c_[state, individual[peer]],
            "distance": np.c_[state, near, local[right, 4]],
            "alone": np.c_[np.ones(len(left)), individual],
        }

        if conversion is not None:
            return conversion(
                u,
                v,
                i,
                j,
                first,
                second,
                dt,
                reply,
                truth,
                train,
                ids,
                grp,
                designs,
                kill_tick,
                answer_tick,
                ties,
                sets,
                lookup,
            )

        def score(split, meta, g, use, w, fold, p, rate, after, y, winner, forecast, extra):
            test = use & ~ties
            multiple = test & (who >= 0) & (total(first[left]) > 1)
            labels = np.zeros((n, 10))
            labels[r, actor] = 0
            np.add.at(labels, (r, actor), truth)
            np.testing.assert_array_equal(labels.sum(1), who >= 0)
            losses = {}
            choices = {}

            def evaluate(name, pr):
                chance = p[left] * pr
                est = np.zeros((n, 10))
                np.add.at(est, (r, actor), chance)
                err = est - labels
                assert (est.sum(1) <= 1 + 1e-9).all()
                losses[name] = np.c_[
                    (err**2).sum(1) + err.sum(1) ** 2,
                    err.sum(1) ** 2,
                    ((err * quiet).sum(1)) ** 2,
                    ((err * ~quiet).sum(1)) ** 2,
                ]
                mass = group(pr)
                norm = pr / mass[left]
                choices[name] = total(first[left] * (norm - truth) ** 2)[:, None]
                pick = est.argmax(1)
                correct = pick == who
                for threshold in [0.05, 0.1, 0.2, 0.35]:
                    flag = test & (est.max(1) >= threshold)
                    ok = flag & correct
                    lead = (answer_tick[ok] - 16) / 64
                    alerts.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=threshold,
                            reads=test.sum(),
                            ties=(use & ties).sum(),
                            events=(test & (who >= 0)).sum(),
                            silent=(test & silent).sum(),
                            calls=flag.sum(),
                            expected=est.max(1)[flag].sum(),
                            hits=ok.sum(),
                            errors=(flag & ~correct).sum(),
                            quiet_hits=(ok & silent).sum(),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            half_s=(lead >= 0.5).sum(),
                        )
                    )

            evaluate("uniform", after[left] / count[left])
            for key, x in designs.items():
                co = fit(x[train], truth[train], grp, w[:, u[ids]], True, pen=32)
                rate0 = np.exp((x * co[fold[r]]).sum(1))
                evaluate(key, rate0 / (1 + group(rate0)[left]))
                evaluate(key + "_fixed", after[left] * rate0 / group(rate0)[left])
            tests = [("match", k) for k in ["peer", "distance", "alone", "uniform", "match_fixed"]] + [
                ("match_fixed", k) for k in ["uniform", "peer_fixed", "distance_fixed", "alone_fixed"]
            ]
            compare(rows, meta, g, test, 16, "forecast", split, losses, tests, ["who", "any", "quiet", "active"])
            compare(rows, meta, g, multiple, 16, "given_answer", split, choices, tests[:4], ["who"])
            print(split, "multiple", multiple.sum(), "ties", (use & ties).sum(), flush=True)

        return score

    run(study)
    if conversion is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldanswer16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldanswer16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
