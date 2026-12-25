"""Matched spectator coverage and directed reply identity. Development only."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare
from worldreplysight16 import main as run


def main():
    rows = []
    calls = []

    def audit(split, meta, g, eligible, row, p, q, early, delay, tick, cache, estimates, total):
        update, late = estimates["update"]

        def keep(name):
            f, l = estimates[name]
            return f * (1 - total(late)[row]) / (1 - total(l)[row]).clip(1e-12)

        full = keep("full")

        def share(z):
            return z / total(z)[row].clip(1e-15)

        models = {
            "update": update,
            "full": full,
            "identity": share(full) * total(update)[row],
            "timing": share(update) * total(full)[row],
            "peer": keep("peer"),
            "flash": keep("flash"),
            "damage": keep("hit"),
        }
        event = total(early) > 0
        hurt = cache["hit"].sum(1) > 0
        clear = total(hurt) == 0
        n = len(g)
        assert (total(early) <= 1).all()
        shooter = total(early * (p + 1)) - 1
        victim = total(early * (q + 1)) - 1
        losses = {}
        conditional = {}
        for name, f in models.items():
            assert (f >= 0).all() and (total(f) + total(late) <= 1 + 1e-7).all()
            timing = (total(f) - event) ** 2
            losses[name] = np.c_[total((f - early) ** 2) + timing, timing]
            relative = share(f)

            def marginal(slots, relative=relative):
                m = np.zeros((n, 10))
                np.add.at(m, (row, slots), relative - early)
                return (m**2).sum(1)

            conditional[name] = np.c_[total((relative - early) ** 2), marginal(p), marginal(q)]
            for scope, ok in [("all", np.ones(len(row), bool)), ("quiet_pair", ~hurt)]:
                # At each read choose the most probable eligible shooter and victim.
                cand = np.flatnonzero(eligible[row] & ok)
                ranked = cand[np.argsort(-f[cand], kind="stable")]
                _, idx = np.unique(row[ranked], return_index=True)
                best = ranked[idx]
                peaks = pd.Series(f[best]).groupby(g[row[best]]).max().sort_values(ascending=False).to_numpy()
                rounds = len(np.unique(g[eligible]))
                for fraction in [0.05, 0.1, 0.2]:
                    budget = round(rounds * fraction)
                    threshold = peaks[budget - 1]
                    crossed = best[f[best] >= threshold]
                    seq = crossed[np.argsort(tick[row[crossed]], kind="stable")]
                    _, i = np.unique(g[row[seq]], return_index=True)
                    a = seq[i]
                    assert len(a) == budget
                    r = row[a]
                    hit = early[a]
                    lead = delay[r[hit]]
                    assert ((lead > 0) & (lead < 0.5)).all()
                    calls.append(
                        dict(
                            split=split,
                            scope=scope,
                            model=name,
                            coverage=fraction,
                            threshold=threshold,
                            rounds=rounds,
                            calls=budget,
                            expected=f[a].sum(),
                            hits=hit.sum(),
                            errors=budget - hit.sum(),
                            no_reply=(~event[r]).sum(),
                            wrong_pair=(event[r] & ~hit).sum(),
                            shooter=(shooter[r] == p[a]).sum(),
                            victim=(victim[r] == q[a]).sum(),
                            damaged=hurt[a].sum(),
                            damaged_hits=(hit & hurt[a]).sum(),
                            median_s=np.median(lead) if len(lead) else np.nan,
                            quarter_s=(lead >= 0.25).sum(),
                        )
                    )
        tests = [("full", key) for key in ["update", "identity", "timing", "peer", "flash", "damage"]] + [
            ("identity", "update"),
            ("timing", "update"),
        ]
        for scope, mask in [("all", eligible), ("quiet", eligible & clear)]:
            compare(rows, meta, g, mask, 16, scope, split, losses, tests, ["early_edge", "occurrence"])
            compare(
                rows,
                meta,
                g,
                mask & event,
                16,
                scope,
                split,
                conditional,
                [("full", k) for k in ["update", "peer", "flash", "damage"]],
                ["given_pair", "given_shooter", "given_victim"],
            )
        print(split, eligible.sum(), (eligible & event).sum(), (eligible & event & clear).sum(), flush=True)

    run(audit=audit)
    pd.DataFrame(rows).to_csv(OUT / "worldreplyname16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldreplyname16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
