"""Forecast near-term survivor damage and site approach at +16 ticks. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from inletrole16 import routes
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldrotategate16 import main as run
from worldturngate16 import read


def main(study=None):
    rows = []
    summary = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        t = core()
        future = read(d, t, 3)
        n = len(r)
        ix = np.arange(n)
        live = old[:, :, 5] > 0
        a, b = np.where(live)
        peer = rotate(live)
        cue, _ = signals(d, t, r)
        step = now[:, :, :3] - old[:, :, :3]
        projected = now.copy()
        projected[:, :, :3] += step / np.maximum(1, np.linalg.norm(step, axis=2, keepdims=True) / 70)
        # The second entry is solely for labels. Never drop windows based on future survival.
        nav, _ = routes(d.iloc[r], np.stack([projected, future], 1))

        def strongest(z):
            out = np.zeros_like(live, float)
            np.maximum.at(out, (u, v), z)
            return out[a, b]

        ids = np.full((n, 10, 10), -1)
        ids[u, s, v] = np.arange(len(u))
        attacker = ids[u, peer[u, s], v]
        victim = ids[u, s, peer[u, v]]
        assert (attacker >= 0).all() and (victim >= 0).all()
        distance = np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1)

        def threats(alignment):
            # Preserve geometry, flash readiness and emitted cues at the actual slots.
            contact = wall[:, 2] * ready * alignment
            return np.c_[
                strongest(contact),
                strongest(contact[rev]),
                strongest(alignment),
                strongest(wall[:, 2]),
                strongest(np.exp(-distance / 600)),
                strongest(alignment * cue[u, s, 0]),
                strongest(alignment * cue[u, s, 1]),
            ]

        threat = threats(aim)
        wrong_shooter = threats(aim[attacker])
        wrong_target = threats(aim[victim])

        if study is not None:
            evaluate = study(d, r, t, old, now, u, s, v, wall, ready, aim, attacker, cue, strongest, a, b)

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
            hp = now[a, b, 5]
            later = future[a, b, 5]
            surv = later > 0
            near = dist.min(1)[a, b]
            change = near - nav[:, 1].min(1)[a, b]
            drift = near - nav[:, 0].min(1)[a, b]
            before = np.c_[
                np.ones(len(a)), b < 5, hp / 100, now[a, b, 6] / 100, old[a, b, 15], np.exp(-near / 850), b == opener[a]
            ]
            motion = np.c_[
                np.linalg.norm(step[a, b], axis=1) / 60, np.clip(drift / 60, -1, 1), drift >= 20, drift <= -20
            ]
            own = np.c_[cue[a, b], (old[a, b, 5] - hp) / 100, now[a, b, 9], now[a, b, 14]]
            x = np.c_[before, motion, own, threat]
            labels = np.c_[surv & (hp > later), surv & (change >= 20), surv & (change <= -20)]

            if study is not None:
                evaluate(split, meta, g, use, w, fold, x, labels[:, 0], context, extra, target, prob, y, winner)
                return

            def model(features):
                pred = []
                for y0 in labels.T:
                    co = np.vstack(
                        [
                            fit(features, y0, np.arange(len(a)), w[k : k + 6, a], True, pen=32)
                            for k in range(0, len(w), 6)
                        ]
                    )
                    pred.append(expit((features * co[fold[a]]).sum(1)))
                return np.array(pred).T

            full = model(x)

            def matrix(z):
                out = np.zeros((n, 10, 3))
                out[a, b] = z
                return out

            pred = matrix(full)
            swap = pred[a, peer[a, b]]
            variants = {"full": full, "static": model(before), "own": model(np.c_[before, motion, own]), "swap": swap}
            for key, features in [("shooter", wrong_shooter), ("target", wrong_target), ("silent", threat[:, :5])]:
                variants[key] = model(np.c_[before, motion, own, features])
            losses = {}
            for name, val in variants.items():
                losses[name] = matrix((val - labels) ** 2).sum(1) / live.sum(1)[:, None]
                for k, kind in enumerate(["hurt", "approach", "retreat"]):
                    test = use[a]
                    flag = test & (val[:, k] >= 0.5)
                    summary.append(
                        dict(
                            split=split,
                            model=name,
                            event=kind,
                            reads=test.sum(),
                            events=labels[test, k].sum(),
                            calls=flag.sum(),
                            expected=val[flag, k].sum(),
                            hits=labels[flag, k].sum(),
                        )
                    )
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "players",
                split,
                losses,
                [("full", k) for k in ["static", "own", "swap", "shooter", "target", "silent"]] + [("own", "static")],
                ["hurt", "approach", "retreat"],
            )

            # Plug expected side totals into the conditional winner logits.
            def side(z):
                return z.reshape(n, 2, 5, 3).sum(2).reshape(n, 6)

            truth = side(matrix(labels))
            values = {"site": ((winner - y) ** 2)[:, None]}
            for name, cols in [("hurt", [0, 3]), ("move", [1, 2, 4, 5]), ("both", list(range(6)))]:
                design = np.c_[context, extra[ix, target], truth[:, cols]]
                co = fit(design, y * 0.998 + 0.001, ix, w, True, pen=30)[fold]
                cut = context.shape[1]
                raw = (context * co[:, :cut]).sum(1)[:, None] + np.einsum(
                    "nmk,nk->nm", extra, co[:, cut : cut + extra.shape[2]]
                )
                for source in ["full", "static", "own"]:
                    z = side(matrix(variants[source]))[:, cols]
                    point = (prob * expit(raw + (co[:, -len(cols) :] * z).sum(1)[:, None])).sum(1)
                    values[name + "_" + source] = ((point - y) ** 2)[:, None]
            tests = [
                (k + "_full", ref) for k in ["hurt", "move", "both"] for ref in ["site", k + "_own", k + "_static"]
            ]
            compare(rows, meta, g, use, 16, "all", split, values, tests, ["win"])
            print(split, "survivors", use.sum(), flush=True)

        return score

    run(chain=chain)
    if study is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldsurvivor16.csv", index=False, float_format="%.10f")
    pd.DataFrame(summary).to_csv(OUT / "worldsurvivor16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
