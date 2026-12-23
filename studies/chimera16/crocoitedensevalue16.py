"""Compare models refitted on the *same* opening rows. All have elapsed
time. Conditional pricing observes damage and casualty states in training only."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoitecontestscore16 import OUT, score, units
from crocoitecontestvalue16 import integrate, m
from crocoitedenseboard16 import FILE, development, g, sample
from crocoitedenseupdate16 import NAMES


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(FILE) as f:
        s, w, p, v, h, y, joint, margin, pressure, prior, fresh, old, allies, projection, give, take = [
            f[k]
            for k in (
                "s",
                "w",
                "p",
                "v",
                "h",
                "y",
                "joint",
                "margin",
                "pressure",
                "prior",
                "fresh",
                "old",
                "allies",
                "projection",
                "give",
                "take",
            )
        ]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        named = dict(all=s >= 0, original=w == v, relief=(w != v) & (fresh[:, 3] > 0), early=h <= 64, late=h > 64)
        plan = units(dict(r=ids), r, named)
        side = (w >= 5).astype(int)
        win = d.win.to_numpy()[z["r"][s]].astype(float)
        np.testing.assert_array_equal(y[:, 10], win == 1 - side)
        inputs = dict(
            linear=fresh,
            prior=old,
            context=np.c_[fresh, allies],
            motion=np.c_[fresh, projection],
            complete=np.c_[fresh, allies, projection],
        )
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            cv = tr[:, s], te[:, s]
            bank = {
                key.removeprefix(split + "_"): f[key].astype(float) for key in f.files if key.startswith(split + "_")
            }
            score(
                rows,
                d,
                plan,
                split,
                "events",
                {k: (a[:, : len(NAMES)] - y) ** 2 for k, a in bank.items()},
                NAMES,
                "full",
            )
            probs = {k: a[:, 0] for k, a in bank.items()}
            for mode, mat in inputs.items():
                pred = np.zeros(len(y))
                for train, test in zip(*cv, strict=True):
                    xx, st = m.transform(mat, train)
                    pred[test] = m.expit(st(mat[test]) @ m.logistic(xx, y[train, 0], penalty=80))
                probs[mode] = pred
            score(
                rows,
                d,
                plan,
                split,
                "first",
                {k: ((a - y[:, 0]) ** 2)[:, None] for k, a in probs.items()},
                ["first"],
                "complete",
            )
            direct, board = integrate(pressure, win, cv, joint + 9 * side, 18)
            _, coarse = integrate(pressure, win, cv, margin + 3 * side, 6)
            stale, _ = integrate(np.c_[prior, h], win, cv, margin + 3 * side, 6)
            current = np.c_[pressure, fresh, allies, projection]
            rich, _ = integrate(current, win, cv, margin + 3 * side, 6)
            board = board.reshape(len(y), 2, 9)[np.arange(len(y)), side]
            coarse = coarse.reshape(len(y), 2, 3)[np.arange(len(y)), side]
            prices = dict(direct=direct, stale=stale, rich=rich)
            for mode in ("full", "bare", "none"):
                a = bank[mode][:, len(NAMES) :]
                a = a / a.sum(1, keepdims=True)
                prices[mode + "_joint"] = (board * a).sum(1)
                prices[mode + "_margin"] = (coarse * a.reshape(-1, 3, 3).sum(2)).sum(1)
            for ref in ("direct", "full_margin"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "win_" + ref,
                    {k: ((a - win) ** 2)[:, None] for k, a in prices.items()},
                    ["win"],
                    ref,
                )
            for mode in ("full", "complete", "prior", "linear"):
                pred = probs[mode]
                for scope in ("all", "relief"):
                    for cut in (0.4, 0.5, 0.6, 0.7):
                        j = first(z, s, h, w, pred, named[scope], cut)
                        if not len(j):
                            continue
                        hit = j[y[j, 0] > 0]
                        rows.append(
                            dict(
                                panel="alert",
                                scope=scope,
                                split=split,
                                design=mode,
                                cut=cut,
                                n=len(j),
                                possible=len(plan[scope][0]),
                                forecast=pred[j].mean(),
                                hits=len(hit),
                                lead=np.median(give[hit] - h[hit]) if len(hit) else np.nan,
                                beaten=(take[j] < give[j]).sum(),
                                dead=y[j, 6].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoitedensevalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
