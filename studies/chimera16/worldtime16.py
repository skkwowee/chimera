"""Forecast the time and participants of the reply from the opening tick. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worldcontact16 import OUT, compare, forecast, inputs, price
from worldreply16 import fit


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    n = len(g)
    assert (lag > 0).all()
    labels = np.stack([y & (lag[i] >= a) & (lag[i] < b) for a, b in [(1, 32), (32, 64), (64, 129)]])
    np.testing.assert_array_equal(labels.sum(0), y)

    def group(p):
        return (role * p[:, None]).reshape(n, 40, 4).sum(1)

    def timed(p):
        return np.column_stack([group(z) for z in p])

    def hazard(x, tr, test):
        out = []
        survive = np.ones(n)
        for lo, truth in zip([1, 32, 64], labels, strict=True):
            cond = forecast(x, truth, i, tr & (lag >= lo), test)
            out.append(survive[i] * cond)
            survive *= 1 - cond.reshape(n, 40).sum(1)
        assert (survive >= 0).all()
        np.testing.assert_allclose(np.sum(out, axis=0).reshape(n, 40).sum(1) + survive, 1)
        return np.array(out)

    def allocate(x, tr, fold, anyp):
        share = anyp.copy()
        pieces = []
        for t, lo in enumerate([1, 32]):
            selected = y & (lag[i] >= lo)
            ix = i[selected]
            assert len(np.unique(ix)) == len(ix)
            co = fit(
                x[selected],
                labels[t, selected].astype(float),
                np.arange(len(ix)),
                tr[:, ix].astype(float),
                True,
                pen=20,
            )
            prob = expit(np.einsum("ij,ij->i", co[fold[i]], x))
            pieces.append(prob * share)
            share = share * (1 - prob)
        out = np.stack([*pieces, share])
        np.testing.assert_allclose(out.sum(0), anyp)
        return out

    rows = []
    alerts = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        x = models["cue"]
        anypair = forecast(x, y, i, tr, test)
        freq = np.stack([tr.astype(float) @ group(z) for z in labels])
        rate = (freq + 1) / (freq.sum(0) + 3)
        flat = anypair * rate[:, fold[i], role.argmax(1)]
        np.testing.assert_allclose(flat.sum(0), anypair)
        estimates = dict(flat=flat)
        for name in ["cue", "aim", "swap", "oldcue"]:
            estimates[name] = hazard(models[name], tr, test)
        estimates["allocate"] = allocate(x, tr, fold, anypair)
        estimates["rescale"] = estimates["cue"] * (anypair / estimates["cue"].sum(0).clip(min=1e-30))
        np.testing.assert_allclose(estimates["rescale"].sum(0), anypair)
        direct, base, change = price(ctx, win, tr, test, timed(labels))
        winners = dict(direct=((direct - win) ** 2)[:, None])
        for name, p in estimates.items():
            winners[name] = ((base + (change * timed(p)).sum(1) - win) ** 2)[:, None]
        _, b, c = price(ctx, win, tr, test, group(y))
        winners["untimed"] = ((b + (c * group(anypair)).sum(1) - win) ** 2)[:, None]
        tests = [
            ("cue", "flat"),
            ("cue", "aim"),
            ("cue", "oldcue"),
            ("aim", "swap"),
            ("allocate", "flat"),
            ("allocate", "cue"),
            ("rescale", "cue"),
        ]
        compare(
            rows, meta, g, use, 128, "timed", split, winners, tests + [("cue", "direct"), ("cue", "untimed")], ["win"]
        )
        for k, lead in enumerate([1, 32, 64]):
            truth = labels[k:].sum(0)
            probs = {key: p[k:].sum(0) for key, p in estimates.items()}
            if k:
                probs["direct"] = forecast(x, truth, i, tr, test)
            scores = {}
            trader = role[:, 2]
            target = truth[trader].reshape(n, 4)
            hit = target.sum(1)
            for name, p in probs.items():
                d = (p - truth).reshape(n, 40)
                q = p[trader].reshape(n, 4)
                scores[name] = np.c_[
                    (d * d).sum(1) + d.sum(1) ** 2, (group(p) - group(truth)) ** 2, ((q - target) ** 2).sum(1)
                ]
                if name not in ["flat", "cue", "direct", "allocate", "rescale", "aim"]:
                    continue
                total = q.sum(1)
                for count in [25, 50, 100]:
                    ids = np.flatnonzero(use)
                    sel = ids[np.argsort(-total[ids], kind="stable")[:count]]
                    alerts.append(
                        dict(
                            split=split,
                            lead=lead,
                            model=name,
                            shown=count,
                            expected=total[sel].sum(),
                            actual=hit[sel].sum(),
                            correct_name=target[sel, q[sel].argmax(1)].sum(),
                            trades=hit[use].sum(),
                            eligible=use.sum(),
                        )
                    )
            compare(
                rows,
                meta,
                g,
                use,
                lead,
                "minimum",
                split,
                scores,
                tests
                + ([("cue", "direct"), ("direct", "flat"), ("allocate", "direct"), ("rescale", "direct")] if k else []),
                ["race", "repeat", "teammate", "trade", "other", "trader"],
            )
        print(split, flush=True)
    for key, items in [("scores", rows), ("alerts", alerts)]:
        pd.DataFrame(items).to_csv(OUT / f"worldtime16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
