"""Evaluate persistence and refit first discharge by a previously quiet helper."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaygun16 import OUT, main, predict, rotate


def run():
    calls, scores = [], []
    prior = pd.read_csv(Path(__file__).parent / "development/worldrelaygun16_calls.csv")

    def evaluate(split, d, c, x, m, y, g, lead, wt, masks, pred, groups, series, sample, den):
        fire = x[:, :, 0]
        r = np.arange(len(y))
        last = fire.argmax(1)
        recent = fire.max(1) > 0
        unique = recent & ((fire == fire.max(1, keepdims=True)).sum(1) == 1)
        age = np.rint(-16 * np.log(fire.clip(min=1e-9))).astype(int)
        gap = age[r, g.clip(max=9)] + lead
        quiet = (g < 10) & (fire[r, g.clip(max=9)] == 0)
        target = np.where((g < 10) & ~quiet, 10, g)
        assert (target < 10).sum() == quiet.sum()
        new = predict(c, x, m, y, target, wt, masks)
        np.testing.assert_allclose(pred[0, :, 0], new[0, :, 0], atol=1e-6)
        print(split, unique.sum(), recent.sum(), quiet.sum(), (gap <= 8).sum(), flush=True)
        for task, out, truth in [("all", pred, g), ("quiet", new, target)]:
            loss = (out[:, :, 0] - y) ** 2
            for k, name in enumerate(["direct", "aux", "integrated"]):
                delta = np.bincount(series, weights=wt * (loss[2] - loss[k]))
                low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                scores.append(
                    dict(
                        split=split,
                        task=task,
                        model=name,
                        brier=np.average(loss[k], weights=wt),
                        integrated_minus_model=delta.sum() / wt.sum(),
                        low=low,
                        high=high,
                    )
                )
            p = out[2, :, 1:11]
            peer = rotate(m)
            for mode, q in [("actual", p), ("swap", p[r[:, None], peer] * m)]:
                np.testing.assert_allclose(q.sum(1), p.sum(1), atol=1e-6)
                actor = q.argmax(1)
                prob = q.max(1)
                order = np.lexsort((-prob, d.stamp.to_numpy()))
                for cutoff in (0.1, 0.3):
                    sel = order[prob[order] >= cutoff]
                    sel = sel[np.unique(groups[sel], return_index=True)[1]]
                    hits = sel[actor[sel] == truth[sel]]
                    shared = sel[unique[sel]]
                    if task == "all" and cutoff == 0.3:
                        old = prior.query("split==@split and model=='integrated' and mode==@mode").iloc[0]
                        assert (len(sel), len(hits)) == (old.alerts, old.correct)
                        np.testing.assert_allclose(prob[sel].sum(), old.expected, atol=1e-5)
                    calls.append(
                        dict(
                            split=split,
                            task=task,
                            mode=mode,
                            cutoff=cutoff,
                            positive=(truth < 10).sum(),
                            rounds=len(np.unique(groups[truth < 10])),
                            alerts=len(sel),
                            correct=len(hits),
                            errors=len(sel) - len(hits),
                            expected=prob[sel].sum(),
                            timely=(lead[hits] >= 16).sum(),
                            median_seconds=np.median(lead[hits]) / 64 if len(hits) else np.nan,
                            within8=(gap[hits] <= 8).sum(),
                            within16=(gap[hits] <= 16).sum(),
                            quiet=quiet[hits].sum(),
                            quiet_timely=(quiet[hits] & (lead[hits] >= 16)).sum(),
                            shared=len(shared),
                            model_shared=(actor[shared] == truth[shared]).sum(),
                            last_shared=(last[shared] == truth[shared]).sum(),
                            no_history=(~recent[sel]).sum(),
                            tied_history=(recent[sel] & ~unique[sel]).sum(),
                        )
                    )

    main(evaluate)
    for k, rows in [("scores", scores), ("calls", calls)]:
        pd.DataFrame(rows).to_csv(OUT / f"worldrelayburst16_{k}.csv", index=False)


if __name__ == "__main__":
    run()
