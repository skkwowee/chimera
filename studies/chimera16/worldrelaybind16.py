"""Keep true range and access, then reassign helper alignment and fire recency."""

from pathlib import Path

import numpy as np
import pandas as pd
from worldrelaymatch16 import OUT, main


class Binding:
    names = ("actual", "aim", "fire", "both", "omit")

    def __init__(self):
        self.by_seed = {}
        self.rows = []
        self.prior = pd.read_csv(Path(__file__).parent / "development/worldrelaymatch16_scores.csv")

    def __call__(self, actual, helpers, line, focus, fire):
        self.multi = helpers.sum(1) > 1
        self.changed = []
        for seed in (16, 17, 18):
            rng = np.random.default_rng(seed)
            peer = np.broadcast_to(np.arange(10), helpers.shape).copy()
            for row in np.flatnonzero(self.multi):
                slots = rng.permutation(np.flatnonzero(helpers[row]))
                peer[row, slots] = np.roll(slots, 1)
                assert (peer[row, slots] != slots).all()

            def variant(a, f):
                result = actual.copy()
                result[:, -3] = (helpers * line * a).max(1)
                result[:, -2] = (helpers * line * a * f).max(1)
                return result

            np.testing.assert_allclose(variant(focus, fire), actual)
            a = np.take_along_axis(focus, peer, axis=1)
            f = np.take_along_axis(fire, peer, axis=1)
            omit = actual.copy()
            omit[:, -3:-1] = 0
            x = np.stack([actual, variant(a, fire), variant(focus, f), variant(a, f), omit])
            assert np.all(x[:4, ~self.multi] == actual[~self.multi])
            self.by_seed[seed] = x
            self.changed.append((np.abs(x - actual) > 1e-6).any(2).sum(1))
        print(self.multi.sum(), self.changed, flush=True)
        return self.by_seed[16]

    def score(self, split, pred, trade, fixed, y, code, wt, series, sample):
        for task, loss in [
            ("winner", (pred - y) ** 2),
            ("trade", (trade - (code == 1)) ** 2),
            ("fixed", (fixed - (code == 1)) ** 2),
        ]:
            prior = self.prior.query("split==@split and task==@task")
            if len(prior):
                np.testing.assert_allclose(np.average(loss[0], weights=wt), prior.brier.iloc[0], atol=1e-6, rtol=0)
            for scope, mask in [("all", np.ones(len(y), bool)), ("multiple", self.multi)]:
                w = wt * mask
                den = np.bincount(series, weights=w)[sample].sum(1)
                for k, ref in enumerate(self.names[1:], 1):
                    delta = np.bincount(series, weights=w * (loss[0] - loss[k]))
                    low, high = np.quantile(delta[sample].sum(1) / den, [0.025, 0.975])
                    self.rows.append(
                        dict(
                            split=split,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=mask.sum(),
                            brier=np.average(loss[0], weights=w),
                            reference=np.average(loss[k], weights=w),
                            delta=delta.sum() / w.sum(),
                            low=low,
                            high=high,
                        )
                    )
        print(split, self.rows[-4], flush=True)


if __name__ == "__main__":
    study = Binding()
    main(study)
    pd.DataFrame(study.rows).to_csv(OUT / "worldrelaybind16_scores.csv", index=False)
