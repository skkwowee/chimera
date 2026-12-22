"""Zunyite. Score each refit immediately and keep small summaries.

Store per-decision errors for series comparisons in memory. Only
the strict lead model is written for replay. A digest covers every
forecast array including control fits. Development only.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from lazulitescore16 import OUT, SPLIT, brier, record, setup
from perovskitefit16 import cohorts
from zunyitebank16 import TASK, read


def path(study):
    return OUT / f"zunyite{study}-review-local.npz"


class Results:
    def __init__(self, study, main, score):
        self.study = study
        self.main = main
        self.score = score
        self.bank = {s: {} for s in SPLIT}
        self.digest = sha256()
        self.anchor = {}

    def __call__(self, b, s, k, q):
        self.digest.update(f"{s}/{k}".encode())
        self.digest.update(np.ascontiguousarray(q).tobytes())
        if s == "strict" and k == self.main:
            self.review = np.rint(q * 65535).astype("u2")
            self.u = b["u"]
        self.bank[s][k] = self.score(b, q.astype(float), k)
        if k == self.main:
            self.bank[s]["head"] = self.score(b, q.astype(float), "direct")

            self.anchor[s] = q[..., : len(TASK)].astype(float)
        if k == "direct" and q.ndim == 4:
            # Friendly study gives six-way forecasts separately on each team.
            a = self.anchor[s][..., :5]
            d = q[..., 5:].astype(float)
            v = d * (a.sum(2, keepdims=True) / d.sum(2, keepdims=True).clip(1.0e-30))
            np.testing.assert_allclose(v.sum(2), a.sum(2), atol=1.0e-6)
            self.bank[s]["direct_side"] = self.score(b, v, "matched")
        elif k == "direct":
            a = self.anchor[s]
            y = read(b)["y"]
            for bins, label in [(1, "direct_rate"), (2, "direct_side")]:
                result = {}
                for j, name in enumerate(TASK):
                    t = a[..., j].reshape(len(a), bins, -1)
                    d = q[..., j + len(TASK)].astype(float).reshape(t.shape)
                    v = d * (t.sum(2, keepdims=True) / d.sum(2, keepdims=True).clip(1.0e-30))
                    np.testing.assert_allclose(v.sum(2), t.sum(2), atol=1.0e-6)
                    result[name] = brier(v.reshape(len(a), 10) - y[..., j])
                self.bank[s][label] = result

    def finish(self, extra=None):
        z, b, u, frame, use = setup()
        np.testing.assert_array_equal(u, self.u)
        rows = []
        masks = cohorts(b, use)
        for s, vals in self.bank.items():
            if extra is not None:
                vals.update(extra(z, b, s))
            primary = vals.pop(self.main)
            record(rows, s, frame, masks, primary, vals)
        df = pd.DataFrame(rows)
        assert np.isfinite(df[["score", "base", "gain"]]).all().all()
        df.to_csv(OUT / f"zunyite{self.study}.csv", index=False, float_format="%.10f")
        np.savez_compressed(path(self.study), u=u, pred=self.review, digest=self.digest.hexdigest())
        print(self.digest.hexdigest())
        print(df.query("scope=='lull' and split=='strict' and ref=='direct'").to_string(index=False))


def forecasts(b, study):
    with np.load(path(study)) as f:
        np.testing.assert_array_equal(b["u"], f["u"])
        return f["pred"].astype(float) / 65535
