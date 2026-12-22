"""Perovskite. Score each refit immediately and keep small summaries.

Store per-decision errors for series comparisons in memory. Only
the strict lead model is written for replay. A digest covers every
forecast array including control fits. Development only.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from lazulitescore16 import OUT, SPLIT, record, setup
from perovskitebank16 import read


def cohorts(b, use):
    age = read(b)["age"].min(1)
    # The initiating gun kill was 32 ticks ago. These are prefix filters.
    return dict(all=use["all"], first=use["first"], lull=age >= 16, clear=age >= 32)


def path(study):
    return OUT / f"perovskite{study}-review-local.npz"


class Results:
    def __init__(self, study, main, score):
        self.study = study
        self.main = main
        self.score = score
        self.bank = {s: {} for s in SPLIT}
        self.digest = sha256()

    def __call__(self, b, s, k, q):
        self.digest.update(f"{s}/{k}".encode())
        self.digest.update(np.ascontiguousarray(q).tobytes())
        if s == "strict" and k == self.main:
            self.review = np.rint(q * 65535).astype("u2")
            self.u = b["u"]
        self.bank[s][k] = self.score(b, q.astype(float), k)
        if k == self.main:
            self.bank[s]["head"] = self.score(b, q.astype(float), "direct")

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
        df.to_csv(OUT / f"perovskite{self.study}.csv", index=False, float_format="%.10f")
        np.savez_compressed(path(self.study), u=u, pred=self.review, digest=self.digest.hexdigest())
        print(self.digest.hexdigest())
        print(df.query("scope=='lull' and split=='strict' and ref=='direct'").to_string(index=False))


def forecasts(b, study):
    with np.load(path(study)) as f:
        np.testing.assert_array_equal(b["u"], f["u"])
        return f["pred"].astype(float) / 65535
