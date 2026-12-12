"""Compare 09 against the 08 cross-fit predictions before model selection."""

import numpy as np
import pandas as pd
from report import events, load, names, score

d = pd.concat([load(0, i) for i in range(10)]).sort_index()
assert d.index.equals(pd.RangeIndex(30158))
old = pd.read_csv("outputs/chimera08/crossfit.csv")
assert (d.event == old.event).all()
np.testing.assert_allclose(d.shared_240, old.multi, atol=2e-6)
print("Replayed all 30,158 held-out scores, maximum difference", abs(d.shared_240 - old.multi).max())
for i, e in enumerate(events):
    test = load(0, i)
    assert set(test.event) == {e}
    assert not set(test.series) & set(d.loc[d.event != e, "series"])
print(score(d, names).mean().round(6))
ext = load(0, "external")
print(score(ext, names).T.round(6))
