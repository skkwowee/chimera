"""Check teammate matching, including a recent displacement baseline."""

import sys

import numpy as np
import pandas as pd
import torch
from checkonset15 import main as players
from checktiming15 import main as team
from clipmatch15 import MODES, Matcher, check, features, margins
from jointgain15 import main as joint
from swing15 import DEST, load_forecasts
from transitions15 import targets


def persistence():
    from features14 import development

    d, _, _ = load_forecasts()
    f, h, r, _ = development()
    _, idx = targets(f, h, r)
    x, s, ok = features(h, idx)
    rows = np.flatnonzero(ok[: len(d)])
    assert len(rows) == 4732
    past = torch.tensor(s[rows], dtype=torch.float64)
    records = []
    for key, offset in [("full", 0), ("delayed", 4)]:
        mean = torch.tensor(x[rows, :, :, offset:, 0], dtype=torch.float64).mean(-1) * 250
        # The squared distance assignment margin has the sign of this product.
        a, b = torch.triu_indices(5, 5, 1)
        diff = (past[..., a] - past[..., b]) * (mean[..., a] - mean[..., b])
        close = (past.float()[..., a] - past.float()[..., b]).abs() <= 50
        for group, mask in [("all", torch.ones_like(close)), ("similar", close)]:
            value = diff[mask]
            records.append((key, group, len(value), float(((value > 0).double() + 0.5 * (value == 0)).mean())))
    result = pd.DataFrame(records, columns=["span", "group", "pairs", "accuracy"])
    print(result)
    result.to_csv(DEST / "clipmatch_persistence.csv", index=False)
    return result


def verify():
    check()
    model = Matcher("delayed")
    model.past = torch.randn(4, 2, 5, 24)
    x = torch.rand(4, 2, 5, 10, 4)
    a = model.scores(x)
    x[:, :, :, :4] = 99
    torch.testing.assert_close(a, model.scores(x))
    vals, _ = margins(a, torch.ones(4, 2, 5))
    torch.testing.assert_close(vals[..., 0], a[..., 0, 0] + a[..., 1, 1] - a[..., 0, 1] - a[..., 1, 0])


if __name__ == "__main__":
    verify()
    baseline = persistence()
    if "--test" not in sys.argv:
        raw = pd.read_csv(DEST / "clipmatch_audit.csv")
        assert len(raw) == 24 and set(raw.recipe) == set(MODES)
        counts = baseline.query("span=='full'").set_index("group").pairs
        np.testing.assert_array_equal(raw.pairs, counts.loc[raw.group])
        print(raw.groupby(["recipe", "group"]).accuracy.mean())
        team("clipmatch")
        players("clipmatch", MODES)
        joint("clipmatch")
