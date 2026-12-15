"""Compare direction from six matched movement ablations with the existing direction forecast."""

import numpy as np
import pandas as pd
from candidate15 import construct
from checkactor15 import metrics
from checkstagedtime15 import load
from swing15 import DEST, load_forecasts
from transitions15 import targets


def main():
    from features14 import development

    d, y, m = load_forecasts()
    f, h, r, labels = development()
    np.testing.assert_array_equal(labels[: len(d)], y)
    t = targets(f, h, r)[0][: len(d), :, 1]
    linked = (t > 0).any(1)
    ten = linked & (h[: len(y), -1, :, 5] > 0).all(1)
    assert ten.sum() == 4732 and linked.sum() == 11618
    data = {k: load("fineplayer", k)[0] for k in ("partial", "shuffle", "marginalstatus", "noaux")}
    assert all(q.shape[0] == 6 for q in data.values())
    np.testing.assert_allclose(data["partial"], np.load(DEST / "refitfine-partial.npy"), atol=1e-6, rtol=0)
    fixed = construct(m["candidate"])["both"][:, :3]
    fixed = fixed / fixed.sum(1, keepdims=True)
    rows = []
    for block, s in [("first", slice(3)), ("second", slice(3, 6)), ("six", slice(6))]:
        observed = data["partial"][s].mean(0)
        for group, mask in [("ten", ten), ("reduced", linked & ~ten), ("linked", linked)]:
            refs = {k: q[s].mean(0) for k, q in data.items() if k != "partial"}
            refs["fixed"] = fixed
            for key, q in refs.items():
                records = metrics(d, y, observed, q, "partial", key, mask)
                for row in records:
                    if key != "fixed" or row["task"] == "direction":
                        rows.append(dict(row, block=block, group=group))
    table = pd.DataFrame(rows)
    print(table.query("task=='direction' and block=='six'").round(6).to_string(index=False))
    table.to_csv(DEST / "whogains.csv", index=False)


if __name__ == "__main__":
    main()
