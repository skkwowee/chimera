"""Compare direct and integrated wins after adding item transitions.

Use all preplant snapshots for the development transfer, then apply
the same half logit update on nonterminal core preplants only. The
joint labels enter conditional fits only on training rows.
"""

import numpy as np
import pandas as pd
from commitjoint16 import branch, data, fitlog, labels, summarize
from commitvalue16 import conditional, states
from fuserisk16 import sets
from history16 import OUT, development, load_forecasts
from leanclock16 import report, weights
from pressmatch16 import compare
from scipy.special import expit, logit
from stagegroup16 import designs


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    r, _, base, event, _, _ = states(d, h)
    g, t = data()
    np.testing.assert_array_equal(r, t["r"])
    z = designs(g)
    possible = summarize(g)[1]
    target = labels(t)
    y = d.win.to_numpy()[r]
    x = {k: np.c_[base, v] for k, v in z.items()}
    x["base"] = base
    rows = []
    for split in ("maps", "teams", "extra"):
        use = (r >= n) == (split == "extra")
        pred = {k: np.zeros(len(y)) for k in [*x, "wave"]}
        seen = np.zeros(len(y), bool)
        for a, b in sets(d, n, r, split):
            assert not seen[b].any()
            seen[b] = True
            for k, v in x.items():
                pred[k][b] = fitlog(v[a], y[a]).predict_proba(v[b])[:, 1]
            p = branch(x["now"], target, a, b, possible)[0]
            win = conditional(x["now"], y, a, b, event, 3 * np.eye(4))
            pred["wave"][b] = (p * win).sum(1)
        np.testing.assert_array_equal(seen, use)
        frame = d.iloc[r[use]]
        w = weights(frame)
        for k, c in [("now", "base"), ("now", "lag"), ("now", "peer"), ("wave", "now"), ("wave", "base")]:
            rows.append(
                dict(task="pre", split=split, model=k, ref=c, **compare(frame, y[use], pred[c][use], pred[k][use], w))
            )
        if split != "extra":
            with np.load(OUT / f"leanforce-{split}-local.npz") as f:
                p = f["base"].copy()
                m = (p > 0) & (p < 1)
                p[m] = expit(0.5 * (logit(f["count"][m]) + logit(f["skilled"][m])))
            test = dict(blend=p)
            valid = use.copy()
            valid[use] = m[r[use]]
            for k in ("now", "peer", "lag", "wave"):
                q = p.copy()
                shift = logit(pred[k][valid]) - logit(pred["base"][valid])
                q[r[valid]] = expit(logit(p[r[valid]]) + 0.5 * shift)
                test[k] = q
            for v in report(dev, split, test, [(k, "blend") for k in test if k != "blend"]):
                rows.append(dict(task="all", **v))
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "stagevalue.csv", index=False)


if __name__ == "__main__":
    main()
