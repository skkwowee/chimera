"""Development-only post-kill winner calls by survivor margin."""

import numpy as np
import pandas as pd
from worldbroad16 import OUT, compare, core
from worldpoolcal16 import main as run


def main():
    t = core()
    rows = []
    calls = []

    def margins(split, meta, g, eligible, delta, y, probabilities, net):
        tick = t["tick"] + delta
        lead = (t["remaining"] - delta) / 64
        idx = np.flatnonzero(eligible)
        assert (lead[idx] >= 0).all()
        seq = idx[np.argsort(tick[idx], kind="stable")]

        def first(a):
            _, j = np.unique(g[a], return_index=True)
            return a[j]

        models = {k: probabilities[k + "Shrink"] for k in ["plusHPPath", "plusHPDirect", "site", "count", "health"]}
        tests = [("plusHPPath", k) for k in models if k != "plusHPPath"]
        loss = {k: np.c_[(p - y) ** 2, ((p >= 0.5) != y).astype(float)] for k, p in models.items()}
        for scope, mask in [
            ("all", eligible),
            ("even", eligible & (net == 0)),
            ("one", eligible & (abs(net) == 1)),
            ("wide", eligible & (abs(net) >= 2)),
            ("close", eligible & (abs(net) <= 1)),
        ]:
            compare(rows, meta, g, mask, 16, scope, split, loss, tests, ["brier", "error"])
            for cutoff in [0.7, 0.8, 0.9, 0.95]:
                for name, p in models.items():
                    conf = np.maximum(p, 1 - p)
                    candidates = seq[conf[seq] >= cutoff]
                    # Attribute a round to the margin at the first call globally.
                    chosen = first(candidates)
                    a = chosen[mask[chosen]]
                    hit = (p[a] >= 0.5) == y[a]
                    down = ((p[a] >= 0.5) & (net[a] < 0)) | ((p[a] < 0.5) & (net[a] > 0))
                    calls.append(
                        dict(
                            split=split,
                            scope=scope,
                            cutoff=cutoff,
                            model=name,
                            eligible_rounds=len(np.unique(g[mask])),
                            calls=len(a),
                            hits=hit.sum(),
                            errors=(~hit).sum(),
                            expected=conf[a].sum(),
                            median_s=np.median(lead[a]) if len(a) else np.nan,
                            correct_10s=(hit & (lead[a] >= 10)).sum(),
                            down=down.sum(),
                            down_hits=(down & hit).sum(),
                            health_hits=((models["health"][a] >= 0.5) == y[a]).sum(),
                            direct_hits=((models["plusHPDirect"][a] >= 0.5) == y[a]).sum(),
                        )
                    )

    run(groups=3, margins=margins)
    for data, tag in [(rows, "strata"), (calls, "alerts")]:
        pd.DataFrame(data).to_csv(OUT / f"worldpoolmargin16_{tag}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
