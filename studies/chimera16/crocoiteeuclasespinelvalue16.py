"""Does delayed exposure add winner information beyond two-second forecasts?
Match outer and nested series splits to the Quartz step benchmark."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import losses, score
from crocoiteeuclasequartzinner16 import NEST as PRIOR
from crocoiteeuclasequartzprice16 import FILE as PRICE
from crocoiteeuclasequartzprice16 import INNER, designs, m
from crocoiteeuclasespinelcal16 import NEST, NET, OUT, SPLITS, load


def columns(board, angles, killer):
    total = angles.reshape(-1, 2, 25).sum(2)
    peak = angles.reshape(-1, 2, 25).max(2)
    margin = total[:, 1] - total[:, 0]
    maxdiff = peak[:, 1] - peak[:, 0]
    focus = np.take_along_axis(angles.sum(2), killer[:, None], 1)[:, 0] * np.where(killer < 5, -1, 1)
    base = designs(board)["multi"]
    return dict(
        direct=base[:, :0],
        exposure=margin[:, None],
        base=base,
        add=np.c_[base, margin],
        strong=np.c_[base, 4 * margin],
        peak=np.c_[base, 4 * maxdiff],
        killer=np.c_[base, 4 * focus],
        both=np.c_[base, 4 * margin, 4 * focus],
        volume=np.c_[base, 4 * total.sum(1)],
    )


def main():
    b, z, d, plan = load()
    rows = []
    y = b["win"]
    with np.load(NEST) as a, np.load(NET) as f, np.load(INNER) as c, np.load(PRICE) as ref, np.load(PRIOR) as old:
        np.testing.assert_array_equal(a["group"], old["group"])
        for split in SPLITS:
            key = split + "_"
            train = c[split]
            nested = a[split]
            test = columns(c[key + "outer"], f[key + "delayed_aux"], b["killer"])
            pred = {k: np.full(len(y), np.nan) for k in test}
            pos = 0
            for j, (tr, te) in enumerate(zip(b[key + "tr"], b[key + "te"], strict=True)):
                fit = columns(train[j, tr].astype(float), nested[pos : pos + tr.sum()], b["killer"][tr])
                pos += tr.sum()
                xx, st = m.transform(b["state"], tr)
                hold = st(b["state"][te])
                for name, v in fit.items():
                    coef = m.logistic(np.c_[xx, 4 * v], y[tr], penalty=120)
                    pred[name][te] = m.expit(np.c_[hold, 4 * test[name][te]] @ coef)
            assert pos == len(nested)
            np.testing.assert_allclose(pred["base"], ref[key + "multi"], atol=1e-8)
            np.testing.assert_allclose(pred["direct"], ref[key + "direct"], atol=1e-8)
            pred["integrated"] = ref[key + "integrated"]
            # Transfer only the incremental shift, in log odds.
            for name in ("add", "strong", "peak", "both"):
                from scipy.special import logit

                pred["shift" + name] = m.expit(logit(pred["integrated"]) + logit(pred[name]) - logit(pred["base"]))
            val = {k: losses(y, p) for k, p in pred.items()}
            for mode in ("base", "direct", "integrated"):
                score(rows, d, {"all": plan["all"]}, split, "winner", val, ["win", "log"], mode)
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespinelvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
