"""Raw and corrected exact-triple probabilities on the identical calls.
Estimate corrections only inside the training partition, per threshold."""

import numpy as np
import pandas as pd
from crocoiteclearanceinner16 import FILE as INNER
from crocoiteclearancenet16 import OPEN, RESPONSE, development, g, read, sample
from crocoitecontestscore16 import first
from crocoitetriobase16 import K, R, V
from crocoitetrioscore16 import EDGE, OUT, lift, score, units
from scipy.special import expit, logit


def main():
    a = read()
    z = sample()
    d = development()[0]
    s, h = a["s"], a["h"]
    rr = z["r"][s]
    rows = []
    with np.load(EDGE) as f, np.load(INNER) as inner, np.load(RESPONSE) as b, np.load(OPEN) as start:
        pair, slot, trade = [f[k] for k in ("pair", "slot", "trade")]
        np.testing.assert_array_equal(inner["s"], s)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            p = lift(start, b, split, "peek")
            top = p.reshape(len(s), -1).argmax(1)
            raw = p.reshape(len(s), -1).max(1)
            pred = top // 4
            ret = R[pred, top % 4]
            correct = trade & (top == pair * 4 + slot)
            visible = z["view"][s, np.searchsorted(z["hs"], h), ret, K[pred]]
            for c, cut in enumerate(inner["cuts"]):
                ix = first(a, z, raw, cut, h >= 0)
                prob = raw[ix].astype(float)
                shift = inner[split + "_shift"][c, ix]
                size = inner[split + "_size"][c, ix]
                calibrated = expit(logit(prob) + shift)
                y = correct[ix].astype(float)
                plan = units(
                    dict(r=rr[ix]),
                    np.arange(len(ix)),
                    dict(all=h[ix] >= 0, line=visible[ix], hidden=~visible[ix], onset=h[ix] == 0),
                )
                label = str(round(cut * 100))
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "rate" + label,
                    dict(raw=prob[:, None], adjusted=calibrated[:, None], actual=y[:, None]),
                    ["exact"],
                    "actual",
                )
                loss = {}
                for k, q in dict(raw=prob, adjusted=calibrated).items():
                    loss[k] = np.c_[(q - y) ** 2, -np.log(np.where(y > 0, q, 1 - q))]
                score(rows, d, plan, split, "score" + label, loss, ["brier", "log"], "adjusted")
                hit = ix[correct[ix]]
                rows.append(
                    dict(
                        panel="summary",
                        split=split,
                        scope="all",
                        cut=cut,
                        n=len(ix),
                        training=np.median(size),
                        smallest=size.min(),
                        hits=len(hit),
                        pre=np.median(a["first"][hit]),
                        lead=np.median(a["reply"][hit]),
                        long=(a["first"][hit] >= 16).sum(),
                        wrong=(trade[ix] & ~correct[ix]).sum(),
                        none=(~trade[ix]).sum(),
                    )
                )
                if split == "strict" and cut == 0.2:
                    for sel in (
                        np.flatnonzero(correct[ix] & (a["first"][ix] >= 16)),
                        np.flatnonzero(trade[ix] & ~correct[ix]),
                        np.flatnonzero(~trade[ix]),
                    ):
                        for l in sel[:2]:
                            j = ix[l]
                            print(
                                d.iloc[rr[j]][["demo", "round"]].tolist(),
                                z["t"][s[j]] + h[j],
                                K[pred[j]],
                                V[pred[j]],
                                ret[j],
                                prob[l],
                                calibrated[l],
                                a["first"][j],
                                a["killer"][j],
                                a["who"][j],
                                a["reply"][j],
                                a["back"][j],
                                a["path"][j],
                                visible[j],
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancecal.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
