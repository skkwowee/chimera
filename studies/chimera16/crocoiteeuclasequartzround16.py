"""Can the predicted responses improve winner probabilities beyond deaths?
Train on realized events, use only forecast means in outer test folds."""

import numpy as np
import pandas as pd
from crocoiteeuclaselapisisolate16 import FILE as PRICE
from crocoiteeuclaselapisisolate16 import m, terms
from crocoiteeuclasepearlbank16 import compile_process, graph, partition
from crocoiteeuclasepearlsoft16 import forecasts, losses
from crocoiteeuclasequartznet16 import FILE as NET
from crocoiteeuclasequartzpathscore16 import FILE, OUT, SPLITS, load, score, truth
from crocoiteeuclasequartzteam16 import FILE as TEAM


def signed(p):
    return p.reshape(len(p), 2, 25, 7).sum(2)[:, 1] - p.reshape(len(p), 2, 25, 7).sum(2)[:, 0]


def main():
    b, z, d, plan = load()
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(-1)
    grid = np.indices((6, 6)).reshape(2, -1).T
    win = b["win"]
    t = b["state"][:, 0]
    label = terms(size, lost, t, "count")
    query = terms(size[:, None], np.minimum(grid[None], size[:, None]), t[:, None], "count")
    target = signed(truth().astype(float))
    call = compile_process()
    parts = graph(b)[-3:]
    roster = np.ascontiguousarray(b["alive"] @ (1 << np.arange(10)), dtype=np.int32)
    rows = []
    with np.load(FILE) as f, np.load(NET) as a, np.load(PRICE) as prior, np.load(TEAM) as c:
        for split in SPLITS:
            key = split + "_"
            x, p = partition(a, key + "direct", call, roster, parts)
            mix = next(v for method, (v, q) in forecasts(x, p) if method == "mix")[:, :36]
            predictions = {
                k: signed(src[key + k].astype(float)) for k, src in dict(factor=f, direct=f, react=c, pad=c).items()
            }
            bank = {}
            for name, cols in dict(
                count=[], contact=[0], survive=[0, 1], answer=[0, 1, 2, 3], kill=[4, 5, 6], all=list(range(7))
            ).items():
                logits = np.zeros_like(mix)
                extra = np.zeros_like(target)
                for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                    xx, st = m.transform(b["state"], tr)
                    coef = m.logistic(np.c_[xx, 4 * label[tr], 4 * target[tr][:, cols]], win[tr], penalty=120)
                    h = xx.shape[1]
                    q = h + label.shape[1]
                    logits[te] = (st(b["state"][te]) @ coef[:h])[:, None] + query[te] @ (4 * coef[h:q])
                    if cols:
                        extra[np.ix_(te, cols)] = 4 * coef[q:]
                if not cols:
                    np.testing.assert_allclose(m.expit(logits), prior[key + "count_price"], atol=1e-9)
                for mode, pred in predictions.items():
                    if not cols and mode != "factor":
                        continue
                    shift = (pred * extra).sum(1)
                    price = (mix * m.expit(logits + shift[:, None])).sum(1)
                    bank[name + "_" + mode] = losses(win, price)
            score(rows, d, {"all": plan["all"]}, split, "round", bank, ["brier", "log"], "count_factor")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequartzround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
