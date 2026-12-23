"""Winner at confirmed buffered contact. Compare direct logistic models
against mixtures of predicted support and gun-death order."""

import numpy as np
import pandas as pd
from crocoiteeuclaseioliterace16 import CUE, FILE, OUT, SPLITS
from crocoiteeuclaseioliteupdate16 import FILE as UPDATE
from crocoiteeuclaseioliteupdate16 import FRESH
from crocoiteeuclaselapisisolate16 import m
from crocoiteeuclaseopalscore16 import load, losses, score
from crocoitefeedscore16 import units


def main():
    b, z, d, _ = load()
    with np.load(CUE) as a:
        c = dict(a)
    with np.load(FRESH) as a:
        live = a["live"]
        x = a["x_lane"]
        stamp = a["stamp"]
    ids, r = np.unique(c["rid"], return_inverse=True)
    u = c["unique"]
    plan = units(dict(r=ids), r, dict(unique=u, fresh=u & ~c["prior"]))
    row = c["row"]
    y = b["win"][row]
    sign = np.where(c["focal"] < 5, -1.0, 1.0)
    sample = z["x"][b["s"][row], np.searchsorted(z["off"], stamp)]
    size = (sample[:, :, 5] > 0).reshape(-1, 2, 5).sum(-1)
    hp = sample[:, :, 5].reshape(-1, 2, 5).sum(-1)
    n = np.arange(len(row))
    obs = np.c_[
        sign,
        sign * c["lag"],
        sign * c["prior"],
        sign * live.sum(1),
        sign * sample[n, c["focal"], 5],
        sign * sample[n, c["rival"], 5],
        size,
        hp,
    ]
    base = np.c_[b["state"][row], obs]
    context = np.c_[base, sign[:, None] * x.max(1)]
    # Tied responses receive the generic help term only.
    label = np.c_[c["help"], c["before"].astype(float) - c["after"]] * sign[:, None]
    rows = []
    with np.load(FILE) as f, np.load(UPDATE) as a:
        for split in SPLITS:
            key = split + "_"
            predictions = {
                k: src[key + mode].astype(float).sum(1)
                for k, src, mode in (
                    ("frozen", f, "lane"),
                    ("live", a, "lane"),
                    ("wrong", a, "wrong"),
                    ("ready", a, "ready"),
                )
            }
            val = {}
            for name, state in dict(base=base, context=context).items():
                raw = np.zeros(len(y))
                logits = np.zeros((len(y), 3))
                for tr, te in zip(b[key + "tr"][:, row], b[key + "te"][:, row], strict=True):
                    tr = tr & u
                    if not te.any():
                        continue
                    xx, st = m.transform(state, tr)
                    xt = st(state[te])
                    raw[te] = m.expit(xt @ m.logistic(xx, y[tr], penalty=120))
                    coef = m.logistic(np.c_[xx, 4 * label[tr]], y[tr], penalty=120)
                    logits[te] = (xt @ coef[:-2])[:, None] + 4 * sign[te, None] * np.array(
                        [0, coef[-2] + coef[-1], coef[-2] - coef[-1]]
                    )
                val[name] = losses(y, raw)
                for mode, p in predictions.items():
                    prob = (np.c_[1 - p.sum(1), p] * m.expit(logits)).sum(1)
                    val[name + mode] = losses(y, prob)
            for ref in ("base", "context"):
                score(rows, d, plan, split, "win", val, ["brier", "log"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseioliteround.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
