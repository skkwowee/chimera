"""A return followed by loss of the responder within the SAME two-second window.
Check chronological order and score first spectator alerts per round."""

import numpy as np
import pandas as pd
from crocoiteeuclasegarnetmass16 import CHAIN, OUT, SPLITS, branch, load
from crocoitefeedscore16 import first


def target(b):
    p = b["killer"]
    v = (1 - p[:, None] // 5) * 5 + np.arange(5)
    row = np.arange(len(p))
    reply = b["y"][row, p]
    died = b["y"].any(2)
    lost = died[row[:, None], v] & reply
    lag = b["lag"][row, p]
    delay = b["lag"][row[:, None], v]
    assert not ((delay < lag[:, None]) & lost).any()
    print("return, lost, equal", reply.sum(), lost.sum(), ((delay == lag[:, None]) & lost).sum())
    return v, reply, lost, lag, delay


def probabilities(raw, v):
    prob, cond, marginal, _ = branch(raw)
    row = np.arange(len(v))[:, None]
    direct = prob[:, 1:]
    death = cond[row, np.arange(1, 6), v]
    return direct, death, marginal[row, v]


def main():
    rows = []
    b, z, _, _ = load()
    s = b["s"]
    v, reply, lost, lag, delay = target(b)
    rnd = z["r"][s]
    n = len(np.unique(rnd))
    with np.load(CHAIN) as f:
        for split in SPLITS:
            for mode in ("deep", "chain", "named"):
                direct, death, _ = probabilities(f[split + "_" + mode], v)
                for label, prob, y in [("held", direct * (1 - death), reply & ~lost), ("lost", direct * death, lost)]:
                    risk = prob.sum(1)
                    top = prob.argmax(1)
                    for cut in (0.2, 0.35, 0.5) if label == "held" else (0.02, 0.05, 0.10):
                        ids = first(rnd, z["t"][s], risk >= cut, risk)
                        if not len(ids):
                            continue
                        hits = ids[y[ids].any(1)]
                        good = y[ids, top[ids]]
                        no = ~reply[ids].any(1)
                        rows.append(
                            dict(
                                split=split,
                                mode=mode,
                                label=label,
                                cut=cut,
                                n=n,
                                alerts=len(ids),
                                coverage=len(ids) / n,
                                forecast=risk[ids].mean(),
                                observed=len(hits) / len(ids),
                                hits=len(hits),
                                named=good.sum(),
                                false_alerts=len(ids) - len(hits),
                                no_reply=no.sum(),
                                wrong_outcome=len(ids) - len(hits) - no.sum(),
                                median_lead=np.median(lag[hits]) / 64 if len(hits) else np.nan,
                                lead_half=(lag[hits] > 32).sum(),
                            )
                        )
                        if split == "strict" and mode == "chain" and cut in (0.5, 0.05):
                            for j in np.r_[hits[:2], ids[~y[ids].any(1)][:2]]:
                                print(label, round(risk[j], 4), lag[j], delay[j, reply[j]], y[j, top[j]])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasegarnetwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
