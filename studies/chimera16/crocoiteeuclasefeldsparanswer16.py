"""Next gun death of landmark killer and identity of the responding teammate."""

import numpy as np
import pandas as pd
from crocoiteeuclasefeldspargraph16 import FILE, MODES
from crocoiteeuclaseflankscore16 import units
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseopalscore16 import OUT, SPLITS, load, score
from crocoitefeedscore16 import first


def data(b, z):
    s = b["s"]
    k = z["p"][s]
    n = np.arange(len(k))
    if "killer" in b:
        np.testing.assert_array_equal(k, b["killer"])
    assert b["alive"][n, k].all()
    i, g, t, _, _ = order(b)
    good = (t[:, 0] > 128) | (t[:, 0] < t[:, 1])
    reply = good & (t[:, 0] <= 128) & (i[:, 0] == k)
    y = b["y"][n, k] * reply[:, None]
    assert (y.sum(1) == reply).all()
    ids, r = np.unique(z["r"][s], return_inverse=True)
    cuts = units(dict(r=ids), r, dict(clear=good, returned=reply, multi=reply & (b["mask"][n, k].sum(1) > 1)))
    return n, k, y.astype(float), good, reply, t[:, 0], cuts, ids, r, z["t"][s]


def predict(a, key, n, k):
    rate = a[key + "_rate"].astype(float)
    total = rate.sum((1, 2))
    before = np.exp(total - total.cumsum(1))
    mass = -np.expm1(-total) * before
    event = (rate[n, k] * (mass / total.clip(1e-100))[:, None]).sum(2)
    seq = a[key + "_seq"].reshape(-1, 10, 5).astype(float)
    seq = seq[n, k] / (1 + seq.sum((1, 2))[:, None])
    return dict(rate=event, seq=seq, mix=(seq + event) / 2)


def costs(p, y):
    q = p.sum(1)
    who = p / q.clip(1e-100)[:, None]
    return np.c_[
        (q - y.sum(1)) ** 2,
        ((p - y) ** 2).sum(1),
        ((who - y) ** 2).sum(1),
        -(y * np.log(who.clip(1e-12))).sum(1),
        (p.argmax(1) == y.argmax(1)).astype(float),
    ]


def evaluate(file, modes, refs, suffix):
    b, z, d, _ = load()
    n, k, y, good, reply, lag, cuts, ids, r, t = data(b, z)
    print(good.sum(), reply.sum(), len(np.unique(r[reply])))
    rows = []
    calls = []
    with np.load(file) as a:
        for split in SPLITS:
            val = {}
            for mode in modes:
                for kind, p in predict(a, split + "_" + mode, n, k).items():
                    name = mode + kind
                    val[name] = costs(p, y)
                    if kind != "mix":
                        continue
                    prob = p.sum(1)
                    for cut in [0.2, 0.4, 0.6]:
                        ix = first(r, t, prob >= cut, prob)
                        ix = ix[good[ix]]
                        hit = ix[reply[ix]]
                        correct = hit[p[hit].argmax(1) == y[hit].argmax(1)]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                cut=cut,
                                rounds=len(ids),
                                calls=len(ix),
                                mean=prob[ix].mean(),
                                hits=len(hit),
                                correct=len(correct),
                                lead_ms=np.median(lag[hit]) * 1000 / 64,
                            )
                        )
                        if split == "strict" and mode == "cover" and cut == 0.4:
                            for j in [correct[0], ix[~reply[ix]][0]]:
                                print(ids[r[j]], t[j], k[j], prob[j], p[j].argmax(), lag[j], y[j], b["win"][j])
            for ref in refs:
                score(
                    rows,
                    d,
                    {"clear": cuts["clear"]},
                    split,
                    "answer",
                    {k: v[:, :2] for k, v in val.items()},
                    ["binary", "link"],
                    ref,
                )
                score(
                    rows,
                    d,
                    {"multi": cuts["multi"]},
                    split,
                    "identity",
                    {k: v[:, 2:] for k, v in val.items()},
                    ["who", "log", "accuracy"],
                    ref,
                )
    for tag, items in [("", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(
            OUT / ("crocoiteeuclasefeldspar" + suffix + tag + ".csv"), index=False, float_format="%.10f"
        )


if __name__ == "__main__":
    evaluate(FILE, MODES, ("padmix", "covermix"), "answer")
