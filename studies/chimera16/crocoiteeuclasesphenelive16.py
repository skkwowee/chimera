"""Replay update at the first new gun death, using only elapsed time and its link."""

import numpy as np
import pandas as pd
from crocoiteeuclasesphenenet16 import ANGLE, links, modifiers
from crocoiteeuclasesphenenet16 import FILE as NET
from crocoiteeuclasesphenescore16 import COVER, FILE, MODES, OUT, SPLITS, graph, labels, law, load, score, units
from crocoitefeedscore16 import first


def update(a, key, w, delta, allow, tick):
    # elapsed is observed by the replay update. No second label enters.
    rate = a[key].astype(float) * allow[:, :, None]
    boost = np.einsum("nki,nij->nkj", delta, w).clip(-3, 3)
    h = rate * np.exp(boost)
    length = np.clip((128 - tick[:, None]) / 32 - np.arange(4), 0, 1)
    total = h.sum(1)
    cum = total * length
    factor = np.exp(cum - cum.cumsum(1)) * (-np.expm1(-cum)) / total.clip(1e-80)
    event = (h * factor[:, None]).sum(2)
    assert np.all(event.sum(1) <= 1 + 1e-7)
    return event


def main():
    b, z, d, _ = load()
    y, v, t, _, tie = labels(b, z)
    f, g, _, _, normal, reply, again = graph(b)
    ix = f.argmax(1)
    n = np.arange(len(ix))
    valid = (t[:, 0] <= 128) & ~tie
    allow = (normal | reply | again)[ix]
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    tick = z["t"][b["s"]] + t[:, 0]
    cuts = units(dict(r=ids), r, dict(first=valid, fast=valid & (t[:, 0] <= 32), slow=valid & (t[:, 0] > 64)))
    rows = []
    calls = []
    with np.load(ANGLE) as a:
        features = dict(a)
    with np.load(NET) as a, np.load(FILE) as bank, np.load(COVER) as c:
        for split in SPLITS:
            vals = {}

            def pack(name, p, q, total, vals=vals):
                vals[name] = np.c_[(p - y) ** 2, (q - v) ** 2, (total - (t[:, 1] <= 128)) ** 2]

            seq = law(b, c[split + "_cover_seq"])[n, ix]
            pack(
                "sequence",
                seq[:, 1] / seq[:, 0].clip(1e-40),
                seq[:, 2] / seq[:, 0].clip(1e-40),
                seq[:, 3:5].sum(1) / seq[:, 0].clip(1e-40),
            )
            for mode in MODES:
                key = split + "_" + mode
                base = bank[key][n, ix].astype(float)
                prob = base[:, 1:5] / base[:, :1].clip(1e-40)
                pack(mode + "prior", prob[:, 0], prob[:, 1], prob[:, 2:].sum(1))
                w = a[key + "_w"][b[split + "_te"].argmax(0)]
                delta = np.zeros((len(ix), 50, 12), dtype="f")
                *_, rr, ss = links()
                x = modifiers(features, mode)[n, ix]
                delta[n[:, None], rr[ix], :6] = x
                delta[n[:, None], ss[ix], 6:] = x
                e = update(a, key, w, delta, allow, t[:, 0].clip(max=128))
                p = (e * reply[ix]).sum(1)
                q = (e * again[ix]).sum(1)
                pack(mode, p, q, e.sum(1))
                if mode != "angle":
                    continue
                for kind, risk, target in [("trade", p, y), ("repeat", q, v)]:
                    for cut in [0.1, 0.2, 0.3, 0.5]:
                        # The same observed death can be reached from multiple overlapping landmarks.
                        pick = first(r, tick, (t[:, 0] < t[:, 1]) & (t[:, 0] <= 128) & (risk >= cut), z["t"][b["s"]])
                        pick = pick[valid[pick]]
                        hit = pick[target[pick]]
                        if len(pick) == 0:
                            continue
                        calls.append(
                            dict(
                                split=split,
                                kind=kind,
                                cut=cut,
                                rounds=len(np.unique(r[valid])),
                                calls=len(pick),
                                mean=risk[pick].mean(),
                                hits=len(hit),
                                lead=np.median(t[hit, 1] - t[hit, 0]) * 1000 / 64 if len(hit) else np.nan,
                            )
                        )
                        miss = pick[~target[pick]]
                        if split == "strict" and len(hit) and len(miss) and cut == 0.2:
                            for j in [hit[0], miss[0]]:
                                print(
                                    kind,
                                    ids[r[j]],
                                    tick[j],
                                    ix[j],
                                    risk[j],
                                    t[j, :2],
                                    g[j].argmax() if g[j].any() else -1,
                                )
            for ref in ["sequence", "frozen", "angleprior", "angle"]:
                score(rows, d, cuts, split, "live", vals, ["trade", "repeat", "next"], ref)
    for tag, table in [("live", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasesphene" + tag + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
