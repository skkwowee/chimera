"""Will a player lose all nearby support to gun deaths over two seconds?
Distances stay fixed. This is a roster event, not a forecast of future positions."""

import numpy as np
import pandas as pd
from crocoiteeuclaseagatemask16 import BITS, OUT, SPLITS, load
from crocoiteeuclaseagatemask16 import FILE as MASK
from crocoiteeuclaseopalscore16 import score
from crocoitefeedscore16 import first


def label(live, alive, near, threat):
    return alive & ((near & live[:, None]).any(2)) & ~(near & alive[:, None]).any(2) & (threat & alive[:, None]).any(2)


def main():
    b, z, d, plan = load()
    s = b["s"]
    x = z["x"][s, 4, :, :3]
    distance = np.linalg.norm(x[:, :, None] - x[:, None], axis=-1)
    same = np.arange(10)[:, None] // 5 == np.arange(10) // 5
    near = (distance <= 800) & same & ~np.eye(10, dtype=bool)
    threat = (distance <= 600) & ~same
    live = b["alive"]
    lost = b["y"].any(2)
    truth = label(live, live & ~lost, near, threat)
    ids, r = np.unique(z["r"][s], return_inverse=True)
    t = z["t"][s]
    eligible = live & (near & live[:, None]).any(2) & (threat & live[:, None]).any(2)
    print(truth.sum(), truth.any(1).sum(), eligible.any(1).sum(), len(np.unique(r[eligible.any(1)])))
    assert (truth <= eligible).all()
    rows = []
    calls = []
    with np.load(MASK) as bank:
        n, m = bank["n"], bank["m"]
        events = np.zeros((len(n), 10), bool)
        for ix in np.array_split(np.arange(len(n)), 1 + len(n) // 20000):
            a = n[ix]
            events[ix] = label(live[a], live[a] & (BITS[m[ix]] == 0), near[a], threat[a])
        for split in SPLITS:
            val = {}
            for mode in ("instant", "forward", "uniform", "pad"):
                w = bank[split + "_" + mode]
                prob = np.stack([np.bincount(n, weights=w * v, minlength=len(r)) for v in events.T], 1)
                any_event = np.bincount(n, weights=w * events.any(1), minlength=len(r))
                val[mode] = np.c_[((prob - truth) ** 2).sum(1), (any_event - truth.any(1)) ** 2]
                who = prob.argmax(1)
                risk = prob.max(1)
                for cut in [0.10, 0.25, 0.4, 0.6]:
                    ix = first(r, t, risk >= cut, risk)
                    if not len(ix):
                        continue
                    hit = ix[truth[ix, who[ix]]]
                    miss = ix[~truth[ix, who[ix]]]
                    support = near[hit, who[hit]] & live[hit]
                    lag = np.where(support, b["lag"][hit], 0).max(1)
                    calls.append(
                        dict(
                            split=split,
                            model=mode,
                            cut=cut,
                            rounds=len(ids),
                            calls=len(ix),
                            mean=risk[ix].mean(),
                            hits=len(hit),
                            lead_ms=np.median(lag) * 1000 / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and mode == "instant" and cut == 0.4 and len(hit) and len(miss):
                        for j in [hit[0], miss[0]]:
                            ally = near[j, who[j]] & live[j]
                            print(
                                ids[r[j]],
                                t[j],
                                who[j],
                                risk[j],
                                np.flatnonzero(ally),
                                b["lag"][j, ally],
                                lost[j, who[j]],
                                truth[j, who[j]],
                            )
            for ref in ("uniform", "pad"):
                score(rows, d, {"all": plan["all"]}, split, "support", val, ["actor", "any"], ref)
    for key, table in [("isolated", rows), ("calls", calls)]:
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclaseagate" + key + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
