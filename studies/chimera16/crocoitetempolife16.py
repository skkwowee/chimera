"""Equal round survival and damage scores. Use only alive players at
the update, with separate estimates for the eight non-duelist slots.
"""

import numpy as np
import pandas as pd
from crocoiteonsetnet16 import k as log
from crocoitepulselaw16 import FILE as LAW
from crocoitepulsescore16 import e, m, setup, slot
from crocoiterolealert16 import plans
from crocoitetemporisk16 import FILE, development, g, outcomes, sample


def main():
    d, z = development()[0], sample()
    b, use, units = setup(z)
    state, live = outcomes(z)
    duel = (np.arange(10) == b["i"][:, None]) | (np.arange(10) == b["j"][:, None])
    masks = dict(all=live, duel=duel, other=live & ~duel)
    rows = []
    with np.load(FILE) as f, np.load(LAW) as h:
        for key in b:
            for bank in (f, h):
                np.testing.assert_array_equal(bank[key], b[key])
        for split in ("strict", "teams", "maps"):
            ps = {k.removeprefix(split + "_"): f[k] for k in f.files if k.startswith(split + "_")}
            for scope, mask in masks.items():
                r, reduce = plans(b, mask.any(1))["round"]
                meta = d.iloc[r].reset_index(drop=True)
                err = {}
                for k, p in ps.items():
                    loss = [((p[:, :, -1] if k == "binary" else p[:, :, 2:].sum(2)) - (state >= 2)) ** 2]
                    if k != "binary":
                        loss.extend(
                            [
                                ((p - np.eye(4)[state]) ** 2).sum(2),
                                ((1 - p[:, :, 0]) - (state > 0)) ** 2,
                                (p[:, :, 2] - (state == 2)) ** 2,
                                (p[:, :, 1] - (state == 1)) ** 2,
                            ]
                        )
                    err[k] = reduce(np.column_stack([(a * mask).sum(1) / mask.sum(1).clip(1) for a in loss]))
                old = (h[split + "_full"][:, 11:21] - (state >= 2)) ** 2
                err["law"] = reduce(((old * mask).sum(1) / mask.sum(1).clip(1))[:, None])
                for k, v in err.items():
                    n = v.shape[1]
                    if k != "full":
                        g.summarize(
                            rows,
                            meta,
                            "life",
                            split,
                            scope,
                            k + "_vs_full",
                            ["death", "joint", "hurt_or_dead", "early", "hurt_alive"][:n],
                            v,
                            err["full"][:, :n],
                        )
                if scope != "other":
                    continue
                print(split, {k: v.mean(0).round(6).tolist() for k, v in err.items()})
                risk = np.where(mask, ps["full"][:, :, 2:].sum(2), -1)
                for cut in (0.2, 0.35, 0.5):
                    ids = e.first_crossing(b, risk.max(1), cut)
                    if not len(ids):
                        continue
                    u = risk[ids].argmax(1)
                    hit = state[ids, u] >= 2
                    key = (b["r"][ids].astype(np.int64) * 100 + u) * 10**7 + b["t"][ids] + 16
                    clock = log.events()["dead"]
                    delay = np.append(clock, 10**17)[np.searchsorted(clock, key + 1)] - key
                    np.testing.assert_array_equal(delay <= 112, hit)
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope=scope,
                            design="full",
                            cut=cut,
                            n=len(ids),
                            eligible=len(r),
                            forecast=risk[ids, u].mean(),
                            observed=hit.mean(),
                            hits=hit.sum(),
                            useful=(hit & (delay >= 16)).sum(),
                            lead=np.median(delay[hit]) / 64 if hit.any() else np.nan,
                        )
                    )
                    if split == "strict" and cut == 0.5:
                        for which in (hit & (delay >= 16), ~hit):
                            if which.any():
                                a = np.where(which, risk[ids, u], -1).argmax()
                                j = ids[a]
                                demo = d.iloc[b["r"][j]]
                                print(
                                    demo.demo,
                                    demo["round"],
                                    b["t"][j],
                                    slot(b["i"][j]),
                                    slot(b["j"][j]),
                                    slot(u[a]),
                                    risk[j, u[a]],
                                    min(113, delay[a]),
                                )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitetempolife.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
