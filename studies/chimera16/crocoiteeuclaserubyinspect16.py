"""Compare calibrated geometry to auxiliary scores, including persistent
or delayed exposure. Prepare replay selection without future filters."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalscore16 import score
from crocoiteeuclaserubynet16 import FILE
from crocoiteeuclaserubyproxy16 import ANGLE, OUT, SPLITS, load
from crocoiteeuclaserubyproxy16 import FILE as PROXY
from crocoitefeedscore16 import first, units


def main():
    b, z, d, plan = load()
    r = z["r"][b["s"]]
    ids, inv = np.unique(r, return_inverse=True)
    ticks = z["t"][b["s"]]
    with np.load(ANGLE) as f:
        future = f["open"].reshape(len(r), 50, 4)
    y = future.any(2)
    persistent = (future[:, :, 1:] & future[:, :, :-1]).any(2)
    delayed = y & ~future[:, :, 0]
    kill = b["y"].reshape(len(r), 50).astype(bool)
    rows = []
    watch = []
    with np.load(FILE) as a, np.load(PROXY) as f:
        now = f["now"]

        def pack(v):
            x = np.zeros(b["mask"].shape, bool)
            x[f["n"], f["i"], f["k"]] = v
            return x.reshape(len(x), 50)

        eligible = pack(now[:, 12] == 0)
        hidden = pack(now[:, 0] == 0)
        noflash = pack((now[:, 13] == 0) & (now[:, 14] == 0))
        assert not (y & ~eligible).any()
        for split in SPLITS:
            key = split + "_"
            p = a[key + "open_aux"].reshape(len(r), 50) * eligible
            motion = f[key + "motion"].reshape(len(r), 50)
            bank = dict(
                open=p,
                pose=f[key + "pose"].reshape(len(r), 50),
                motion=motion,
                blend=(p + motion) / 2,
                unmasked=a[key + "open_aux"].reshape(len(r), 50),
            )
            val = {}
            rank = {}
            for name, v in bank.items():
                q = v.astype(float)
                val[name] = np.c_[((q - y) ** 2).sum(1), -np.log(np.where(y, q, 1 - q).clip(1e-12)).sum(1)]
                pick = q.argmax(1)
                n = np.arange(len(r))
                rank[name] = np.c_[~y[n, pick], ~persistent[n, pick], ~delayed[n, pick]]
                for cut in (0.1, 0.2, 0.25):
                    for scope, mask in dict(
                        all=eligible, noflash=noflash & eligible, obscured=hidden & noflash & eligible
                    ).items():
                        risk = q[n, pick]
                        ix = first(r, ticks, mask[n, pick] & (risk >= cut), risk)
                        if len(ix) == 0:
                            continue
                        ok = y[ix, pick[ix]]
                        h = ix[ok]
                        miss = ix[~ok]
                        lead = 8 * (1 + future[h, pick[h]].argmax(1))
                        watch.append(
                            dict(
                                split=split,
                                mode=name,
                                scope=scope,
                                cut=cut,
                                n=len(ix),
                                coverage=len(ix) / len(ids),
                                mean=risk[ix].mean(),
                                hits=len(h),
                                precision=ok.mean(),
                                false=len(miss),
                                sustained=persistent[ix, pick[ix]].sum(),
                                delayed=delayed[ix, pick[ix]].sum(),
                                killed=kill[h, pick[h]].sum(),
                                lead=np.median(lead) / 64 if len(h) else np.nan,
                            )
                        )
                        if split == "strict" and name == "open" and cut == 0.25 and scope == "all":
                            for j in np.r_[h[persistent[h, pick[h]]][:1], miss[:1]]:
                                print(j, risk[j], future[j, pick[j]], kill[j, pick[j]], b["lag"][j, pick[j] // 5])
            score(rows, d, {"all": plan["all"]}, split, "proxy", val, ["brier", "log"], "open")
            for j, (name, truth) in enumerate([("any", y), ("sustained", persistent), ("delayed", delayed)]):
                sub = units(dict(r=ids), inv, {name: truth.any(1)})
                score(rows, d, sub, split, "given", {k: v[:, j : j + 1] for k, v in rank.items()}, ["miss"], "open")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserubyinspect.csv", index=False, float_format="%.10f")
    pd.DataFrame(watch).to_csv(OUT / "crocoiteeuclaserubyreview.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
