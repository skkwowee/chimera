"""First joint sequence alert per round. Include misses with no qualifying kill."""

import numpy as np
import pandas as pd
from crocoiteeuclasechaintri16 import FILE, GRID, NAMES, NET, OLD, OUT, PAIR, TRI, compare, sample


def times(b, z):
    with np.load(OUT / "popfire-local.npz") as f:
        rnd, t, src, dst, gun, kind, hp = f["events"].T
    q = b["s"][b["q"]]
    clock = (100 * z["r"][q].astype(np.int64) + b["u"]) * 10**7 + z["t"][q] + 32 * (b["j"] + 1)
    kill = b["kill"]
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)
    out = {}
    for j, mask in ((1, ((kind == 0) & (hp > 0)) | (kind == 1)), (4, kind == 1)):
        i = legal & mask
        keys = np.sort((100 * rnd[i].astype(np.int64) + dst[i]) * 10**7 + t[i])
        out[j] = np.r_[keys, 10**18][np.searchsorted(keys, clock + kill.clip(max=64), "right")] - clock
    return out


def main():
    rows = []
    z = sample()
    with (
        np.load(FILE) as a,
        np.load(GRID) as b,
        np.load(PAIR) as p,
        np.load(NET) as f,
        np.load(OLD) as o,
        np.load(TRI) as t,
    ):
        q, j, u = b["q"], b["j"], b["u"]
        n = len(np.unique(q))
        kill = b["kill"]
        eta = times(b, z)
        r = np.arange(len(q))
        for split in ("strict", "teams", "maps"):
            _, joint = compare(a, b, p, f, o, t, split + "_")
            for col, h in ((1, 64), (4, 128)):
                y = a["y"][:, :, col]
                target = y.any(1)
                np.testing.assert_array_equal(target, (kill <= 64) & (eta[col] <= kill + h))
                for mode in ("soft", "full", "rank", "blend"):
                    risk = joint[mode][:, :, col]
                    source = risk.argmax(1)
                    correct = y[r, source] > 0
                    for exact in (False, True):
                        prob = risk.max(1) if exact else risk.sum(1)
                        order = np.lexsort((u, -prob, j, q))
                        for cut in (0.025, 0.05, 0.10, 0.15, 0.20):
                            ix = order[prob[order] >= cut]
                            if not len(ix):
                                continue
                            ix = ix[np.unique(q[ix], return_index=True)[1]]
                            yes = correct if exact else target
                            hits = ix[yes[ix]]
                            misses = ix[~yes[ix]]
                            lag = eta[col][hits]
                            rows.append(
                                dict(
                                    split=split,
                                    label=NAMES[col],
                                    mode=mode,
                                    exact=exact,
                                    cut=cut,
                                    n=n,
                                    alerts=len(ix),
                                    coverage=len(ix) / n,
                                    hits=len(hits),
                                    false_alerts=len(misses),
                                    forecast=prob[ix].mean(),
                                    observed=yes[ix].mean(),
                                    no_kill=(kill[misses] > 64).sum(),
                                    wrong_source=target[misses].sum(),
                                    named=correct[ix].sum(),
                                    median_kill=np.median(kill[hits]) / 64 if len(hits) else np.nan,
                                    median_return=np.median(lag) / 64 if len(hits) else np.nan,
                                    lead_second=(lag > 64).sum(),
                                )
                            )
                            if split == "strict" and mode == "soft" and cut == 0.10 and not exact:
                                for group in (hits[lag > 64], misses[kill[misses] <= 64], misses[kill[misses] > 64]):
                                    for i in group[:2]:
                                        print(
                                            NAMES[col],
                                            q[i],
                                            j[i],
                                            u[i],
                                            prob[i],
                                            min(kill[i], 65),
                                            min(eta[col][i], 193),
                                            correct[i],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasechainwatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
