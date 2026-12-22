"""Beryl. Earliest quiet opening calls per round on strict development.

Verify the opening choice by chronological order on all living slots.
Require that the pair remain quiet for all four samples. Lead ends
at either player's first discharge or opposing gun HP exchange.
Predict the focal player's first damage exchange and the orientation
of the earlier opening. Direction names potential screen access.
No conditioning on future availability. Thresholds are exploratory.
"""

import numpy as np
import pandas as pd
from berylopen16 import BANK
from berylwindow16 import MAIN, OUT, load, path, targets
from rubyscore16 import bootstrap, development, first


def audit(z, t, i):
    with np.load(BANK) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        look = f["clean"]
        when = f["cleantime"]
        view = f["view"]
        quality = f["quality"]
    lag = np.minimum(t["shots"], t["lag"])
    count = 0
    for j in i:
        slots = np.flatnonzero(z["live"][j] & (lag[j] > 32))
        options = {a: [] for a in slots}
        for a in slots:
            for b in slots:
                if a // 5 == b // 5 or z["geom"][j, 1, a, b, 3] or z["geom"][j, 1, b, a, 3]:
                    continue
                e = a * 5 + b % 5
                if view[j, e].any():
                    k = view[j, e].argmax()
                    options[a].append((k, 0, -quality[j, e, k], b % 5))
                    options[b].append((k, 1, -quality[j, e, k], 5 + a % 5))
        for a in np.flatnonzero(z["live"][j]):
            seen = options.get(a, [])
            k, _, _, h = min(seen) if seen else (99, 0, 0, 10)
            assert look[j, a] == h and when[j, a] == (8 * (k + 1) if seen else 129)
            count += 1
    print("checked", count, flush=True)
    return look[i], when[i], lag[i]


def main():
    z, _ = load()
    t = targets(z)
    i = np.flatnonzero(z["active"] & z["test"]["strict"].any(0))
    look, when, lag = audit(z, t, i)
    r = z["r"][i]
    tick = z["tick"][i]
    d = development()[0]
    rows = []
    j = np.arange(len(i))
    for model in MAIN:
        with np.load(path("strict", model)) as f:
            np.testing.assert_array_equal(i, f["idx"])
            p = f["pred"][:, :1620].reshape(-1, 10, 162)[:, :, 152:]
        h = p.reshape(-1, 100).argmax(1)
        a, u = h // 10, h % 10
        b = 5 * (a < 5) + u % 5
        prob = p[j, a, u]
        opened = look[j, a] == u
        code = t["code"][i, a]
        lead = np.minimum(lag[j, a], lag[j, b])
        hit = opened & (code < 140) & (code // 7 % 5 == u % 5)
        assert (lead[hit] > 32).all()
        for cut in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
            ok = np.flatnonzero(prob >= cut)
            k = ok[first(r[ok], tick[ok], prob[ok])]
            good = k[hit[k]]
            if not len(good):
                continue
            stat = bootstrap(d, r[k])(hit[k].astype(float))
            rows.append(
                dict(
                    model=model,
                    cut=cut,
                    eligible=len(np.unique(r)),
                    n=len(k),
                    hits=len(good),
                    miss=len(k) - len(good),
                    opened=opened[k].sum(),
                    pred=prob[k].mean(),
                    rate=hit[k].mean(),
                    low=stat["low"],
                    high=stat["high"],
                    median=np.median(lead[good]) / 64,
                    one=(lead[good] >= 64).sum(),
                    screen=np.median(when[good, a[good]]) / 64,
                    survive=(code[good] % 7 == 4).sum(),
                    traded=(code[good] % 7 == 6).sum(),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "berylcalls.csv", index=False, float_format="%.10f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
