"""Inspect stopping policy errors, including one opportunity per round as a control."""

import numpy as np
import pandas as pd
from crocoiteeuclaseumberstop16 import OUT, SPLITS, cache, choices, dest, evaluate, load, path, pick, streams


def main():
    b, z, _, _ = load()
    s = b["s"]
    t = z["t"][s]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    plan = streams(s, t, r, a)
    first = np.zeros(len(s), bool)
    i = plan[1][plan[2] == 16]
    first[i[np.unique(r[i], return_index=True)[1]]] = True
    with np.load(cache("forecast")) as f, np.load(dest("net")) as net, np.load(dest("value")) as val:
        for split in SPLITS:
            for m in (16, 32):
                p = f[f"{split}_16_32_dosemotion"][:, 1]
                q = f[f"{split}_32_{m}_dosemotion"][:, 1]
                for name, pair in choices(f, net, val, a, split, m, "dosemotion", 0.25).items():
                    if name.startswith("raw"):
                        continue
                    j, h, w, v = pick(plan, s, t, r, *pair)
                    for scope, mask in (("all", j >= 0), ("first", first[j])):
                        for cut in (0.25, 700):
                            x, take, hit, lead = evaluate(r, j[mask], h[mask], w[mask], v[mask], a, m, cut, len(ids))
                            ix = np.flatnonzero(mask)[take]
                            u = j[ix]
                            clock = h[ix]
                            slot = w[ix]
                            probability = np.where(clock == 16, p[u, slot], q[u, slot])
                            rows.append(
                                dict(
                                    split=split,
                                    m=m,
                                    name=name,
                                    scope=scope,
                                    cut=cut,
                                    total=first.sum(),
                                    calls=len(u),
                                    hits=hit.sum(),
                                    late=x[:, 2].sum(),
                                    miss=x[:, 3].sum(),
                                    coverage=len(u) / first.sum(),
                                    precision=hit.mean(),
                                    forecast=probability.mean(),
                                    firstclock=(clock == 16).sum(),
                                    lead=np.median(lead[hit]) * 1000 / 64,
                                )
                            )
                            if (
                                split == "strict"
                                and m == 32
                                and scope == "all"
                                and cut == 0.25
                                and name in ("future", "both")
                            ):
                                for arr in (hit, ~hit):
                                    for k in np.flatnonzero(arr & (clock == 32) & (p[u].max(1) >= 0.25))[:3]:
                                        j0 = u[k]
                                        print(
                                            name,
                                            ids[r[j0]],
                                            t[j0],
                                            p[j0].argmax(),
                                            p[j0].max(),
                                            slot[k],
                                            probability[k],
                                            lead[k],
                                            np.flatnonzero(a["y"][j0]),
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseumbercalls.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
