"""Spectator-only chronological first alarms. Fixed budgets are retrospective."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclasequillfusion16 import OUT, SPLITS, load, models, old, path


def main():
    b, z, _, _ = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    i = np.arange(len(s))
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(path("net")) as net, np.load(old("gradient")) as g:
        for split in SPLITS:
            for h in (16, 24, 32):
                keep = a[str(h) + "_valid"] & a["ok"]
                pred = models(net, g[split] * 1.025, split + "_", h)
                for name in ("prior", "cue_half" if h != 32 else "base_half"):
                    p = pred[name]
                    for role, slot in [("any", p.argmax(1)), ("return", a["killer"])]:
                        v = p[i, slot]
                        y = a["y"][i, slot]
                        total = len(np.unique(r[keep]))
                        order = np.flatnonzero(keep)
                        order = order[np.lexsort((t[order], -v[order]))]
                        top = order[np.sort(np.unique(r[order], return_index=True)[1])]
                        for cut in (0.3, 0.5, 0.7, 100, 200):
                            u = first(z, s, h, slot, v, keep, cut) if cut < 1 else top[:cut]
                            if not len(u):
                                continue
                            hit = u[y[u]]
                            lag = (a["lag"][hit] - h) * 1000 / 64
                            assert len(np.unique(r[u])) == len(u) and (lag > 0).all()
                            rows.append(
                                dict(
                                    split=split,
                                    h=h,
                                    name=name,
                                    role=role,
                                    cut=cut,
                                    eligible=total,
                                    n=len(u),
                                    hits=len(hit),
                                    false=len(u) - len(hit),
                                    coverage=len(u) / total,
                                    predicted=v[u].mean(),
                                    precision=y[u].mean(),
                                    ms=np.median(lag) if len(hit) else np.nan,
                                    early250=(lag >= 250).sum(),
                                    early500=(lag >= 500).sum(),
                                )
                            )
                            if split == "strict" and cut == 0.5 and name != "prior":
                                for ix in (hit, u[~y[u]]):
                                    if len(ix):
                                        j = ix[0]
                                        print(
                                            h,
                                            role,
                                            r[j],
                                            t[j] + h,
                                            slot[j],
                                            v[j],
                                            pred["prior"][j, slot[j]],
                                            y[j],
                                            a["lag"][j] - h,
                                            np.flatnonzero(a["y"][j]),
                                            a["killer"][j],
                                        )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequillalerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
