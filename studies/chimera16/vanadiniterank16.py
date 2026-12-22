"""Vanadinite. Retrospective trader ranking given a trade.
Supply the victim and optionally killer at evaluation. The comparison
excludes two posthumous replies. These are not live success rates.
"""

import numpy as np
import pandas as pd
from adamitenet16 import RAYS, align, k
from mimetitenet16 import events
from vanadinitescore16 import FILE, development, feasible, g, inventory, labels, load, m, read, table


def main():
    z, _, bank = read(FILE)
    d = development()[0]
    c4, _ = inventory(z, load(z))
    v, j, h, trade, lead, end = labels(z)
    i = np.flatnonzero(trade & z["live"][np.arange(len(v)), h])
    mask = feasible(z)[i, v[i]]
    true = h[i] % 5
    slot = (v[i, None] // 5) * 5 + np.arange(5)
    foe = 5 * (v[i] < 5) + j[i]
    quiet = events(z)[0][i, h[i]]
    meta = d.iloc[z["r"][i]].reset_index(drop=True)
    r = np.arange(len(i))
    assert mask[r, true].all()
    with np.load(RAYS) as f:
        at = align(f, z)[i]
        x = f["pose"][at]
        ray = f["rays"][at]
    p, direction = k.position(x[:, None], 0)
    helper = p[r[:, None], slot]
    delta = p[r, foe, None] - helper
    delta[:, :, 2] -= 16
    angle = np.rad2deg(
        np.arccos(((delta * direction[r[:, None], slot]).sum(2) / np.linalg.norm(delta, axis=2).clip(1)).clip(-1, 1))
    )
    cue = dict(near=-np.linalg.norm(helper - p[r, v[i], None], axis=2), aim=-angle)
    for name, t in (("screen", 0), ("move", 1), ("back", 3)):
        line = ray[r[:, None], slot, foe[:, None], t]
        cue[name] = 360 * (line[:, :, 1] & line[:, :, 2]) - angle
    order = np.lexsort((z["u"][i], z["t"][i], z["r"][i]))
    first = order[np.unique(z["r"][i][order], return_index=True)[1]]
    scopes = dict(
        all=r,
        first=first,
        choice=np.flatnonzero(mask.sum(1) >= 2),
        carrier=np.flatnonzero(c4[i, v[i]]),
        quiet=np.flatnonzero(quiet),
        active=np.flatnonzero(~quiet),
        early=np.flatnonzero(lead[i] >= 32),
    )
    rows = []
    for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        q = table(bank[split])[i, v[i], :, 1:]

        def norm(x):
            return x / x.sum(1, keepdims=True).clip(min=1e-20)

        by = norm(q.sum(1))
        pair = norm(q[r, j[i]])
        top = {name: np.where(mask, x, -np.inf).argmax(1) for name, x in cue.items()}
        top.update(victim=by.argmax(1), pair=pair.argmax(1))
        hit = {name: (pick == true).astype(float)[:, None] for name, pick in top.items()}
        hit["uniform"] = 1 / mask.sum(1, keepdims=True)
        print(split, {k: round(float(x.mean()), 4) for k, x in hit.items()}, flush=True)
        for scope, ix in scopes.items():
            for name in ("near", "aim", "screen", "move", "back", "victim", "uniform"):
                g.summarize(
                    rows,
                    meta.iloc[ix],
                    "miss",
                    split,
                    scope,
                    name + "_vs_pair",
                    ["wrong_slot"],
                    1 - hit[name][ix],
                    1 - hit["pair"][ix],
                )
            for name, pr in (("pair", pair), ("victim", by)):
                rows.append(
                    dict(
                        panel="accuracy",
                        split=split,
                        scope=scope,
                        design=name,
                        n=len(ix),
                        hits=int(hit[name][ix].sum()),
                        rate=hit[name][ix].mean(),
                        forecast=pr[ix].max(1).mean(),
                        choices=mask[ix].sum(1).mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(m.OUT / "vanadiniterank.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
