"""Distinguish continuing fire from new assistance. Hold earliest choices fixed."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with np.load(store("land")) as n, np.load(store("ally")) as a, np.load(store("assist")) as net:
        i, j = a["i"], a["j"]
        group = 2 * i + a["defensive"]
        size = 2 * len(n["r"])

        def total(v):
            return np.bincount(group, weights=v, minlength=size)

        hit = a["y"][:, 0]
        multi = total(np.ones(len(i))) > 1
        ahead = np.full(size, 9999)
        np.minimum.at(ahead, group[hit], a["delay"][hit])
        r = np.repeat(n["r"], 2)
        tick = np.repeat(n["tick"], 2)
        # The helper need not have shot yet, and all alternatives must also be quiet.
        quiet = total(n["cues"][i, :, j, 0].sum(1)) == 0
        wound = np.arange(size) % 2 == 1
        first = np.repeat(n["first"] & (n["lag"] == 0), 2)

        def earliest(mask):
            idx = np.flatnonzero(mask)
            idx = idx[np.lexsort((idx, tick[idx], r[idx]))]
            out = np.zeros(size, bool)
            out[idx[np.unique(r[idx], return_index=True)[1]]] = True
            return out

        chosen = earliest(multi)
        windows = dict(
            all=multi,
            quiet=multi & quiet,
            later=multi & (ahead > 16),
            half=multi & (ahead > 32),
            wounded=multi & wound,
            shooter=multi & ~wound,
            earliest=chosen,
            opening=multi & first,
        )
        for split in SPLITS:
            k = split + "_"
            vals = {name: net[k + name][:, 0] for name in ("range", "sight", "motion", "old", "swap", "cue")}
            vals.update(angle=a["view"][:, 2], lock=a["view"][:, 4], nearest=a["range"][:, 0], random=np.ones(len(i)))
            pick = {}
            for name, p in vals.items():
                top = np.full(size, -np.inf)
                np.maximum.at(top, group, p)
                best = p == top[group]
                pick[name] = (1 - total(best * hit) / total(best).clip(1))[:, None]
            for name, mask in windows.items():
                at = mask & (ahead <= 128)
                if split == "strict":
                    print(name, at.sum(), len(np.unique(r[at])))
                if len(np.unique(r[at])) >= 10:
                    compare(
                        rows,
                        d,
                        r,
                        at,
                        -1,
                        name,
                        split,
                        pick,
                        [(key, "sight") for key in pick if key != "sight"],
                        ["miss"],
                    )
                if name in ("quiet", "earliest", "opening", "wounded", "shooter"):
                    risk = {
                        key: ((vals[key] - hit) ** 2)[:, None]
                        for key in ("range", "motion", "old", "swap", "sight", "cue")
                    }
                    compare(
                        rows,
                        d,
                        r[group],
                        mask[group],
                        -1,
                        name,
                        split,
                        risk,
                        [(key, "sight") for key in risk if key != "sight"],
                        ["brier"],
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasequiverquiet.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
