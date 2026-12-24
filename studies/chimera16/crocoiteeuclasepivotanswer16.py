"""Separate postplant landmark. No future defuse or kill requirement."""

import numpy as np
from crocoiteeuclasenorthnet16 import SPLITS, panel, regress
from crocoiteeuclasepivotevent16 import OUT, north, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with (
        np.load(north("nav")) as n,
        np.load(store("event")) as e,
        np.load(OUT / "fuseclock-local.npz") as f,
        np.load(OUT / "popfire-local.npz") as log,
    ):
        r = n["r"]
        valid = np.where(keep & (e["hurt"] >= 0))[0]
        h = valid[np.lexsort((plant[valid], r[valid]))]
        h = h[np.unique(r[h], return_index=True)[1]]
        j = np.searchsorted(f["r"], r[h])
        start = f["tick"][j]
        first = e["hurtTick"][h]
        src = e["hurt"][h]
        g = np.where(src >= 25, src % 5 + 5, src // 5)
        v = np.where(src >= 25, (src % 25) // 5, src % 5 + 5)
        events = log["events"]
        order = np.argsort(events[:, 0])
        events = events[order]
        out = {}
        for delay in (0, 16, 32):
            rows = []
            for k, idx in enumerate(h):
                t = first[k] + delay
                if (0 <= f["wait"][j[k]] <= t) or f["end"][j[k]] <= t:
                    continue
                part = events[np.searchsorted(events[:, 0], r[idx]) : np.searchsorted(events[:, 0], r[idx], "right")]
                time = part[:, 1] - start[k]
                seen = (time > 0) & (time <= t)
                if (seen & (part[:, 5] == 1)).any():
                    continue
                assert not (0 <= e["killTick"][idx] <= t)
                actor, target, gun, kind, dmg = part[:, 2:].T
                hit = seen & (kind == 0) & (gun == 1) & (actor == g[k]) & (target == v[k]) & (time == first[k])
                assert hit.any()
                nlive = n["live"][idx].reshape(2, 5).sum(1)
                side = g[k] // 5
                base1 = [*nlive, *n["state"][idx, :, :2].reshape(2, 5, 2).sum(1).ravel(), t / 1280]
                prefix = [side, dmg[hit].sum() / 100, (side * 2 - 1) * dmg[hit].sum() / 100]
                response = []
                for who in (g[k], v[k]):
                    ally = (actor >= 0) & (actor // 5 == who // 5) & (actor != who)
                    for mask in (actor == who, ally):
                        after = mask & seen & (time > first[k])
                        response.extend(
                            [
                                float((after & (kind == 2) & (gun == 1)).any()),
                                float((after & (kind == 3)).any()),
                                dmg[after & (kind == 0) & (gun == 1)].sum() / 100,
                            ]
                        )
                rows.append([idx, *base1, *prefix, *response])
            x = np.array(rows)
            i = x[:, 0].astype(int)
            out[str(delay)] = i
            print(delay, len(i))
            for split in SPLITS:
                tr = b[split + "_tr"][:, q[i]]
                te = b[split + "_te"][:, q[i]].argmax(0)
                y = b["win"][q[i]]
                out[split + str(delay)] = np.column_stack(
                    [
                        regress(tr, te, w, y, 30)
                        for w in (
                            x[:, 1:8],
                            x[:, 1:11],
                            x[:, 1:],
                            np.c_[x[:, 1:11], x[:, 11:14], x[:, 17:20]],
                            np.c_[x[:, 1:11], x[:, 14:17], x[:, 20:23]],
                        )
                    ]
                )
    np.savez(store("answer"), **out)


if __name__ == "__main__":
    main()
