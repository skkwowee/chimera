"""Per-live-player scores. Strongest enemy sound is off line at
its sampled pose. Narrow groups also require no current enemy line
and no recent own shot or damage. Neither implies sensory isolation.
Average over qualifying players, then landmarks in each round.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import data, g, m, plans
from crocoitebuystrata16 import slices
from crocoiteechogeo16 import FILE
from crocoiteechonet16 import k, read, sound, targets
from crocoitescore16 import e
from johannseniteaudit16 import slot


def masks(d, z):
    v = z["live"]
    at = (100 * z["r"][:, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][:, None]
    log = k.events()

    def prior(a):
        return np.searchsorted(a, at, "right") > np.searchsorted(a, at - 32, "right")

    quiet = ~(prior(log["shot"]) | prior(log["take"]) | z["clear"][:, 2].any(2))
    h = sound(z, read(z), "full").reshape(len(v), 10, 2, 7)
    hidden = (h[:, :, :, 0] > 0) & (h[:, :, :, 5] == 0) & (np.abs(h[:, :, :, 3]) > 0.25)
    shot = hidden[:, :, 0] & v
    step = hidden[:, :, 1] & v
    return dict(
        all=v,
        balanced=v & slices(d, z)["balanced"][:, None],
        shot=shot,
        step=step,
        quietshot=shot & quiet,
        quietstep=step & quiet,
        stepalone=quiet & step & (h[:, :, 0, 0] == 0),
    ), h


def main():
    d, z, bank = data(FILE)
    y = targets(z, d).astype(float)
    units, h = masks(d, z)
    rows = []
    for split in ("strict", "teams", "maps"):
        p = {k.removeprefix(split + "_"): v for k, v in bank.items() if k.startswith(split + "_")}
        for scope, mask in units.items():
            r, reduce = plans(z, mask.any(1))["round"]
            meta = d.iloc[r].reset_index(drop=True)

            def losses(v, mask=mask, reduce=reduce, scope=scope):
                a = ((v - y) ** 2).mean(2)
                j = (h[:, :, int("step" in scope), 3] < 0).astype(int)
                toward = np.take_along_axis(a, j[:, :, None], 2)
                b = np.concatenate([a[:, :, :2].mean(2, keepdims=True), a[:, :, 2:], toward], 2)
                return reduce((b * mask[:, :, None]).sum(1) / mask.sum(1).clip(1)[:, None])

            err = {k: losses(v) for k, v in p.items()}
            names = ["turn", "fire", "death", "advance", "toward"]
            width = 4 if scope in ("all", "balanced") else 5
            for key, v in err.items():
                if key != "full":
                    g.summarize(
                        rows,
                        meta,
                        "cue",
                        split,
                        scope,
                        key + "_vs_full",
                        names[:width],
                        v[:, :width],
                        err["full"][:, :width],
                    )
            if split == "strict":
                g.summarize(
                    rows,
                    meta,
                    "cue",
                    split,
                    scope,
                    "current_vs_live",
                    names[:width],
                    err["current"][:, :width],
                    err["live"][:, :width],
                )
            if scope in ("all", "quietshot", "quietstep"):
                print(
                    split,
                    scope,
                    len(r),
                    {
                        k: v.mean(0).round(6).tolist()
                        for k, v in err.items()
                        if k in ("none", "full", "wrong", "older", "unsigned")
                    },
                )
            if scope not in ("quietshot", "quietstep"):
                continue
            j = (h[:, :, int("step" in scope), 3] < 0).astype(int)

            def chosen(a, j=j):
                return np.take_along_axis(a[:, :, 0], j[:, :, None], 2)[:, :, 0]

            prob = np.where(mask, chosen(p["full"]), -1)
            for cut in (0.2, 0.3, 0.4):
                ids = e.first_crossing(z, prob.max(1), cut)
                if not len(ids):
                    continue
                slotid = prob[ids].argmax(1)
                hit = chosen(y)[ids, slotid]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope=scope,
                        design="full",
                        endpoint="toward",
                        cut=cut,
                        n=len(ids),
                        eligible=len(r),
                        hits=hit.sum(),
                        forecast=prob[ids, slotid].mean(),
                        observed=hit.mean(),
                    )
                )
                if split == "strict" and cut == 0.3:
                    for keep in (hit > 0, hit == 0):
                        q = ids[keep]
                        if not len(q):
                            continue
                        i = q[prob[q].max(1).argmax()]
                        rr = d.iloc[z["r"][i]]
                        print(
                            scope,
                            rr.demo,
                            rr["round"],
                            z["t"][i],
                            slot(prob[i].argmax()),
                            prob[i].max(),
                            int(chosen(y)[i, prob[i].argmax()]),
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechoaudit.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
