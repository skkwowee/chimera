"""Person-site advance by +2s. Average both sites per live player,
then eligible players per landmark, finally landmarks per round.
First alerts pick the highest-scoring player and site at the first
crossing. Off-line step and shot cuts require no clear line to the
emitter now. They do not show whether the cue was perceived.
"""

import numpy as np
import pandas as pd
from crocoiteaidnet16 import design
from crocoiteaidscore16 import data, g, m, plans
from crocoitec4cue16 import FILE, future, reach
from crocoitescore16 import e
from johannseniteaudit16 import slot


def main():
    d, z, bank = data(FILE)
    now = reach(d, z, z["x"][:, 2])
    later, alive = future(d, z)
    y = (later > now + 0.08) & alive[:, :, None]
    live = z["live"]
    pos = z["x"][:, 2, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None], axis=3)
    off = live[:, None, :] & ~z["clear"][:, 2] & (np.arange(10)[:, None] // 5 != np.arange(10) // 5)
    edges = design(z)("full").cpu().numpy().reshape(len(now), 5, 5, -1)
    state = np.concatenate([edges[:, :, :, -16:-8].max(2), edges[:, :, :, -8:].max(1)], 1)
    masks = {"all": live, "T": live & (np.arange(10) < 5), "CT": live & (np.arange(10) >= 5)}
    for name, k, r in (("step", 20, 1100), ("shot", 14, 2000)):
        masks[name] = live & (off & (dist <= r) & (state[:, None, :, k - 13] > 0)).any(2)
    rows = []
    for split in ("strict", "teams", "maps"):
        p = {k.removeprefix(split + "_"): v[:, :, :, 2] for k, v in bank.items() if k.startswith(split + "_")}
        for scope, mask in masks.items():
            r, reduce = plans(z, mask.any(1))["round"]

            def error(v, mask=mask, reduce=reduce):
                err = ((v - y) ** 2).mean(2)
                return reduce(((err * mask).sum(1) / mask.sum(1).clip(1))[:, None])

            err = {k: error(v) for k, v in p.items()}
            for k, v in err.items():
                if k != "full":
                    g.summarize(
                        rows,
                        d.iloc[r].reset_index(drop=True),
                        "cue",
                        split,
                        scope,
                        k + "_vs_full",
                        ["advance"],
                        v,
                        err["full"],
                    )
            if scope == "all":
                for k, v in err.items():
                    if k in ("oldself", "nostep", "nofire", "silent"):
                        g.summarize(
                            rows,
                            d.iloc[r].reset_index(drop=True),
                            "self",
                            split,
                            scope,
                            k + "_vs_self",
                            ["advance"],
                            v,
                            err["self"],
                        )
            if scope in ("step", "shot", "all"):
                print(split, scope, {k: round(float(v.mean()), 6) for k, v in err.items()})
            for k in ("full", "self"):
                a = np.where(mask[:, :, None], p[k], -1).reshape(len(now), 20)
                for cut in (0.4, 0.5, 0.65):
                    ids = e.first_crossing(z, a.max(1), cut)
                    if not len(ids):
                        continue
                    u, s = np.divmod(a[ids].argmax(1), 2)
                    correct = y[ids, u, s]
                    rows.append(
                        dict(
                            panel="alert",
                            split=split,
                            scope=scope,
                            design=k,
                            endpoint="advance",
                            cut=cut,
                            n=len(ids),
                            eligible=len(r),
                            hits=correct.sum(),
                            forecast=p[k][ids, u, s].mean(),
                            observed=correct.mean(),
                        )
                    )
                    if split == "strict" and scope == "step" and k == "full" and cut == 0.5:
                        for good in (True, False):
                            sel = np.flatnonzero(correct == good)
                            if not len(sel):
                                continue
                            j = sel[p[k][ids[sel], u[sel], s[sel]].argmax()]
                            i = ids[j]
                            rr = d.iloc[z["r"][i]]
                            print(
                                rr.demo,
                                rr["round"],
                                z["t"][i],
                                slot(u[j]),
                                s[j],
                                p[k][i, u[j], s[j]],
                                now[i, u[j], s[j]],
                                later[i, u[j], s[j]],
                                rr.win,
                            )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitec4listen.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
