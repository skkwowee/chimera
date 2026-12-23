"""Exact identity review, selected by joint probability before outcomes.
The nearest teammate and forced original duel are forecast-time controls."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, development, first, g, read, sample, score, units
from crocoitetriobase16 import K, R, V
from crocoitetrioscore16 import EDGE, FILE, lift, rotate


def main():
    a = read()
    z = sample()
    d = development()[0]
    rows = []
    with np.load(EDGE) as f, np.load(FILE) as b:
        s, h, pair, slot, trade, live = [f[k] for k in ("s", "h", "pair", "slot", "trade", "live")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        n = len(s)
        ix = np.arange(n)
        original = ((a["i"][:, None] == K) & (a["u"][:, None] == V)) | ((a["i"][:, None] == V) & (a["u"][:, None] == K))
        pose = z["x"][s, np.searchsorted(z["off"], h)]
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0))
        real = pair < 50
        noevent = units(dict(r=ids), r, dict(none=a["first"] == 999, tie=a["tie"]))
        named = units(
            dict(r=ids),
            r,
            dict(
                named=real,
                original=real & original[ix, pair.clip(max=49)],
                other=real & ~original[ix, pair.clip(max=49)],
            ),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            errors = {}
            for mode in ("full", "basic", "mute", "still", "damage", "solo"):
                if split != "strict" and mode in ("damage", "solo"):
                    continue
                p = f[split + "_" + mode]
                order = p.argmax(1)
                top = p[:, :50].argmax(1)
                prob = p[ix, pair].astype(float)
                errors[mode] = np.c_[
                    -np.log(prob.clip(1e-12)),
                    1 - 2 * prob + (p * p).sum(1),
                    order != pair,
                    top != pair,
                    K[top] != a["killer"],
                    V[top] != a["who"],
                ]
            score(
                rows,
                d,
                noevent,
                split,
                "pair",
                {k: v[:, :3] for k, v in errors.items()},
                ["log", "brier", "error"],
                "full",
            )
            score(
                rows,
                d,
                plan,
                split,
                "pair",
                {k: v[:, :3] for k, v in errors.items()},
                ["log", "brier", "error"],
                "full",
            )
            score(
                rows, d, named, split, "pair", errors, ["log", "brier", "error", "forced", "killer", "victim"], "full"
            )
            full = lift(f, b, split)
            for mode in ("full", "basic", "rotate"):
                if mode == "full":
                    p = full
                elif mode == "rotate":
                    p = np.take_along_axis(full, rotate(live), axis=2)
                else:
                    p = lift(f, b, split, "basic")
                top = p.reshape(n, -1).argmax(1)
                j = top // 4
                v = R[j, top % 4]
                prob = p[ix, j, top % 4]
                right = (j == pair) & trade
                exact = right & (top % 4 == slot)
                nearest = np.linalg.norm(pose[ix[:, None], R[j], :3] - pose[ix, V[j], None, :3], axis=2)
                closest = np.where(live[ix[:, None], R[j]], nearest, np.inf).argmin(1)
                duel = (p * original[:, :, None]).reshape(n, -1).argmax(1)
                seen = z["view"][s, np.searchsorted(z["hs"], h), v, K[j]]
                for cut in (0.025, 0.05, 0.075, 0.10, 0.15, 0.2, 0.3):
                    pick = first(a, z, prob, cut, h >= 0)
                    if not len(pick):
                        continue
                    good = pick[exact[pick]]
                    wrong = pick[right[pick] & ~exact[pick]]
                    rows.append(
                        dict(
                            panel="alert",
                            scope="first",
                            split=split,
                            design=mode,
                            cut=cut,
                            n=len(pick),
                            total=len(ids),
                            forecast=prob[pick].mean(),
                            hits=len(good),
                            wrong_ally=len(wrong),
                            wrong_pair=(trade[pick] & ~right[pick]).sum(),
                            no_trade=(~trade[pick]).sum(),
                            near=(right[pick] & (closest[pick] == slot[pick])).sum(),
                            duel=(trade[pick] & (duel[pick] == pair[pick] * 4 + slot[pick])).sum(),
                            visible=seen[pick].sum(),
                            lead=np.median(a["first"][good]) if len(good) else np.nan,
                            reply=np.median(a["reply"][good]) if len(good) else np.nan,
                            long=(a["first"][good] >= 16).sum(),
                        )
                    )
                    if split == "strict" and mode == "full" and cut == 0.10:
                        for sel in (good[a["first"][good] >= 16], wrong, pick[~trade[pick]]):
                            for l in sel[:2]:
                                print(
                                    d.iloc[z["r"][s[l]]][["demo", "round"]].tolist(),
                                    z["t"][s[l]] + h[l],
                                    K[j[l]],
                                    V[j[l]],
                                    v[l],
                                    prob[l],
                                    a["first"][l],
                                    a["reply"][l],
                                    a["back"][l],
                                    a["path"][l],
                                    seen[l],
                                )
    pd.DataFrame(rows).to_csv(OUT / "crocoitetrioalert.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
