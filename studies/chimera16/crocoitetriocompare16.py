"""Score conditional identity and full joint forecasts separately.
Nearest controls use current positions, before either kill."""

import numpy as np
import pandas as pd
from crocoitecontestscore16 import OUT, development, first, g, read, sample
from crocoitetriobase16 import V
from crocoitetriogap16 import FILE
from crocoitetrioscore16 import EDGE, K, R, lift, metrics, score, units
from crocoitetrioscore16 import FILE as OLD


def main():
    a = read()
    z = sample()
    d = development()[0]
    rows = []
    with np.load(EDGE) as f, np.load(FILE) as b, np.load(OLD) as old:
        s, h, pair, slot, trade, live = [f[k] for k in ("s", "h", "pair", "slot", "trade", "live")]
        ids, r = np.unique(z["r"][s], return_inverse=True)
        n = len(s)
        idx = np.arange(n)
        y = pair.clip(max=49)
        allowed = live[idx[:, None], R[y]]
        choice = trade & (allowed.sum(1) > 1)
        pose = z["x"][s, np.searchsorted(z["off"], h)]
        near = np.where(
            allowed, np.linalg.norm(pose[idx[:, None], R[y], :3] - pose[idx, V[y], None, :3], axis=2), np.inf
        )
        close = near.argmin(1)
        near.sort(axis=1)
        gap = near[:, 1] - np.minimum(near[:, 0], 1e6)
        line = z["view"][s[:, None], np.searchsorted(z["hs"], h)[:, None], R[y], K[y, None]]
        active = line & allowed
        plan = units(dict(r=ids), r, dict(all=h >= 0, onset=h == 0))
        cond = units(
            dict(r=ids),
            r,
            dict(
                all=trade,
                choice=choice,
                tight=choice & (gap < 200),
                separated=choice & (gap >= 200),
                screen=choice & ~active.any(1),
                one=choice & (active.sum(1) == 1),
            ),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            joint = {}
            who = {}
            error = {"near": (close != slot)[:, None].astype(float)}
            for mode in ("gap", "space", "view", "move", "full", "mute", "without", "legacy", "basic"):
                if mode in ("mute", "without") and split != "strict":
                    continue
                if mode in ("legacy", "basic"):
                    p = lift(f, old, split, "full" if mode == "legacy" else "basic", "full")
                else:
                    p = lift(f, b, split, mode, "full")
                joint[mode], who[mode] = metrics(p, pair, slot, trade)
                error[mode] = who[mode][:, 4:]
                top = p.reshape(n, -1).argmax(1)
                j = top // 4
                prob = p[idx, j, top % 4]
                exact = trade & (pair == j) & (slot == top % 4)
                for cut in (0.05, 0.1, 0.15, 0.2, 0.25):
                    picks = first(a, z, prob, cut, h >= 0)
                    if not len(picks):
                        continue
                    good = picks[exact[picks]]
                    rows.append(
                        dict(
                            panel="call",
                            split=split,
                            scope="all",
                            design=mode,
                            cut=cut,
                            n=len(picks),
                            expected=prob[picks].mean(),
                            hits=len(good),
                            pair=(trade[picks] & (pair[picks] == j[picks])).sum(),
                            near=(trade[picks] & (pair[picks] == j[picks]) & (close[picks] == slot[picks])).sum(),
                            long=(a["first"][good] >= 16).sum(),
                            lead=np.median(a["first"][good]) if len(good) else np.nan,
                            reply=np.median(a["reply"][good]) if len(good) else np.nan,
                        )
                    )
            score(rows, d, plan, split, "joint", joint, ["log", "binary", "brier", "trade"], "view")
            score(
                rows,
                d,
                cond,
                split,
                "conditional",
                who,
                ["log", "return_log", "triple_error", "pair_error", "return_error"],
                "view",
            )
            score(rows, d, cond, split, "accuracy", error, ["error"], "view")
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitetriocompare.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
