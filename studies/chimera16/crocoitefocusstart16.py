"""Separate ongoing motion from a change of direction. A clock split cannot infer intent."""

import numpy as np
import pandas as pd
from crocoitefocusbase16 import curves, m
from crocoitefocusreact16 import FILE, at, development, inputs, opening, prepare, sample
from crocoitefocusverify16 import audit


def main():
    d = development()[0]
    z = sample()
    b, allowed, target, _, make = prepare(d, z)
    outcomes, lead, _ = audit(d, z, b, allowed, target)
    x = inputs(d, z, b, make)("simple")
    before = x[:, :, 9] + x[:, :, 12]
    speed = x[:, :, 10] + x[:, :, 13]
    after = x[:, :, 15]
    q, _ = opening(z)
    real = np.linalg.norm(at(z, -1)[q, :, :3] - at(z, -32)[q, :, :3], axis=2)
    np.testing.assert_array_less(real, speed + 1e-3)
    rows = []
    with np.load(FILE) as f:
        for split in ("strict", "teams", "maps"):
            bank = curves(f, b, split)
            rr = np.arange(len(q))
            for mode in ("simple", "full", "still", "wrong", "lag"):
                p = bank[mode][:, 5:]
                slot = p.argmax(1) + 5
                best = p.max(1)
                score = before[rr, slot]
                cur = after[rr, slot]
                hit = target[rr, slot]
                same = outcomes[rr, slot, 2]
                ticks = lead[rr, slot]
                groups = dict(
                    all=best >= 0,
                    progress=score > 75,
                    other=score <= 75,
                    stationary=real[rr, slot] < 30,
                    turn=(score <= 0) & (cur > 75),
                )
                for cut in (0.4, 0.5, 0.6, 0.7):
                    for key, mask in groups.items():
                        use = (best >= cut) & mask
                        if not use.any():
                            continue
                        rows.append(
                            dict(
                                split=split,
                                design=mode,
                                scope=key,
                                cut=cut,
                                n=use.sum(),
                                forecast=best[use].mean(),
                                hits=hit[use].sum(),
                                observed=hit[use].mean(),
                                supported=same[use].sum(),
                                lead=np.median(ticks[use & hit]) / 64 if (use & hit).any() else np.nan,
                            )
                        )
                        if split == "strict" and mode == "simple" and key == "turn" and cut == 0.6:
                            for v in (same, ~hit):
                                for j in np.flatnonzero(use & v)[:2]:
                                    info = d.iloc[b["r"][j]]
                                    print(
                                        info.demo,
                                        info["round"],
                                        b["t"][j] + 16,
                                        slot[j],
                                        best[j],
                                        score[j],
                                        cur[j],
                                        ticks[j],
                                    )
    pd.DataFrame(rows).to_csv(m.OUT / "crocoitefocusstart.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
