"""First alert per round on the original shooter's two-second death risk.
Separate a prompt return from an intervening casualty and record line status."""

import numpy as np
import pandas as pd
from crocoiteeuclasekyaniteeval16 import OUT, SPLITS, dual, load, mix, shot, turn
from crocoitefeedscore16 import first


def main():
    b, z, d, _ = load()
    rows = []
    s = b["s"]
    rnd = z["r"][s]
    tick = z["t"][s]
    n = len(np.unique(rnd))
    i = np.arange(len(s))
    p = b["killer"]
    lag = b["lag"][i, p]
    victim = b["y"][i, p].argmax(1)
    available = b["x"][i, p, :, 10].any(1)
    other = np.where(b["alive"] & (np.arange(10) != p[:, None]), b["lag"], 129).min(1)
    shot0 = shot.options(b)["shot"][i, p]
    for bank, prefix, modes in [
        (shot, "s", ["zero", "shot", "target", "gun"]),
        (turn, "t", ["pad", "turn", "move"]),
        (mix, "m", ["clock", "selector"]),
        (dual, "d", ["clock", "full", "base"]),
    ]:
        with np.load(bank.FILE) as a:
            for split in SPLITS:
                for mode in modes:
                    pred = a[split + "_" + mode]
                    likely = pred[:, 21:26].argmax(1)
                    prob = pred[:, 38]
                    for cut in (0.2, 0.4, 0.6):
                        for scope, mask in [("all", i >= 0), ("hidden", ~available)]:
                            ix = first(rnd, tick, (prob >= cut) & mask, prob)
                            hit = ix[lag[ix] <= 128]
                            miss = ix[lag[ix] > 128]
                            if not len(hit):
                                continue
                            clean = hit[lag[hit] < other[hit]]
                            right = likely[hit] == victim[hit]
                            rows.append(
                                dict(
                                    split=split,
                                    mode=prefix + mode,
                                    cut=cut,
                                    scope=scope,
                                    n=n,
                                    alerts=len(ix),
                                    coverage=len(ix) / n,
                                    mean=prob[ix].mean(),
                                    precision=len(hit) / len(ix),
                                    hits=len(hit),
                                    false_alerts=len(miss),
                                    direct=len(clean),
                                    intervening=(other[hit] < lag[hit]).sum(),
                                    tied=(other[hit] == lag[hit]).sum(),
                                    correct=right.sum(),
                                    lead=np.median(lag[hit]) / 64,
                                )
                            )
                            if (
                                split == "strict"
                                and cut == 0.4
                                and mode in ("clock", "target", "shot")
                                and scope == "hidden"
                            ):
                                for j in np.r_[clean[:1], hit[other[hit] < lag[hit]][:1], miss[:1]]:
                                    print(
                                        prefix + mode,
                                        round(prob[j], 4),
                                        lag[j],
                                        other[j],
                                        shot0[j, likely[j]].astype(int),
                                        likely[j] == victim[j],
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasekyanitewatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
